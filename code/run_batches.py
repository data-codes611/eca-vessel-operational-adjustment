"""Download frozen dates in two batches; reuse daily extraction and unchanged estimators."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess
import sys

import requests

import cached_pipeline as pipeline
import download
import pilot

ROOT = Path(__file__).resolve().parents[1]


def head(day):
    url = f"https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-{day}.csv.zst"
    response = requests.head(url, timeout=45)
    response.raise_for_status()
    return dict(date=day, url=url, bytes=int(response.headers["Content-Length"]), etag=response.headers.get("ETag"))


def cache_day(source, spatial):
    day = source["date"]
    path = ROOT / "data/raw" / f"ais-{day}.csv.zst"
    assert path.stat().st_size == source["bytes"]
    cache = ROOT / "data/daily_cache" / f"{day}.parquet"
    record = cache.with_suffix(".json")
    source_hash = pipeline.digest(path)
    metadata = json.loads(record.read_text()) if record.exists() else {}
    assert not metadata.get("sha256") or metadata["sha256"] == source_hash, "Retained raw archive changed; preserve and restore its frozen version"
    fingerprint = pipeline.geometry_fingerprint()
    if (metadata.get("sha256") == source_hash and metadata.get("geometry") == fingerprint
            and cache.exists() and metadata.get("cache_sha256") == pipeline.digest(cache)):
        print(f"Validated cache {day}", flush=True)
        return
    data, rows = pilot.extract_day(path, *spatial)
    temporary = cache.with_suffix(".partial.parquet")
    data.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(cache)
    metadata = dict(file=path.name, bytes=path.stat().st_size, sha256=source_hash, rows=rows,
                    geometry=fingerprint, cache_sha256=pipeline.digest(cache),
                    origin="full raw archive extraction")
    record.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Extracted {day}: {rows:,} raw rows, {len(data):,} retained", flush=True)


def main():
    for folder in ["data/raw", "data/daily_cache", "data/processed", "results", "audit"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    dates = json.loads((ROOT / "audit/frozen_dates.json").read_text())["main_sample_dates"]
    assert len(dates) == 60 and len({x["date"] for x in dates}) == 60
    assert sum(x["weekend"] for x in dates) == 24
    spatial = pilot.spatial_index()
    for batch in [1, 2]:
        selected = [x["date"] for x in dates if x["batch"] == batch]
        snapshot = ROOT / f"archive/batch_{batch}_{20 if batch == 1 else 60}days/results"
        if batch == 1 and (snapshot / "operational/verification.json").exists():
            import pandas as pd
            saved = pd.read_csv(snapshot / "raw_manifest.csv")
            assert set(saved.file.str.slice(4, 14)) == set(selected)
            retained = all((ROOT / "data/raw" / row.file).exists()
                           and (ROOT / "data/raw" / row.file).stat().st_size == row.bytes
                           for row in saved.itertuples())
            if retained:
                print("Resumed after retained 20-day batch; final assembly will revalidate every raw file and cache", flush=True)
                continue
        with ThreadPoolExecutor(max_workers=3) as pool:
            sources = list(pool.map(head, selected))
        source_record = ROOT / f"audit/batch_{batch}_sources.json"
        if source_record.exists():
            frozen = json.loads(source_record.read_text())
            assert [(x["date"], x["bytes"], x["etag"]) for x in sources] == [
                (x["date"], x["bytes"], x["etag"]) for x in frozen], "Upstream source version changed; retain frozen originals"
        else:
            source_record.write_text(json.dumps(sources, indent=2), encoding="utf-8")
        missing = sum(x["bytes"] for x in sources if not (ROOT / "data/raw" / f"ais-{x['date']}.csv.zst").exists())
        assert shutil.disk_usage(ROOT).free > missing + 6 * 1024**3
        print(f"Batch {batch}: {len(selected)} days, {sum(x['bytes'] for x in sources):,} compressed bytes", flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(download.download, selected))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda source: cache_day(source, spatial), sources))
        for script in ["cached_pipeline.py", "operational.py", "verify.py"]:
            command = [sys.executable, "-u", str(ROOT / "code" / script)]
            if script == "cached_pipeline.py":
                command += ["--dates"] + [x["date"] for x in dates if x["batch"] <= batch]
            subprocess.run(command, check=True)
        shutil.copytree(ROOT / "results", snapshot, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("auxiliary_2023"))
        print(f"Completed and retained batch {batch}", flush=True)


if __name__ == "__main__":
    main()
