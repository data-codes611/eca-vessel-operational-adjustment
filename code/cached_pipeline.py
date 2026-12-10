"""Daily provenance-checked caches and bounded-memory coverage/crossing assembly."""
from pathlib import Path
import argparse
import gzip
import hashlib
import inspect
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import pilot

ROOT = pilot.ROOT
CACHE = ROOT / "data/daily_cache"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def geometry_fingerprint():
    code = inspect.getsource(pilot.boundaries) + inspect.getsource(pilot.spatial_index) + inspect.getsource(pilot.extract_day)
    return hashlib.sha256(code.encode()).hexdigest()


def seed_pilot():
    archive = ROOT / "archive/pilot_5dates_20261125"
    if not (archive / "results/raw_manifest.csv").exists():
        return
    manifest = pd.read_csv(archive / "results/raw_manifest.csv")
    if any((CACHE / (name[4:14] + ".json")).exists() for name in manifest.file):
        return
    writers = {}
    for chunk in pd.read_csv(archive / "data/processed/boundary_points.csv.gz", chunksize=100000):
        chunk["base_date_time"] = pd.to_datetime(chunk.base_date_time, utc=True)
        for day, part in chunk.groupby(chunk.base_date_time.dt.strftime("%Y-%m-%d")):
            table = pa.Table.from_pandas(part, preserve_index=False)
            if day not in writers:
                writers[day] = pq.ParquetWriter(CACHE / f"{day}.partial.parquet", table.schema, compression="zstd")
            writers[day].write_table(table)
    for writer in writers.values():
        writer.close()
    for row in manifest.itertuples():
        day = row.file[4:14]
        cache = CACHE / f"{day}.parquet"
        (CACHE / f"{day}.partial.parquet").replace(cache)
        metadata = dict(file=row.file, bytes=row.bytes, sha256=row.sha256, rows=row.rows,
                        geometry=geometry_fingerprint(), cache_sha256=digest(cache),
                        origin="verified five-date pilot snapshot")
        (CACHE / f"{day}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Seeded daily caches from independently verified pilot snapshot", flush=True)


def crossings(data):
    data = data.sort_values(["region", "mmsi", "base_date_time"])
    previous = data.groupby(["region", "mmsi"]).shift()
    gap = (data.base_date_time - previous.base_date_time).dt.total_seconds() / 60
    crossed = data.distance_nm * previous.distance_nm < 0
    events = data.loc[crossed].copy()
    events["gap_minutes"] = gap.loc[crossed]
    events["previous_distance_nm"] = previous.loc[crossed, "distance_nm"]
    events["previous_time"] = previous.loc[crossed, "base_date_time"]
    events["previous_lon"] = previous.loc[crossed, "longitude"]
    events["previous_lat"] = previous.loc[crossed, "latitude"]
    _, _, lengths = pilot.GEOD.inv(events.previous_lon.to_numpy(), events.previous_lat.to_numpy(),
                                   events.longitude.to_numpy(), events.latitude.to_numpy())
    events["implied_speed_knots"] = lengths / 1852 / (events.gap_minutes / 60)
    events["direction"] = np.where(events.distance_nm > 0, "entry", "exit")
    return events


def main(cache_only=False, dates=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    seed_pilot()
    geometry = geometry_fingerprint()
    spatial = None
    manifests = []
    paths = sorted((ROOT / "data/raw").glob("ais-*.csv.zst"))
    if dates is not None:
        paths = [path for path in paths if path.name[4:14] in dates]
        assert {path.name[4:14] for path in paths} == set(dates), "Missing selected raw dates"
    for path in paths:
        day = path.name[4:14]
        cache = CACHE / f"{day}.parquet"
        metadata_path = CACHE / f"{day}.json"
        source_hash = digest(path)
        try:
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        except json.JSONDecodeError:
            metadata = {}
        assert not metadata.get("sha256") or metadata["sha256"] == source_hash, "Retained raw archive changed; preserve and restore its frozen version"
        valid = (metadata.get("geometry") == geometry and metadata.get("sha256") == source_hash
                 and cache.exists() and metadata.get("cache_sha256") == digest(cache))
        if not valid:
            if spatial is None:
                spatial = pilot.spatial_index()
            data, total = pilot.extract_day(path, *spatial)
            temporary = cache.with_suffix(".partial.parquet")
            data.to_parquet(temporary, index=False, compression="zstd")
            temporary.replace(cache)
            metadata = dict(file=path.name, bytes=path.stat().st_size, sha256=source_hash, rows=total,
                            geometry=geometry, cache_sha256=digest(cache), origin="full raw archive extraction")
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            del data
            print(f"Extracted and cached {day}: {total:,} raw records", flush=True)
        else:
            print(f"Validated cache {day}", flush=True)
        manifests.append(metadata)
    if cache_only:
        return
    pd.DataFrame(manifests).to_csv(ROOT / "results/raw_manifest.csv", index=False)
    statistics = {}
    candidates = []
    last = pd.DataFrame()
    temporary = ROOT / "data/processed/boundary_points.partial.csv.gz"
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as output:
        for number, path in enumerate(paths):
            data = pd.read_parquet(CACHE / f"{path.name[4:14]}.parquet")
            data = data.sort_values(["region", "mmsi", "base_date_time"])
            data.to_csv(output, index=False, header=number == 0)
            combined = pd.concat([last, data], ignore_index=True)
            current_events = crossings(combined)
            if len(last):
                current_events = current_events.loc[current_events.base_date_time >= data.base_date_time.min()]
            candidates.append(current_events)
            last = combined.groupby(["region", "mmsi"]).tail(1)
            for region, part in data.groupby("region"):
                for width in [5, 10, 20]:
                    for inside in [False, True]:
                        selected = part.loc[(part.distance_nm.abs() <= width) & ((part.distance_nm >= 0) == inside)]
                        key = (region, width, inside)
                        record = statistics.setdefault(key, dict(points=0, ships=set(), nearest_nm=np.inf))
                        record["points"] += len(selected)
                        record["ships"].update(selected.mmsi.unique())
                        record["nearest_nm"] = min(record["nearest_nm"], selected.distance_nm.abs().min())
            del data, combined
    temporary.replace(ROOT / "data/processed/boundary_points.csv.gz")
    events = pd.concat(candidates, ignore_index=True).sort_values(["region", "mmsi", "base_date_time"])
    events = events.drop_duplicates(["region", "mmsi", "base_date_time", "previous_time"])
    events.to_csv(ROOT / "results/candidate_crossings.csv", index=False)
    rows = [dict(region=region, bandwidth_nm=width, side="inside" if inside else "outside",
                 points=record["points"], ships=len(record["ships"]), nearest_nm=record["nearest_nm"])
            for (region, width, inside), record in statistics.items()]
    pd.DataFrame(rows).to_csv(ROOT / "results/coverage.csv", index=False)
    rows = []
    for threshold in [5, 10, 15]:
        eligible = events.loc[events.gap_minutes.between(0, threshold, inclusive="right") & events.implied_speed_knots.le(40)]
        rows.append(dict(max_gap_minutes=threshold, crossings=len(eligible), ships=eligible.mmsi.nunique()))
    pd.DataFrame(rows).to_csv(ROOT / "results/crossing_counts.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--dates", nargs="+")
    args = parser.parse_args()
    main(args.cache_only, args.dates)
