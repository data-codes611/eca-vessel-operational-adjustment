"""Download specified NOAA dates, retaining complete raw files and validating Zstandard frames."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import time
import subprocess
import zstandard

ROOT = Path(__file__).resolve().parents[1]


def download(date):
    time.strptime(date, "%Y-%m-%d")
    target = ROOT / "data/raw" / f"ais-{date}.csv.zst"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return str(target)
    assert shutil.disk_usage(ROOT).free > 3 * 1024**3, "Need 3 GB free for this pilot batch"
    url = f"https://noaaocm.blob.core.windows.net/ais/csv2/csv{date[:4]}/{target.name}"
    partial = target.with_suffix(".zst.partial")
    for attempt in range(3):
        try:
            subprocess.run(["curl.exe", "--fail", "--location", "--silent", "--show-error",
                            "--max-time", "600", url, "--output", str(partial)], check=True)
            with partial.open("rb") as raw:
                with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                    while reader.read(8 * 1024 * 1024):
                        pass
            partial.replace(target)
            print(f"Downloaded and validated {date}", flush=True)
            return url
        except (subprocess.CalledProcessError, zstandard.ZstdError, AssertionError):
            if attempt == 2:
                raise
            time.sleep(2)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, sys.argv[1:]))
