"""Independent coordinate and distance checks on the retained pilot outputs."""
import io
import json
import re

import numpy as np
import pandas as pd
import pyproj
import shapely

import pilot

ROOT = pilot.ROOT


def parse_reference(value):
    degrees, minutes, seconds = map(int, re.findall(r"\d+", str(value)))
    return degrees + minutes / 60 + seconds / 3600


def main():
    lines = pilot.boundaries()
    coordinates = pd.read_csv(ROOT / "data/processed/legal_coordinates.csv")
    tables = pd.read_html(io.StringIO((ROOT / "sources/boundary_reference.html").read_text(encoding="utf-8")))
    for name, frame in zip(["Pacific", "Atlantic_Gulf"], tables[1:3]):
        expected = [[-parse_reference(lon), parse_reference(lat)]
                    for _, lat, lon in frame.iloc[1:].itertuples(index=False, name=None)]
        actual = coordinates.loc[coordinates.region == name, ["longitude", "latitude"]]
        assert np.allclose(actual, expected, atol=1e-10, rtol=0)
    generator = np.random.default_rng(20261125)
    sample = pd.DataFrame()
    for chunk in pd.read_csv(ROOT / "data/processed/boundary_points.csv.gz", chunksize=100000):
        chunk["priority"] = generator.random(len(chunk))
        sample = pd.concat([sample, chunk.nsmallest(100, "priority")], ignore_index=True).nsmallest(100, "priority")
    errors = []
    for row in sample.itertuples():
        projection = pyproj.Transformer.from_crs(
            4326, f"+proj=aeqd +lat_0={row.latitude} +lon_0={row.longitude} +datum=WGS84 +units=m", always_xy=True)
        line = shapely.transform(lines[row.region], projection.transform, interleaved=False)
        reference = shapely.distance(shapely.Point(0, 0), line)
        errors.append(abs(reference - abs(row.distance_nm) * 1852))
        position = shapely.line_locate_point(line, shapely.Point(0, 0))
        first = shapely.line_interpolate_point(line, max(0, position - 1))
        last = shapely.line_interpolate_point(line, min(line.length, position + 1))
        cross = (last.x - first.x) * (-first.y) - (last.y - first.y) * (-first.x)
        assert (cross < 0) == (row.distance_nm > 0)
    assert max(errors) < 20, max(errors)
    manifest = pd.read_csv(ROOT / "results/raw_manifest.csv")
    quality = pd.read_csv(ROOT / "results/operational/event_quality.csv")
    counts = pd.read_csv(ROOT / "results/crossing_counts.csv")
    assert counts.crossings.is_monotonic_increasing
    baseline = counts.loc[counts.max_gap_minutes == 10, "crossings"].iloc[0]
    assert quality.event.nunique() == baseline
    summary = pd.read_csv(ROOT / "results/operational/estimates_summary.csv")
    assert (summary.ships <= summary.events).all()
    assert summary.estimate.notna().all()
    result = dict(coordinate_transcription_matches=len(coordinates), distance_crosscheck_points=len(errors),
                  maximum_AEQD_distance_difference_m=max(errors), raw_rows=int(manifest.rows.sum()),
                  candidate_events=len(quality), stable_events=int(quality.stable.sum()), assertions="passed")
    (ROOT / "results/operational/verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
