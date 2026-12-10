"""Reproduce the NOAA coverage pilot from retained daily archives."""
from pathlib import Path
import hashlib
import re

import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.geometry import LineString
import zstandard

ROOT = Path(__file__).resolve().parents[1]
GEOD = pyproj.Geod(ellps="WGS84")


def dms(text):
    text = text.replace("9JO", "97°").replace("O", "0").replace("T", "7")
    text = re.sub(r"\b(\d{2})(\d{2})\b", r"\1' \2", text)
    values = list(map(int, re.findall(r"\d+", text)))
    assert len(values) == 3, text
    degrees, minutes, seconds = values
    assert 0 <= minutes < 60 and 0 <= seconds <= 60, text
    return (degrees + minutes / 60 + seconds / 3600) * (-1 if "W" in text else 1)


def boundaries():
    text = (ROOT / "sources/IMO_MEPC_190_60.txt").read_text(encoding="utf-8")
    rows = re.findall(r"(?m)^\s*(\d+)\s*\n([^\n]*N\s*\.)\s*\n([^\n]*W\s*\.)", text)
    groups = []
    for number, latitude, longitude in rows:
        if number == "1":
            if len(groups) == 2:
                break
            groups.append([])
        groups[-1].append((int(number), dms(longitude), dms(latitude)))
    output = {}
    records = []
    # PDF OCR confuses 7 with 1; these entries were checked against page images 4 and 7.
    corrections = {
        ("Pacific", 10): (-123 - 17/60 - 22/3600, None),
        ("Pacific", 13): (-124 - 27/60 - 15/3600, None),
        ("Pacific", 18): (-127 - 7/60 - 18/3600, None),
        ("Pacific", 25): (None, 42 + 47/60 + 34/3600),
        ("Pacific", 33): (None, 48 + 57/60 + 47/3600),
        ("Pacific", 44): (None, 56 + 7/60 + 12/3600),
        ("Pacific", 45): (-142 - 17/60 - 19/3600, None),
        ("Pacific", 46): (None, 56 + 37/60 + 19/3600),
        ("Atlantic_Gulf", 6): (-53 - 7/60 - 58/3600, None),
        ("Atlantic_Gulf", 137): (-80 - 17/60 - 47/3600, None),
        ("Atlantic_Gulf", 143): (-80 - 27/60 - 20/3600, 24 + 27/60 + 23/3600),
        ("Atlantic_Gulf", 158): (None, 24 + 7/60 + 28/3600),
    }
    for name, group, expected in zip(["Pacific", "Atlantic_Gulf"], groups[:2], [47, 206]):
        assert [r[0] for r in group] == list(range(1, expected + 1))
        group = [(number, corrections.get((name, number), (None, None))[0] or lon,
                  corrections.get((name, number), (None, None))[1] or lat) for number, lon, lat in group]
        coords = [(r[1], r[2]) for r in group]
        dense = []
        for first, second in zip(coords[:-1], coords[1:]):
            _, _, distance = GEOD.inv(*first, *second)
            dense.append(first)
            dense.extend(GEOD.npts(*first, *second, max(1, int(distance / 1000))))
        dense.append(coords[-1])
        output[name] = LineString(dense)
        records.extend(dict(region=name, point=r[0], longitude=r[1], latitude=r[2]) for r in group)
    pd.DataFrame(records).to_csv(ROOT / "data/processed/legal_coordinates.csv", index=False)
    return output


def spatial_index():
    regions = boundaries()
    # Regional projections serve the spatial index; retained distances are refined on WGS84.
    transforms = {
        "Atlantic_Gulf": pyproj.Transformer.from_crs(4326, "+proj=lcc +lat_1=30 +lat_2=60 +lat_0=40 +lon_0=-80 +datum=WGS84 +units=m", always_xy=True),
        "Pacific": pyproj.Transformer.from_crs(4326, "+proj=lcc +lat_1=30 +lat_2=60 +lat_0=40 +lon_0=-120 +datum=WGS84 +units=m", always_xy=True),
    }
    lines = {name: shapely.transform(line, transforms[name].transform, interleaved=False)
             for name, line in regions.items()}
    segments = {}
    trees = {}
    for name, line in lines.items():
        coordinates = shapely.get_coordinates(line)
        segments[name] = shapely.linestrings(np.stack([coordinates[:-1], coordinates[1:]], axis=1))
        trees[name] = shapely.STRtree(segments[name])
    return regions, transforms, segments, trees


def extract_day(path, regions, transforms, segments, trees):
    retained = []
    total = 0
    with path.open("rb") as raw:
        reader = zstandard.ZstdDecompressor().stream_reader(raw)
        for chunk in pd.read_csv(reader, chunksize=100000,
                                 usecols=["mmsi", "base_date_time", "longitude", "latitude", "sog", "vessel_type"]):
            total += len(chunk)
            valid = chunk.longitude.between(-180, 180) & chunk.latitude.between(-90, 90)
            chunk = chunk.loc[valid].copy()
            for name in regions:
                mask = chunk.longitude.lt(-110) if name == "Pacific" else chunk.longitude.between(-100, -45)
                part = chunk.loc[mask & chunk.latitude.between(23, 60)].copy()
                x, y = transforms[name].transform(part.longitude.to_numpy(), part.latitude.to_numpy())
                indices, distances = trees[name].query_nearest(shapely.points(x, y), return_distance=True,
                                                              all_matches=False, max_distance=30 * 1852)
                distances = distances / 1852
                selected = indices[0]
                part = part.iloc[selected].copy()
                distances = np.full(len(part), np.inf)
                inside = np.zeros(len(part), dtype=bool)
                # Conformal projections preserve local angles; refine adjacent segments for scale variation.
                for offset in range(-1, 2):
                    nearest = segments[name][np.clip(indices[1] + offset, 0, len(segments[name]) - 1)]
                    before = shapely.get_point(nearest, 0)
                    after = shapely.get_point(nearest, 1)
                    first_lon, first_lat = transforms[name].transform(shapely.get_x(before), shapely.get_y(before), direction="INVERSE")
                    last_lon, last_lat = transforms[name].transform(shapely.get_x(after), shapely.get_y(after), direction="INVERSE")
                    bearing, _, leg_length = GEOD.inv(first_lon, first_lat, last_lon, last_lat)
                    point_bearing, _, point_length = GEOD.inv(first_lon, first_lat, part.longitude.to_numpy(), part.latitude.to_numpy())
                    angle = np.radians(point_bearing - bearing)
                    along = np.clip(point_length * np.cos(angle), 0, leg_length)
                    foot_lon, foot_lat, _ = GEOD.fwd(first_lon, first_lat, bearing, along)
                    _, _, geodesic_distance = GEOD.inv(foot_lon, foot_lat, part.longitude.to_numpy(), part.latitude.to_numpy())
                    improved = geodesic_distance / 1852 < distances
                    distances[improved] = geodesic_distance[improved] / 1852
                    # Official offshore chains have regulated waters on their right.
                    inside[improved] = np.sin(angle[improved]) > 0
                part["distance_nm"] = distances * np.where(inside, 1, -1)
                part = part.loc[part.distance_nm.abs() <= 21]
                part["region"] = name
                retained.append(part)
    data = pd.concat(retained, ignore_index=True)
    data["base_date_time"] = pd.to_datetime(data.base_date_time, utc=True)
    data = data.drop_duplicates(["mmsi", "base_date_time", "longitude", "latitude"])
    return data.sort_values(["region", "mmsi", "base_date_time"]), total


def main():
    from cached_pipeline import main as run_cached_pipeline
    run_cached_pipeline()


if __name__ == "__main__":
    main()
