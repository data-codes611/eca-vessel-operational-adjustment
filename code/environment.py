"""Historical marine-current and weather matching with retained source responses."""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import requests
import pilot

ROOT = pilot.ROOT
RAW = ROOT / "data/environment"


def hourly_data(kind, day, locations):
    specifications = {
        "currents": ("https://marine-api.open-meteo.com/v1/marine", "ocean_current_velocity,ocean_current_direction", "meteofrance_currents"),
        "wind": ("https://archive-api.open-meteo.com/v1/archive", "wind_speed_10m,wind_direction_10m", "era5"),
        "wave": ("https://marine-api.open-meteo.com/v1/marine", "wave_height", "era5_ocean"),
    }
    url, variables, model = specifications[kind]
    records = []
    for start in range(0, len(locations), 40):
        batch = locations.iloc[start:start + 40]
        parameters = dict(latitude=",".join(map(str, batch.grid_lat)), longitude=",".join(map(str, batch.grid_lon)),
                          start_date=day, end_date=(pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                          hourly=variables, models=model, timezone="GMT", cell_selection="sea" if kind == "wave" else "nearest", wind_speed_unit="ms")
        key = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:16]
        path = RAW / f"{kind}_{day}_{key}.json"
        if path.exists():
            responses = json.loads(path.read_text())
        else:
            for attempt in range(3):
                response = None
                try:
                    response = requests.get(url, params=parameters, timeout=(30, 90))
                    response.raise_for_status()
                    responses = response.json()
                    temporary = path.with_suffix(".partial.json")
                    temporary.write_text(json.dumps(responses), encoding="utf-8")
                    temporary.replace(path)
                    path.with_suffix(".request.json").write_text(json.dumps(dict(url=response.url, parameters=parameters), indent=2), encoding="utf-8")
                    break
                except requests.RequestException:
                    if response is not None and response.status_code == 429:
                        failures = ROOT / "audit/environment_failures"
                        failures.mkdir(parents=True, exist_ok=True)
                        delay = max(20, int(response.headers.get("Retry-After", "20"))) + 1
                        (failures / f"{kind}_{day}_{key}_{attempt}.json").write_text(json.dumps(dict(
                            url=response.url, status=429, retry_after_seconds=delay, body=response.text), indent=2), encoding="utf-8")
                        if delay > 3600:
                            raise RuntimeError("Environmental source requests a wait over one hour; retained all completed responses")
                        print(f"Provider rate limit: respecting {delay} seconds before retry", flush=True)
                        while delay > 0:
                            pause = min(30, delay)
                            time.sleep(pause)
                            delay -= pause
                        continue
                    if attempt == 2:
                        raise
                    time.sleep(3)
            else:
                raise RuntimeError(f"Environmental request did not succeed after retries: {kind} {day}")
        if isinstance(responses, dict):
            responses = [responses]
        assert len(responses) == len(batch)
        for (_, location), item in zip(batch.iterrows(), responses):
            if kind in ["currents", "wind"]:
                variable = "ocean_current_velocity" if kind == "currents" else "wind_speed_10m"
                assert item["hourly_units"][variable] == "m/s", item["hourly_units"]
            frame = pd.DataFrame(item["hourly"])
            frame["grid_lat"] = location.grid_lat
            frame["grid_lon"] = location.grid_lon
            frame["observation_date"] = day
            records.append(frame)
        print(f"Cached {kind} {day}, locations {start + 1}-{min(start + 40, len(locations))}", flush=True)
    data = pd.concat(records, ignore_index=True)
    data["hour"] = pd.to_datetime(data.time, utc=True)
    return data


def current_vectors(points):
    origin = 1 / 24
    lat_index = np.floor((points.latitude - origin) * 12).astype(int)
    lon_index = np.floor((points.longitude - origin) * 12).astype(int)
    latitude_fraction = (points.latitude - origin) * 12 - lat_index
    longitude_fraction = (points.longitude - origin) * 12 - lon_index
    hour = points.base_date_time.dt.floor("h")
    hour_fraction = (points.base_date_time - hour).dt.total_seconds() / 3600
    requests_table = []
    for y in [0, 1]:
        for x in [0, 1]:
            requests_table.append(pd.DataFrame(dict(observation_date=points.observation_date,
                                  grid_lat=(lat_index + y + .5) / 12, grid_lon=(lon_index + x + .5) / 12)))
    requests_table = pd.concat(requests_table).drop_duplicates().sort_values(["observation_date", "grid_lat", "grid_lon"])
    records = [hourly_data("currents", day, locations) for day, locations in requests_table.groupby("observation_date")]
    currents = pd.concat(records, ignore_index=True)
    direction = np.radians(currents.ocean_current_direction)
    currents["u"] = currents.ocean_current_velocity * np.sin(direction)
    currents["v"] = currents.ocean_current_velocity * np.cos(direction)
    lookup = currents.set_index(["observation_date", "grid_lat", "grid_lon", "hour"])[["u", "v"]]
    assert lookup.index.is_unique
    result = np.zeros((len(points), 2))
    for t in [0, 1]:
        for y in [0, 1]:
            for x in [0, 1]:
                keys = pd.MultiIndex.from_arrays([points.observation_date, (lat_index + y + .5) / 12,
                                                 (lon_index + x + .5) / 12, hour + pd.Timedelta(hours=t)], names=lookup.index.names)
                values = lookup.reindex(keys).to_numpy()
                weight = ((hour_fraction if t else 1 - hour_fraction)
                          * (latitude_fraction if y else 1 - latitude_fraction)
                          * (longitude_fraction if x else 1 - longitude_fraction))
                result += weight.to_numpy()[:, None] * values
    return result


def weather(points):
    cells = points.assign(grid_lat=np.round(points.latitude * 4) / 4, grid_lon=np.round(points.longitude * 4) / 4)
    locations = cells[["observation_date", "grid_lat", "grid_lon"]].drop_duplicates().sort_values(["observation_date", "grid_lat", "grid_lon"])
    keys = ["observation_date", "grid_lat", "grid_lon", "hour"]
    cells["hour"] = cells.base_date_time.dt.floor("h")
    fraction = (cells.base_date_time - cells.hour).dt.total_seconds() / 3600
    for kind, variables in [("wind", ["wind_speed_10m", "wind_direction_10m"]), ("wave", ["wave_height"])]:
        records = [hourly_data(kind, day, group) for day, group in locations.groupby("observation_date")]
        lookup = pd.concat(records, ignore_index=True).set_index(keys)[variables]
        assert lookup.index.is_unique
        next_keys = cells[keys].copy()
        next_keys["hour"] += pd.Timedelta(hours=1)
        for variable in variables:
            if variable == "wind_direction_10m":
                continue
            before = lookup.reindex(pd.MultiIndex.from_frame(cells[keys]))[variable].to_numpy()
            after = lookup.reindex(pd.MultiIndex.from_frame(next_keys))[variable].to_numpy()
            cells[variable] = before * (1 - fraction) + after * fraction
        if kind == "wind":
            lookup["wind_u"] = -lookup.wind_speed_10m * np.sin(np.radians(lookup.wind_direction_10m))
            lookup["wind_v"] = -lookup.wind_speed_10m * np.cos(np.radians(lookup.wind_direction_10m))
            for component in ["wind_u", "wind_v"]:
                before = lookup.reindex(pd.MultiIndex.from_frame(cells[keys]))[component].to_numpy()
                after = lookup.reindex(pd.MultiIndex.from_frame(next_keys))[component].to_numpy()
                cells[component] = before * (1 - fraction) + after * fraction
    return cells


def main(pilot_snapshot=False):
    RAW.mkdir(parents=True, exist_ok=True)
    folder = ROOT / ("results/draft_5dates" if pilot_snapshot else "results/operational")
    panel = pd.read_parquet(folder / "event_panel.parquet").sort_values(["event", "base_date_time"])
    previous = panel.groupby("event").shift()
    bearing, _, _ = pilot.GEOD.inv(previous.longitude.to_numpy(), previous.latitude.to_numpy(), panel.longitude.to_numpy(), panel.latitude.to_numpy())
    gap = (panel.base_date_time - previous.base_date_time).dt.total_seconds() / 60
    panel["course_degrees"] = np.where(gap.between(0, 10, inclusive="right"), bearing, np.nan)
    prior_course = panel.groupby("event").course_degrees.shift()
    panel["course_change_degrees"] = np.abs((panel.course_degrees - prior_course + 180) % 360 - 180)
    points = panel.loc[panel.distance_nm.abs() <= 2].copy()
    points["observation_date"] = points.base_date_time.dt.strftime("%Y-%m-%d")
    currents = current_vectors(points)
    points["current_u_ms"] = currents[:, 0]
    points["current_v_ms"] = currents[:, 1]
    points = weather(points)
    radians = np.radians(points.course_degrees)
    ground_east = points.sog * .514444 * np.sin(radians)
    ground_north = points.sog * .514444 * np.cos(radians)
    points["current_adjusted_speed"] = np.hypot(ground_east - points.current_u_ms, ground_north - points.current_v_ms) / .514444
    points["along_wind_ms"] = points.wind_u * np.sin(radians) + points.wind_v * np.cos(radians)
    points.to_parquet(folder / "environment_panel.parquet", index=False, compression="zstd")
    coverage = points.groupby(["observation_date", "region"], as_index=False).agg(points=("event", "size"),
                 currents_matched=("current_u_ms", "count"), wind_matched=("along_wind_ms", "count"), wave_matched=("wave_height", "count"))
    coverage.to_csv(folder / "environment_coverage.csv", index=False)
    assert points.loc[points.current_u_ms.notna(), "current_u_ms"].abs().max() < 10
    assert points.loc[points.wind_speed_10m.notna(), "wind_speed_10m"].max() < 100
    print(coverage.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    main(parser.parse_args().pilot)
