"""Bounded-memory event panels, spatial/time profiles and exploratory robustness."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analyse import local_jump

ROOT = Path(__file__).resolve().parents[1]


def bootstrap_summary(group, column="jump_knots"):
    ship = group.groupby("mmsi")[column].mean().dropna().to_numpy()
    if len(ship) < 2:
        return dict(ships=len(ship), events=group.event.nunique(), estimate=np.nan, low=np.nan, high=np.nan)
    generator = np.random.default_rng(20261125)
    draws = generator.choice(ship, size=(2000, len(ship))).mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return dict(ships=len(ship), events=group.event.nunique(), estimate=ship.mean(), low=low, high=high)


def sector(region, longitude, latitude):
    if region == "Pacific":
        return "Southern Pacific boundary" if latitude < 33.5 else "Pacific offshore"
    if latitude >= 29:
        return "Atlantic offshore"
    return "Florida Straits" if longitude > -84 else "Gulf of Mexico"


def main(pilot_snapshot=False):
    test_distance = np.r_[np.linspace(-1.9, -.1, 20), np.linspace(.1, 1.9, 20)]
    test_speed = 12 + .2 * test_distance + (test_distance >= 0) * 1.5
    assert abs(local_jump(test_distance, test_speed, 0, 2, .05)[0] - 1.5) < 1e-10
    source = ROOT / "archive/pilot_5dates_20261125/results" if pilot_snapshot else ROOT / "results"
    output = ROOT / "results/draft_5dates" if pilot_snapshot else ROOT / "results/operational"
    output.mkdir(parents=True, exist_ok=True)
    candidate = pd.read_csv(source / "candidate_crossings.csv", parse_dates=["base_date_time", "previous_time"])
    candidate = candidate.loc[candidate.gap_minutes.between(0, 10, inclusive="right") & candidate.implied_speed_knots.le(40)].copy()
    candidate["crossing_time"] = candidate.previous_time + (candidate.base_date_time - candidate.previous_time) * (
        candidate.previous_distance_nm.abs() / (candidate.previous_distance_nm.abs() + candidate.distance_nm.abs()))
    candidate["crossing_time"] = candidate.crossing_time.dt.round("us")
    candidate = candidate.sort_values(["mmsi", "crossing_time"]).reset_index(drop=True)
    candidate["event"] = candidate.index
    previous = candidate.groupby("mmsi").crossing_time.diff().dt.total_seconds() / 60
    following = -candidate.groupby("mmsi").crossing_time.diff(-1).dt.total_seconds() / 60
    candidate["isolated"] = (previous.isna() | previous.gt(240)) & (following.isna() | following.gt(240))
    candidate["date"] = candidate.crossing_time.dt.strftime("%Y-%m-%d")
    diagnostics, estimates, panels = [], [], []
    for day, events in candidate.groupby("date", sort=True):
        parts = []
        for offset in [-1, 0, 1]:
            date = (pd.Timestamp(day) + pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
            path = ROOT / "data/daily_cache" / f"{date}.parquet"
            if path.exists():
                table = pq.read_table(path, filters=[("mmsi", "in", events.mmsi.unique().tolist())])
                parts.append(table.to_pandas())
        data = pd.concat(parts, ignore_index=True).sort_values(["region", "mmsi", "base_date_time"])
        groups = {key: frame for key, frame in data.groupby(["region", "mmsi"])}
        for row in events.itertuples():
            frame = groups[(row.region, row.mmsi)]
            minutes = (frame.base_date_time - row.crossing_time).dt.total_seconds() / 60
            part = frame.loc[minutes.abs() <= 120].copy()
            part["minute"] = minutes.loc[part.index]
            gaps = part.base_date_time.diff().dt.total_seconds() / 60
            stable = bool(row.isolated and len(part) >= 10 and gaps.max() <= 10)
            area = sector(row.region, row.longitude, row.latitude)
            metadata = dict(event=row.event, mmsi=row.mmsi, region=row.region, direction=row.direction,
                            date=day, crossing_time=row.crossing_time, longitude=row.longitude, latitude=row.latitude,
                            vessel_type=row.vessel_type, sector=area)
            diagnostics.append(dict(metadata, isolated=bool(row.isolated), stable=stable, points=len(part),
                                    max_gap_minutes=gaps.max(), first_minute=part.minute.min(), last_minute=part.minute.max(),
                                    moving_points=0, commercial_eligible=False))
            if not stable or not 70 <= row.vessel_type < 90:
                continue
            part = part.loc[part.sog.between(3, 30)].copy()
            diagnostics[-1]["moving_points"] = len(part)
            if len(part) < 10 or part[["longitude", "latitude"]].nunique().max() < 2:
                continue
            diagnostics[-1]["commercial_eligible"] = True
            for cutoff, bandwidth, donut in [(0, b, d) for b in [1, 2, 5, 10] for d in [0, .05, .1]] + [(-2, 1, .05), (2, 1, .05)]:
                result = local_jump(part.distance_nm, part.sog, cutoff, bandwidth, donut)
                if result is not None:
                    estimates.append(dict(metadata, cutoff_nm=cutoff, bandwidth_nm=bandwidth, donut_nm=donut,
                                          jump_knots=result[0], points=result[1]))
            baseline = part.loc[part.minute.between(-60, -30), "sog"]
            post = part.loc[part.minute.between(30, 60), "sog"]
            supported = len(baseline) >= 3 and len(post) >= 3 and part.minute.min() <= -60 and part.minute.max() >= 60
            part["baseline_sog"] = baseline.mean() if supported else np.nan
            part["delta_sog"] = part.sog - part.baseline_sog
            part["profile_supported"] = supported
            part["crossing_longitude"] = row.longitude
            part["crossing_latitude"] = row.latitude
            for field in ["event", "mmsi", "region", "direction", "date", "crossing_time", "vessel_type", "sector"]:
                part[field] = metadata[field]
            panels.append(part)
        print(f"Built event panels for {day}", flush=True)
        del data, groups, parts
    quality = pd.DataFrame(diagnostics)
    estimate = pd.DataFrame(estimates)
    panel = pd.concat(panels, ignore_index=True)
    quality.to_csv(output / "event_quality.csv", index=False)
    estimate.to_csv(output / "event_estimates.csv", index=False)
    panel.to_parquet(output / "event_panel.parquet", index=False, compression="zstd")
    rows = []
    for keys, group in estimate.groupby(["cutoff_nm", "bandwidth_nm", "donut_nm", "direction"]):
        rows.append(dict(zip(["cutoff_nm", "bandwidth_nm", "donut_nm", "direction"], keys), **bootstrap_summary(group)))
    pd.DataFrame(rows).to_csv(output / "estimates_summary.csv", index=False)
    primary = estimate.loc[(estimate.cutoff_nm == 0) & (estimate.bandwidth_nm == 2) & (estimate.donut_nm == .05)]
    forest = []
    primary = primary.assign(ship_group=np.where(primary.vessel_type < 80, "Cargo", "Tanker"))
    for grouping in ["ship_group", "sector"]:
        for (name, direction), group in primary.groupby([grouping, "direction"]):
            forest.append(dict(grouping=grouping, group=name, direction=direction, **bootstrap_summary(group)))
    pd.DataFrame(forest).to_csv(output / "heterogeneity.csv", index=False)
    sensitivity = []
    reference = estimate.loc[(estimate.cutoff_nm == 0) & (estimate.donut_nm == .05)]
    shared = set.intersection(*(set(reference.loc[reference.bandwidth_nm == bandwidth, "event"]) for bandwidth in [1, 2, 5, 10]))
    for (bandwidth, direction), group in reference.loc[reference.event.isin(shared)].groupby(["bandwidth_nm", "direction"]):
        sensitivity.append(dict(analysis="common_events", setting=bandwidth, direction=direction, **bootstrap_summary(group)))
    for day in sorted(primary.date.unique()):
        for direction, group in primary.loc[primary.date != day].groupby("direction"):
            sensitivity.append(dict(analysis="leave_date_out", setting=day, direction=direction, **bootstrap_summary(group)))
    for (donut, direction), group in estimate.loc[(estimate.cutoff_nm == 0) & (estimate.bandwidth_nm == 2)].groupby(["donut_nm", "direction"]):
        sensitivity.append(dict(analysis="donut", setting=donut, direction=direction, **bootstrap_summary(group)))
    pd.DataFrame(sensitivity).to_csv(output / "sensitivity.csv", index=False)
    profile = panel.loc[panel.profile_supported].copy()
    for variable, edges, name in [("distance_nm", np.arange(-10, 10.01, .5), "distance"), ("minute", np.arange(-90, 90.01, 5), "time")]:
        profile["bin"] = pd.cut(profile[variable], edges, labels=False, include_lowest=True)
        event_bins = profile.groupby(["event", "mmsi", "direction", "bin"], as_index=False).delta_sog.mean()
        bins = []
        for (direction, number), group in event_bins.groupby(["direction", "bin"]):
            center = (edges[int(number)] + edges[int(number) + 1]) / 2
            bins.append(dict(direction=direction, center=center, **bootstrap_summary(group, "delta_sog")))
        pd.DataFrame(bins).to_csv(output / f"profile_{name}.csv", index=False)
    flow = quality.groupby("date", as_index=False).agg(candidates=("event", "size"), stable=("stable", "sum"),
                                                       eligible_commercial=("commercial_eligible", "sum"))
    for name, subset in [("reference_events", primary), ("profile_events", panel.loc[panel.profile_supported])]:
        counts = subset.groupby("date").event.nunique()
        flow[name] = flow.date.map(counts).fillna(0).astype(int)
    flow.to_csv(output / "sample_flow.csv", index=False)
    details = dict(reference="2 nm local linear, 0.05 nm donut, triangular kernel", bootstrap_replicates=2000,
                   profile_baseline_minutes=[-60, -30], profile_post_support_minutes=[30, 60],
                   profile_minimum_points_per_support_window=3, profile_confidence_minimum_vessels=15,
                   profile_required_observed_span_minutes=[-60, 60],
                   forest_minimum_vessels=20, candidate_events=len(quality), stable_events=int(quality.stable.sum()),
                   profile_events=profile.event.nunique(), profile_vessels=profile.mmsi.nunique(),
                   shared_bandwidth_events=len(shared), exploratory=True)
    (output / "analysis_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    assert primary.groupby("direction").event.nunique().min() > 1
    assert not panel.duplicated(["event", "base_date_time", "longitude", "latitude"]).any()
    assert panel.groupby("event")[["longitude", "latitude"]].nunique().max(axis=1).min() > 1
    print(json.dumps(details, indent=2), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="Build archived five-date figure drafts")
    arguments = parser.parse_args()
    main(arguments.pilot)
