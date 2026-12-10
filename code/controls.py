"""Matched-point current/weather controls, route checks and institutional-boundary diagnostics."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyproj
import shapefile
import shapely
from shapely.geometry import shape, box

from analyse import local_jump
from operational import bootstrap_summary

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/operational"


def direction_contrast(group):
    values = group.groupby(["mmsi", "direction"]).jump_knots.mean().unstack().reindex(columns=["entry", "exit"])
    observed = values.notna().to_numpy()
    data = values.fillna(0).to_numpy()
    assert observed.sum(axis=0).min() >= 2
    generator = np.random.default_rng(20261125)
    counts = generator.multinomial(len(values), np.full(len(values), 1 / len(values)), size=2000)
    means = counts @ data / (counts @ observed)
    draws = means[:, 1] - means[:, 0]
    low, high = np.quantile(draws, [.025, .975])
    return dict(estimate=values.exit.mean() - values.entry.mean(), low=low, high=high,
                ships=len(values), entry_ships=int(observed[:, 0].sum()), exit_ships=int(observed[:, 1].sum()),
                both_directions_ships=int(observed.all(axis=1).sum()))


def pooled_model(points, outcome, covariates):
    points = points.copy()
    points["inside"] = (points.distance_nm >= 0).astype(float)
    points["inside_distance"] = points.inside * points.distance_nm
    columns = ["inside", "distance_nm", "inside_distance"] + covariates
    event_counts = points[["mmsi", "event"]].drop_duplicates().groupby("mmsi").size()
    weight = 1 - points.distance_nm.abs() / 2
    weight = weight / weight.groupby(points.event).transform("sum") / points.mmsi.map(event_counts)
    matrix = points[columns].copy()
    weighted_means = matrix.mul(weight, axis=0).groupby(points.event).transform("sum")
    event_weight = weight.groupby(points.event).transform("sum")
    matrix -= weighted_means.div(event_weight, axis=0)
    centered_outcome = points[outcome] - (points[outcome] * weight).groupby(points.event).transform("sum") / event_weight
    scale = np.sqrt(np.average(matrix.to_numpy()**2, axis=0, weights=weight))
    assert np.all(scale > 1e-8), columns
    matrix = matrix.to_numpy() / scale
    response = centered_outcome.to_numpy()
    products, cross_products = [], []
    for positions in points.groupby("mmsi").indices.values():
        x = matrix[positions]
        y = response[positions]
        w = weight.iloc[positions].to_numpy()
        products.append(x.T @ (x * w[:, None]))
        cross_products.append(x.T @ (y * w))
    products, cross_products = np.asarray(products), np.asarray(cross_products)
    total = products.sum(axis=0)
    assert np.linalg.matrix_rank(total) == len(columns)
    beta = np.linalg.solve(total, cross_products.sum(axis=0)) / scale
    generator = np.random.default_rng(20261125)
    multiplicity = generator.multinomial(len(products), np.full(len(products), 1 / len(products)), size=2000)
    bootstrap_products = np.einsum("bn,nij->bij", multiplicity, products)
    bootstrap_cross = multiplicity @ cross_products
    coefficients = np.linalg.solve(bootstrap_products, bootstrap_cross[..., None])[..., 0] / scale
    interval = np.quantile(coefficients[:, 0], [.025, .975])
    return dict(estimate=beta[0], low=interval[0], high=interval[1], ships=len(products),
                events=points.event.nunique(), points=len(points), condition_number=np.linalg.cond(total))


def boundary_context(quality):
    clip = box(min(-135, quality.longitude.min() - 5), min(22, quality.latitude.min() - 5),
               max(-63, quality.longitude.max() + 5), max(52, quality.latitude.max() + 5))
    reader = shapefile.Reader(str(ROOT / "sources/natural_earth/ne_50m_coastline/ne_50m_coastline.shp"))
    coast = [shape(item.__geo_interface__).intersection(clip) for item in reader.shapes()
             if box(*item.bbox).intersects(clip)]
    geometry = {"coast_distance_nm": shapely.union_all(coast)}
    for layer, name in [(1, "territorial_12nm_distance"), (2, "contiguous_24nm_distance"), (3, "eez_distance")]:
        data = json.loads((ROOT / f"sources/NOAA_maritime_layer_{layer}.geojson").read_text(encoding="utf-8"))
        lines = [shape(feature["geometry"]).intersection(clip) for feature in data["features"]]
        geometry[name] = shapely.union_all(lines)
        if layer == 3:
            limits = [shape(feature["geometry"]).intersection(clip) for feature in data["features"]
                      if feature["properties"]["FEAT_TYPE"] == "Maritime Limit"]
            geometry[name] = shapely.union_all(limits)
            boundaries = [shape(feature["geometry"]).intersection(clip) for feature in data["features"]
                          if feature["properties"]["FEAT_TYPE"] == "Maritime Boundary"]
            geometry["maritime_boundary_distance"] = shapely.union_all(boundaries)
    result = quality.copy()
    for region, group in result.groupby("region"):
        central_longitude = -120 if region == "Pacific" else -80
        crs = f"+proj=lcc +lat_1=30 +lat_2=60 +lat_0=40 +lon_0={central_longitude} +datum=WGS84 +units=m"
        transformer = pyproj.Transformer.from_crs(4326, crs, always_xy=True)
        x, y = transformer.transform(group.longitude.to_numpy(), group.latitude.to_numpy())
        points = shapely.points(x, y)
        scale = np.asarray(pyproj.Proj(crs).get_factors(group.longitude.to_numpy(), group.latitude.to_numpy()).meridional_scale)
        for name, line in geometry.items():
            projected = shapely.transform(line, transformer.transform, interleaved=False)
            result.loc[group.index, name] = shapely.distance(points, projected) / scale / 1852
    result["jurisdiction_distance"] = result[["eez_distance", "maritime_boundary_distance"]].min(axis=1)
    return result


def main():
    points = pd.read_parquet(FOLDER / "environment_panel.parquet")
    quality = pd.read_csv(FOLDER / "event_quality.csv")
    context = boundary_context(quality)
    context.to_csv(FOLDER / "boundary_context.csv", index=False)
    estimates = pd.read_csv(FOLDER / "event_estimates.csv")
    primary = estimates.loc[(estimates.cutoff_nm == 0) & (estimates.bandwidth_nm == 2) & (estimates.donut_nm == .05)]
    rows = []
    matched_parts = []
    matched_event_estimates = []
    for event, group in points.groupby("event"):
        group = group.loc[group.distance_nm.abs().between(.05, 2, inclusive="left")].copy()
        group = group.dropna(subset=["sog", "current_adjusted_speed", "along_wind_ms", "wave_height"])
        raw = local_jump(group.distance_nm, group.sog, 0, 2, .05)
        adjusted = local_jump(group.distance_nm, group.current_adjusted_speed, 0, 2, .05)
        if raw is None or adjusted is None:
            continue
        metadata = dict(event=event, mmsi=group.mmsi.iloc[0], direction=group.direction.iloc[0])
        matched_event_estimates.extend([dict(metadata, outcome="SOG matched points", jump_knots=raw[0]),
                                        dict(metadata, outcome="Current-adjusted proxy", jump_knots=adjusted[0])])
        matched_parts.append(group)
    matched = pd.concat(matched_parts, ignore_index=True)
    event_table = pd.DataFrame(matched_event_estimates)
    event_table.to_csv(FOLDER / "matched_event_estimates.csv", index=False)
    contrasts = [dict(model="Reference SOG", **direction_contrast(primary))]
    for outcome, group in event_table.groupby("outcome"):
        contrasts.append(dict(model=outcome, **direction_contrast(group)))
    pd.DataFrame(contrasts).to_csv(FOLDER / "entry_exit_contrasts.csv", index=False)
    calendar = pd.read_csv(ROOT / "results/raw_manifest.csv")
    calendar["date"] = calendar.file.str.slice(4, 14)
    dates = pd.to_datetime(calendar.date)
    calendar["weekday"] = dates.dt.day_name()
    calendar["quarter"] = "Q" + dates.dt.quarter.astype(str)
    calendar["day_type"] = np.where(dates.dt.dayofweek >= 5, "Weekend", "Weekday")
    calendar = calendar.merge(pd.read_csv(FOLDER / "sample_flow.csv"), on="date", validate="one_to_one")
    calendar.to_csv(FOLDER / "calendar_coverage.csv", index=False)
    dated = primary.merge(calendar[["date", "quarter", "day_type"]], on="date", validate="many_to_one")
    temporal = []
    for grouping in ["quarter", "day_type"]:
        for (name, direction), group in dated.groupby([grouping, "direction"]):
            temporal.append(dict(grouping=grouping, group=name, direction=direction, **bootstrap_summary(group)))
    pd.DataFrame(temporal).to_csv(FOLDER / "calendar_estimates.csv", index=False)
    for (outcome, direction), group in event_table.groupby(["outcome", "direction"]):
        rows.append(dict(model=outcome, direction=direction, **bootstrap_summary(group)))
    for direction, group in matched.groupby("direction"):
        for outcome, covariates, label in [("sog", [], "Pooled SOG with event fixed effects"),
                                           ("current_adjusted_speed", [], "Pooled current-adjusted proxy"),
                                           ("current_adjusted_speed", ["along_wind_ms", "wave_height"], "Current proxy with wind, waves and event fixed effects")]:
            rows.append(dict(model=label, direction=direction, **pooled_model(group.reset_index(drop=True), outcome, covariates)))
    pd.DataFrame(rows).to_csv(FOLDER / "environment_estimates.csv", index=False)
    context_primary = primary.merge(context[["event", "coast_distance_nm", "eez_distance", "maritime_boundary_distance", "jurisdiction_distance"]], on="event", validate="many_to_one")
    sensitivities = []
    for label, selection in [("Beyond 24 nm from coast", context_primary.coast_distance_nm > 24),
                              ("More than 0.5 nm from EEZ limit", context_primary.eez_distance > .5),
                              ("More than 2 nm from EEZ limit", context_primary.eez_distance > 2),
                              ("More than 2 nm from maritime boundary", context_primary.maritime_boundary_distance > 2)]:
        for direction, group in context_primary.loc[selection].groupby("direction"):
            sensitivities.append(dict(analysis=label, direction=direction, **bootstrap_summary(group)))
    for direction, group in context_primary.loc[context_primary.jurisdiction_distance > 2].groupby("direction"):
        sensitivities.append(dict(analysis="More than 2 nm from either jurisdiction line", direction=direction, **bootstrap_summary(group)))
    turns = points.groupby("event").course_change_degrees.quantile(.9)
    for limit in [5, 10]:
        events = turns.loc[turns <= limit].index
        for direction, group in primary.loc[primary.event.isin(events)].groupby("direction"):
            sensitivities.append(dict(analysis=f"90th percentile course change <= {limit} degrees", direction=direction, **bootstrap_summary(group)))
    pd.DataFrame(sensitivities).to_csv(FOLDER / "route_institution_sensitivity.csv", index=False)
    institution_summary = context_primary.groupby(["sector", "direction"], as_index=False).agg(
        events=("event", "size"), ships=("mmsi", "nunique"), median_coast_nm=("coast_distance_nm", "median"),
        within_half_nm_eez=("eez_distance", lambda values: int((values <= .5).sum())),
        within_half_nm_either=("jurisdiction_distance", lambda values: int((values <= .5).sum())),
        within_half_nm_maritime_boundary=("maritime_boundary_distance", lambda values: int((values <= .5).sum())))
    institution_summary.to_csv(FOLDER / "institution_coincidence.csv", index=False)
    panel = pd.read_parquet(FOLDER / "event_panel.parquet")
    profile = panel.loc[panel.profile_supported]
    stage_rows = []
    for name, left, right in [("Pre-crossing", -30, -5), ("Immediate", 0, 15), ("Delayed", 30, 60)]:
        selected = profile.loc[profile.minute.between(left, right)]
        means = selected.groupby(["event", "mmsi", "direction"], as_index=False).agg(delta_sog=("delta_sog", "mean"), points=("sog", "size"))
        means = means.loc[means.points >= 3]
        for direction, group in means.groupby("direction"):
            stage_rows.append(dict(stage=name, direction=direction, **bootstrap_summary(group, "delta_sog")))
    pd.DataFrame(stage_rows).to_csv(FOLDER / "time_stage_contrasts.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(institution_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
