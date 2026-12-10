"""Small regression checks for geometry-preserving panels and environmental estimation."""
from pathlib import Path

import numpy as np
import pandas as pd

import environment
from controls import pooled_model, direction_contrast

ROOT = Path(__file__).resolve().parents[1]


def main():
    generator = np.random.default_rng(20261125)
    distance = np.tile(np.r_[np.linspace(-1.9, -.1, 10), np.linspace(.1, 1.9, 10)], 10)
    inside = (distance >= 0).astype(float)
    event = np.repeat(np.arange(10), 20)
    wind = generator.normal(size=len(distance))
    wave = generator.uniform(0, 3, size=len(distance))
    outcome = 10 + event + .4 * inside + .1 * distance + .3 * inside * distance + .2 * wind + .1 * wave
    fixture = pd.DataFrame(dict(event=event, mmsi=event, distance_nm=distance, speed=outcome, wind=wind, wave=wave))
    fit = pooled_model(fixture, "speed", ["wind", "wave"])
    assert abs(fit["estimate"] - .4) < 1e-10
    paired = pd.DataFrame(dict(mmsi=np.tile(np.arange(10), 2), direction=np.repeat(["entry", "exit"], 10),
                               jump_knots=np.r_[np.arange(10), np.arange(10) + .7]))
    contrast = direction_contrast(paired)
    assert np.allclose([contrast["estimate"], contrast["low"], contrast["high"]], .7)
    original = environment.hourly_data

    def affine_currents(kind, day, locations):
        records = []
        for row in locations.itertuples():
            hours = np.arange(25)
            u = 1 + .01 * row.grid_lat + .02 * row.grid_lon + .001 * hours
            v = .5 + .02 * row.grid_lat - .01 * row.grid_lon + .002 * hours
            records.append(pd.DataFrame(dict(grid_lat=row.grid_lat, grid_lon=row.grid_lon, observation_date=day,
                            hour=pd.date_range(day, periods=25, freq="h", tz="UTC"),
                            ocean_current_velocity=np.hypot(u, v), ocean_current_direction=np.degrees(np.arctan2(u, v)))))
        return pd.concat(records, ignore_index=True)

    try:
        environment.hourly_data = affine_currents
        points = pd.DataFrame(dict(latitude=[26.012, 34.02], longitude=[-79.71, -125.13],
                                   observation_date=["2023-01-01"] * 2,
                                   base_date_time=pd.to_datetime(["2023-01-01T00:30:00Z", "2023-01-01T23:30:00Z"])))
        result = environment.current_vectors(points)
        hours = np.array([.5, 23.5])
        expected = np.column_stack([1 + .01 * points.latitude + .02 * points.longitude + .001 * hours,
                                    .5 + .02 * points.latitude - .01 * points.longitude + .002 * hours])
        assert np.allclose(result, expected, atol=1e-10)
    finally:
        environment.hourly_data = original
    panel = pd.read_parquet(ROOT / "results/operational/event_panel.parquet")
    assert panel.groupby("event")[["longitude", "latitude"]].nunique().max(axis=1).min() > 1
    assert panel.loc[panel.profile_supported].groupby("event").minute.min().max() <= -60
    assert panel.loc[panel.profile_supported].groupby("event").minute.max().min() >= 60
    first = pd.read_csv(ROOT / "archive/batch_1_20days/results/operational/event_estimates.csv")
    final = pd.read_csv(ROOT / "results/operational/event_estimates.csv")
    final = final.loc[final.date.isin(first.date)]
    keys = ["mmsi", "region", "crossing_time", "direction", "cutoff_nm", "bandwidth_nm", "donut_nm"]
    preserved = first.merge(final, on=keys, suffixes=("_first", "_final"), validate="one_to_one")
    assert len(preserved) == len(first) == len(final)
    assert np.allclose(preserved.jump_knots_first, preserved.jump_knots_final, atol=1e-10, rtol=0)
    assert (preserved.points_first == preserved.points_final).all()
    print(f"Preserved all {len(preserved):,} first-stage event fits in the complete-sample assembly")
    print("Known-effect FE recovery, affine current interpolation, supported-event panel checks passed")


if __name__ == "__main__":
    main()
