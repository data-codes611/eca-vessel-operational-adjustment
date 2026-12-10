"""Keep years separate and compare common calendar months and predefined groups."""
from pathlib import Path
import json

import pandas as pd

from operational import bootstrap_summary

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/auxiliary_comparison"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core, groups, stages, calendars = [], [], [], []
    for year, folder in [(2023, ROOT / "results/auxiliary_2023"), (2025, ROOT / "results/operational")]:
        estimates = pd.read_csv(folder / "event_estimates.csv")
        reference = estimates.loc[(estimates.cutoff_nm == 0) & (estimates.bandwidth_nm == 2)
                                  & (estimates.donut_nm == .05)].copy()
        reference["month"] = pd.to_datetime(reference.date).dt.month
        reference["fleet"] = reference.vessel_type.map(lambda v: "Cargo" if v < 80 else "Tanker")
        for cohort, part in [("All retained dates", reference),
                             ("January April July October", reference.loc[reference.month.isin([1, 4, 7, 10])])]:
            for direction, group in part.groupby("direction"):
                core.append(dict(year=year, cohort=cohort, direction=direction, **bootstrap_summary(group)))
            if cohort == "January April July October":
                for grouping in ["fleet", "sector"]:
                    for (name, direction), group in part.groupby([grouping, "direction"]):
                        groups.append(dict(year=year, grouping=grouping, group=name, direction=direction,
                                           **bootstrap_summary(group)))
        panel = pd.read_parquet(folder / "event_panel.parquet")
        profile = panel.loc[panel.profile_supported].copy()
        profile["month"] = pd.to_datetime(profile.date).dt.month
        for cohort, part in [("All retained dates", profile),
                             ("January April July October", profile.loc[profile.month.isin([1, 4, 7, 10])])]:
            for stage, left, right in [("Pre-crossing", -30, -5), ("Immediate", 0, 15), ("Delayed", 30, 60)]:
                means = part.loc[part.minute.between(left, right)].groupby(["event", "mmsi", "direction"], as_index=False).agg(
                    delta_sog=("delta_sog", "mean"), points=("sog", "size"))
                for direction, group in means.loc[means.points >= 3].groupby("direction"):
                    stages.append(dict(year=year, cohort=cohort, stage=stage, direction=direction,
                                       **bootstrap_summary(group, "delta_sog")))
        raw = pd.read_csv(folder / "raw_manifest.csv" if year == 2023 else ROOT / "results/raw_manifest.csv")
        dates = pd.to_datetime(raw.file.str.slice(4, 14))
        calendars.append(dict(year=year, dates=len(raw), weekdays=int((dates.dt.dayofweek < 5).sum()),
                              weekends=int((dates.dt.dayofweek >= 5).sum()),
                              reference_events=reference.event.nunique(), reference_ships=reference.mmsi.nunique(),
                              raw_rows=int(raw.rows.sum())))
    pd.DataFrame(core).to_csv(OUT / "year_reference.csv", index=False)
    group_data = pd.DataFrame(groups)
    support = group_data.groupby(["grouping", "group", "direction"]).ships.transform("min")
    years = group_data.groupby(["grouping", "group", "direction"]).year.transform("nunique")
    group_data["both_years_at_least_20_ships"] = (support >= 20) & (years == 2)
    assert years.loc[group_data.both_years_at_least_20_ships].eq(2).all()
    group_data.to_csv(OUT / "common_month_groups.csv", index=False)
    pd.DataFrame(stages).to_csv(OUT / "year_stages.csv", index=False)
    pd.DataFrame(calendars).to_csv(OUT / "year_calendar.csv", index=False)
    assert {x["year"] for x in core} == {2023, 2025}
    assert all(x["ships"] <= x["events"] for x in core)
    print(json.dumps(calendars, indent=2))


if __name__ == "__main__":
    main()
