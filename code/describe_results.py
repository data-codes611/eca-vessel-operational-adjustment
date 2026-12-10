"""Summarise actual main-sample support, source provenance and auxiliary comparisons."""
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/operational"


def main():
    sources = sum([json.loads((ROOT / f"audit/batch_{n}_sources.json").read_text()) for n in [1, 2]], [])
    manifest = pd.read_csv(ROOT / "results/raw_manifest.csv")
    lookup = {x["date"]: x for x in sources}
    days = manifest.file.str.slice(4, 14)
    assert len(manifest) == len(lookup) == 60
    manifest["url"] = days.map(lambda day: lookup[day]["url"])
    manifest["etag"] = days.map(lambda day: lookup[day]["etag"])
    assert all(int(row.bytes) == lookup[row.file[4:14]]["bytes"] for row in manifest.itertuples())
    manifest.to_csv(ROOT / "results/raw_manifest.csv", index=False)
    quality = pd.read_csv(FOLDER / "event_quality.csv")
    estimates = pd.read_csv(FOLDER / "event_estimates.csv")
    reference = estimates.loc[(estimates.cutoff_nm == 0) & (estimates.bandwidth_nm == 2) & (estimates.donut_nm == .05)]
    primary = pd.read_csv(FOLDER / "estimates_summary.csv")
    primary = primary.loc[(primary.cutoff_nm == 0) & (primary.bandwidth_nm == 2) & (primary.donut_nm == .05)]
    panel = pd.read_parquet(FOLDER / "event_panel.parquet")
    profiles = panel.loc[panel.profile_supported]
    observations = pd.read_parquet(FOLDER / "environment_panel.parquet")
    context = pd.read_csv(FOLDER / "boundary_context.csv")
    context = reference[["event"]].merge(context, on="event", validate="one_to_one")
    rows, region_rows = [], []
    for day in days:
        points = pd.read_parquet(ROOT / "data/daily_cache" / f"{day}.parquet")
        rows.append(dict(date=day, boundary_points=len(points), vessels=points.mmsi.nunique(),
                         boundary_points_missing_ship_type_pct=100 * points.vessel_type.isna().mean(),
                         boundary_points_missing_sog_pct=100 * points.sog.isna().mean()))
        for (region, inside), group in points.assign(inside=points.distance_nm > 0).groupby(["region", "inside"]):
            region_rows.append(dict(date=day, region=region, side="inside" if inside else "outside",
                                    points=len(group), ships=group.mmsi.nunique(), nearest_nm=group.distance_nm.abs().min()))
    pd.DataFrame(rows).to_csv(FOLDER / "daily_data_quality.csv", index=False)
    pd.DataFrame(region_rows).to_csv(FOLDER / "daily_boundary_support.csv", index=False)
    sectors = quality.groupby("sector", as_index=False).agg(candidates=("event", "size"),
        isolated=("isolated", "sum"), stable=("stable", "sum"), commercial=("commercial_eligible", "sum"),
        observed_gap_over_10min=("max_gap_minutes", lambda x: int((x > 10).sum())))
    counts = reference.groupby("sector").event.nunique()
    sectors["reference_events"] = sectors.sector.map(counts).fillna(0).astype(int)
    sectors.to_csv(FOLDER / "sector_filtering.csv", index=False)
    facts = dict(year=2025, dates=60, months=sorted(pd.to_datetime(days).dt.month.unique().tolist()),
                 weekdays=int((pd.to_datetime(days).dt.dayofweek < 5).sum()),
                 weekends=int((pd.to_datetime(days).dt.dayofweek >= 5).sum()),
                 raw_rows=int(manifest.rows.sum()), raw_bytes=int(manifest.bytes.sum()),
                 boundary_points=int(pd.DataFrame(rows).boundary_points.sum()), candidates=len(quality),
                 stable_events=int(quality.stable.sum()), commercial_events=int(quality.commercial_eligible.sum()),
                 commercial_ships=int(panel.mmsi.nunique()), reference_events=len(reference),
                 reference_ships=int(reference.mmsi.nunique()), profile_events=int(profiles.event.nunique()),
                 profile_ships=int(profiles.mmsi.nunique()), primary=primary.to_dict(orient="records"),
                 environmental_points=len(observations),
                 currents_matched=int(observations.current_u_ms.notna().sum()),
                 wind_matched=int(observations.along_wind_ms.notna().sum()),
                 waves_matched=int(observations.wave_height.notna().sum()),
                 jurisdiction_near_events=int(context.jurisdiction_distance.le(.5).sum()),
                 jurisdiction_near_share=float(context.jurisdiction_distance.le(.5).mean()),
                 jurisdiction_beyond_2nm=int(context.jurisdiction_distance.gt(2).sum()),
                 sources="NOAA full daily archives, frozen calendar; all source URLs and ETags merged with raw hashes")
    (FOLDER / "paper_facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    tables = ["sample_flow.csv", "sector_filtering.csv", "estimates_summary.csv", "time_stage_contrasts.csv",
              "environment_estimates.csv", "institution_coincidence.csv", "entry_exit_contrasts.csv"]
    text = "# 2025正式主样本实际结果\n\n"
    text += f"60日、12个月；原始{facts['raw_rows']:,}条，{facts['reference_events']:,}基准事件、{facts['reference_ships']:,}船。2023为独立辅助，五日2025试点不进入主样本。\n\n"
    for name in tables:
        text += f"## {name}\n\n```text\n" + pd.read_csv(FOLDER / name).to_string(index=False) + "\n```\n\n"
    text += "所有窗口、排除带、伪边界、日期和分组均保留。95%区间按船重抽样并条件于目的性抽样日期和模式环境输入；NOAA其他管辖线为2013技术几何，不是2025法定状态。2023辅助对照见results/auxiliary_comparison。\n"
    (ROOT / "audit/2025正式结果报告.md").write_text(text, encoding="utf-8")
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
