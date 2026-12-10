# ECA vessel operational adjustment: computation code

Computational source for the AIS study of spatial and temporal alignment between emission-control boundaries and vessel operational adjustment. The main sample covers 60 preselected dates in 2025. The 2023 sample is analysed separately as auxiliary evidence.

This repository contains calculation code only. No raw or processed data, figures, plotting scripts, manuscript or author-information files are included. A clone alone cannot reproduce numerical results without the required inputs. These scripts preserve the research implementation; running them writes derived outputs beneath the repository root.

## Environment

Python 3.11. Install with `python -m pip install -r requirements.txt`.

## Modules

- `pilot.py`: legal boundary parsing, geodesic geometry and streamed AIS extraction; shared helper for other modules.
- `download.py`, `run_batches.py`, `cached_pipeline.py`: download, checksum verification, fixed-calendar batches, daily caches and crossing assembly.
- `analyse.py`, `operational.py`: local spatial contrasts, event panels, distance/time profiles, bootstrap intervals and robustness calculations.
- `environment.py`: current, wind and wave matching with retained response caching.
- `controls.py`: environmental adjustment, route and institutional-line checks, calendar and operational-stage contrasts.
- `irl_diagnostic.py`: reduced maximum-entropy diagnostic; parameter estimates do not identify vessel preferences.
- `verify.py`, `check_models.py`: source, sample and numerical checks.
- `auxiliary_comparison.py`: separate-year comparisons.
- `describe_results.py`: numerical result summaries, without plotting.

## Inputs and execution

All paths are relative to the repository root. Supply the original input layout before running:

- `sources/IMO_MEPC_190_60.txt` and `sources/boundary_reference.html`: legal-coordinate source and independent cross-check.
- `sources/natural_earth/ne_50m_coastline/` and `sources/NOAA_maritime_layer_*.geojson`: geometry inputs. Historical NOAA layers are contextual overlays, not verified 2025 policy exposure.
- `audit/frozen_dates.json`: the prespecified 60-day calendar, with `main_sample_dates` records containing `date`, `weekend` and `batch`. Select each month's first Wednesday on or after the 15th and the following four days; January, April, July and October form batch 1 and the remaining months batch 2.
- For cached analysis: `data/daily_cache/`, `results/candidate_crossings.csv`, `results/raw_manifest.csv` and the retained processed boundary records. Environmental responses are cached under `data/environment/`; uncached matching can contact the public providers.
- For auxiliary comparisons: separately computed `results/auxiliary_2023/event_estimates.csv`, `event_panel.parquet` and `raw_manifest.csv`. `check_models.py` also requires `archive/batch_1_20days/results/operational/event_estimates.csv` for the original batch comparison.

For a new download and extraction, first restore the sources and frozen calendar, then run `python code/run_batches.py`. This downloads large daily archives; the script checks available space and retains compressed originals. With the retained analysis inputs, run in order:

```text
python code/operational.py
python code/environment.py
python code/controls.py
python code/irl_diagnostic.py
python code/verify.py
python code/check_models.py
python code/auxiliary_comparison.py
python code/describe_results.py
```

The auxiliary step requires the separate 2023 inputs. No default process pools the two years. Source providers are NOAA (https://www.noaa.gov/), IMO (https://www.imo.org/), Open-Meteo (https://open-meteo.com/), Natural Earth (https://www.naturalearthdata.com/) and NOAA Office of Coast Survey (https://nauticalcharts.noaa.gov/).

## Validation and interpretation

Published source files are byte-identical to the retained 2025 computational implementation. Syntax, local imports and the local-contrast numerical self-check were checked for this code-only release. Full data-dependent replay is not possible from this code-only repository. Synthetic fixtures in the checks test numerical implementation and are not empirical findings. Spatial and temporal associations are not automatically causal policy effects.
