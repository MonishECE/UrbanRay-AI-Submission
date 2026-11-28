> **Latest release (November 28, 2026):** Start with [OPEN_URBANRAY.html](OPEN_URBANRAY.html) and the [3-minute demo](DEMO_3MIN_GLOBAL_AI.md).

# UrbanRay Unified Decision Engine — reproduction guide

> **Combined release (November 28, 2026):** Start at [OPEN_URBANRAY.html](OPEN_URBANRAY.html) and [COMBINED_RELEASE.md](COMBINED_RELEASE.md) for the integrated retrofit and financial planner. Historical instructions below describe earlier versions.

## What this ZIP contains

One **unified AI system** for modeling solar exposure and screening research priorities. It uses two separately trained internal model assets; they are integrated at inference rather than merged into a single weight matrix. Main interface: `outputs/unified_decision_engine/dashboard/UrbanRay_AI_Explorer_OFFLINE.html` (open in browser without a server). Code is in `src/`, with runner `run_physics_plus.py`, simulation inputs in `data/`, tests in `tests/`, and the trained weight files in `outputs/geometry_ai_upgrade/`.

The package retains core reproducibility assets, key simulator-based benchmark reports, input Landsat CSVs, and `validate_unified_landsat.py`. It omits the 131 MB archived face-hour CSV, redundant dashboard copies and raw intermediate predictions. Complete historical reconstruction additionally requires the separately stored training and weather inputs. `CHECKSUMS_SHA256.json` and `FINAL_PACKAGE_SHA256.json` are refreshed integrity manifests for the current curated ZIP. Historical inventory snapshots remain in separate files for audit provenance.

## Windows CMD quick start

Open this extracted folder in File Explorer; type `cmd` in the address bar.

```bat
py -m pip install -r requirements.txt
py -X utf8 -m pytest -q tests
start "" "outputs\unified_decision_engine\dashboard\UrbanRay_AI_Explorer_OFFLINE.html"
```

For an end-to-end smoke test using the packaged synthetic input (not observational evidence):

```bat
py run_physics_plus.py --weather-csv outputs/ai_upgrade/SMOKE_ONLY_daylight_2hour_weather.csv --output outputs/unified_decision_engine/NEW_SMOKE_TEST --radiation-mode compare_decision --rays 1 --shadow-samples 1 --warmup-hours 0 --hours 2 --bounces 2
```

For fresh observational checks, first fetch real historical weather, then simulate with `--radiation-mode compare_decision`, `--warmup-hours 48`, `--hours 24`, and run `validate_unified_landsat.py --faces [simulation output]/physics_training_faces.csv --pixels urbanray_qualified_landsat_pixels_2025_2026.csv --out [output folder] --max-st-uncertainty 5.0`. The validation script checks weather provenance.

## Five-date 2025 evidence (reported aggregate; raw per-date outputs unavailable)

`VALIDATION_2025_SUMMARY.json` transcribes the **five user-provided results**, not newly executed validations in this package. Mean matched-grid-cell MAE, equally weighted across five dates: Unified AI **6.227°C**, physics **6.169°C**, no-reflection **6.323°C**. These are exploratory comparisons against Landsat surface-temperature *proxies*, not field-measured roof accuracy. Three of five development dates favor Unified AI over no-reflection. Small differences must not be overstated, and wall-hotspot specialist accuracy is not validated by Landsat.

## Reading the results

Synthetic and observational data are kept distinct throughout, and each benchmark states the reference it is scored against. The displayed `review` flags indicate research screening, not verified safety or installation advice.

See `UNIFIED_DECISION_ENGINE_REPORT.md` for full details.

## Decision validation evidence (retrospective)

To audit actual candidate selections and guard against overstated observational claims, run `python decision_validation_gate.py` and open `outputs/decision_validation_gate/report.md`. This reruns archived roof and wall selection comparisons and scene-equal summary arithmetic without retraining. The evidence gate records the level of evidence each comparison supports. See `tests/test_decision_validation_gate.py`.
