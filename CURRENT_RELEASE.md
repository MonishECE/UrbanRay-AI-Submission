> **Latest release (November 28, 2026):** Start with [OPEN_URBANRAY.html](OPEN_URBANRAY.html) and the [3-minute demo](DEMO_3MIN_GLOBAL_AI.md).

# UrbanRay AI — Current Release

> **Combined release (November 28, 2026):** Start at [OPEN_URBANRAY.html](OPEN_URBANRAY.html) and [COMBINED_RELEASE.md](COMBINED_RELEASE.md) for the integrated retrofit and financial planner. Historical instructions below describe earlier versions.

> **November 28 upgrade:** For the current individual-roof simulation, hybrid benchmark and new offline viewer, start with [UPGRADE_2026-11-28.md](UPGRADE_2026-11-28.md) and [Retrofit Explorer](outputs/intervention_upgrade/Retrofit_Explorer_OFFLINE.html). Content below documents the original release.

**Status:** Unified geometry-aware solar-radiation and reflection decision-engine research prototype.

## Open the app

Extract this ZIP and open `outputs/unified_decision_engine/dashboard/UrbanRay_AI_Explorer_OFFLINE.html` in your browser. No hosting or API key is required for the viewer.

## Current system

- One shared decision interface integrating a geometry-aware radiation regression model and a specialist facade-reflection hotspot model.
- NYC-based simplified scene of 88 buildings and 2,082 simulated surface patches.
- Roof-solar-heat screening, neighborhood facade context, decision review flags, physics comparator, and interactive maps.
- Reproducible software and packaged-evidence validation commands.

## Verification

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python verify_checksums.py
python competition_evidence_audit.py
python decision_validation_gate.py
```

## Evaluation interpretation

The specialist improves *simulation-referenced* reflection-hotspot selection against the direct-exposure comparator. Roof-selection top-K results do not improve upon the simple baseline in the included benchmark. The satellite analysis is exploratory and does not verify actual rooftop cooling or independent wall-reflection accuracy. The included records also document data lineage, model assumptions and reproducibility limits.

Begin at `JUDGE_START_HERE.md`. For the presentation, use `JUDGE_DEMO_2MIN.md`. For evidence see `COMPETITION_EVIDENCE_AUDIT.md` and `outputs/decision_validation_gate/report.md`.
