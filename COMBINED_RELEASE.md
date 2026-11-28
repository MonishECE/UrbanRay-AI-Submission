# UrbanRay AI 3.0 — Combined Decision Studio

**November 28, 2026 release.** Open `OPEN_URBANRAY.html`, then Combined Decision Studio. The original 3D explorer and individual-roof explorer are available from the same launch page. The new planner replaces the Lean edition's all-roofs-derived financial screening; it retains its annuity and electricity-value functions and budget-planning concept, but uses the research edition's 176 isolated alternatives instead. The original trained AI specialists, hybrid model, negative findings, and underlying evidence remain unchanged.

## What is new
- Multiple-choice knapsack on a $500 cost grid with one albedo per building, budget feasibility, sensitivity-weighted benefits, reflection penalties and an isolated peak screening threshold.
- Financial calculations convert mean instantaneous absorbed solar power (kW) using explicit equivalent sunshine hours/year; they do not interpret the source snapshots as kWh/day. All assumptions are illustrative. The default is 1,000 equivalent hours, 20% heat-to-load fraction, $0.22/kWh, COP 3.5, 20-year horizon, 6% discount, $4,500 fixed installation cost, $16/m² base cost and 1.15 high-albedo multiplier. A lower-value scenario (720 hours, 10% fraction, all other defaults unchanged) selects zero roofs. Neither case is a calibrated forecast.
- Four fixed default selection rules were independently rerun simultaneously using the converged diffuse shortwave solver, four archived dates and three ray seeds (48 plan/date/seed evaluations, excluding base solves). Results are in `outputs/portfolio/joint_default_SIMULATED.csv`. These are same-scene simulation checks, not independent field validation.
- The optimized additive portfolio selects 12 roofs for $496,985 under the illustrative $500,000 cap, with modeled screening NPV $447,608. Simultaneous mean roof absorption reduction is 6,668.60 kW and extra absorption on all walls is 717.89 kW. The value-per-dollar rule has modeled screening NPV $445,216 and lower simultaneous all-wall extra absorption (640.58 kW). No universal winner is claimed.
- Live UI changes recalculate additive screening only; joint results remain explicitly labeled as fixed defaults. Isolated wall metrics exclude the modified building, while joint wall metrics cover all walls. The peak threshold is not a portfolio safety cap. The financial model excludes maintenance, degradation, winter heating effects and other unmodeled costs.
- The hybrid AI remains a research comparator, not the source of financial decisions: three-bounce physics is still more accurate. No speed superiority or measured savings is claimed.

## Reproduce
```sh
python -m pip install -r requirements.txt
python run_joint_portfolio.py
python build_combined_studio.py
python -m pytest -q tests
```
Run `python verify_checksums.py` on the pristine extracted package before regenerating outputs; regeneration may change checksums. Existing intervention and hybrid training commands are in `UPGRADE_2026-11-28.md`.

## Verification and limitations
96 Python tests passed in the build environment. Chromium rendered the self-contained HTML from its content: default IDs matched Python, zero budget returned an empty plan, reset restored the plan, CSV download succeeded, and no JS errors were reported. Local file navigation was blocked by browser administrator policy, so the double-click launch itself was not tested here. The original 3D and retrofit interfaces are preserved, not retested in this integration. No new field measurements or cross-city validation are included. The additive optimizer is exact only on its discretized model; joint interacting-roof global optimality is not established.
