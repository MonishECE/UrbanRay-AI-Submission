# Global AI Builder's Challenge — recording plan (about 3 minutes)

Record the actual screen and use your own words. Show the complete workflow, not just slides. Use the current release and present simulated results as simulated.

| Time | On screen | Suggested narration |
|---|---|---|
| 0:00–0:22 | Home and original 3D explorer | Reflective roofs can reduce absorbed sunlight, but nearby buildings affect shading and reflections. NYC already operates a cool-roof program. UrbanRay helps a planner screen which roofs to investigate under a budget. |
| 0:22–0:48 | 3D explorer radiation / hotspot AI modes | We model 88 buildings and 2,082 surface patches. Geometry-aware AI estimates radiation and identifies reflection hotspots. The original AI model and current hybrid are distinct from the physics solver used for retrofit decisions. |
| 0:48–1:25 | Studio: reset, update $500k, show selected roofs and comparison, export CSV | A planner enters budget and assumptions. The tool screens 176 individually simulated options, selects 12 roofs for $496,985 in this illustrative scenario, and compares alternative selection strategies. Export provides the chosen buildings. |
| 1:25–1:50 | $250k preset, then $2m preset | Changing the budget yields six roofs at $250k and 34 at $2m, without exceeding either budget. Reset reproduces the default result. |
| 1:50–2:15 | Negative budget, reset, custom-plan status | Invalid input is detected without deleting the last valid plan. Custom portfolios show a warning that their joint physics has not been computed, rather than presenting unsupported results. |
| 2:15–2:40 | AI evidence section, model comparison | Our hybrid model reduced synthetic error to 0.632 W/m² versus 0.800 for ridge and 0.648 for random forest. Three-bounce physics was still better, so we keep converged physics for decisions. |
| 2:40–3:00 | Default joint-physics comparison, close on studio | This is preliminary decision support, not verified energy savings. We combine geometry, AI, radiation physics and budget optimization to make roof screening more transparent. This release adds intervention modeling, planning and reliability features to the earlier research prototype. |

Only state what the screen and actual work support. Include detailed citations, result tables and limitations in the description; judges need not see every check in the video.
