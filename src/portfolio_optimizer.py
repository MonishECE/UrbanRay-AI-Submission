"""Budget-constrained retrofit portfolio optimizer over UrbanRay's *unchanged* model outputs.

The two trained specialists are not retrained, reweighted or modified here. This
module adds the decision layer the packaged dashboard was missing: a planner that
turns per-building model outputs into an actionable, budget-feasible retrofit
portfolio, and a benchmark that measures whether that layer helps a decision.

Value and comparator terms (all SIMULATED, kWh of modeled absorbed solar heat on
the packaged representative day):

  benefit   : regression specialist, dark-roof minus reflective-roof absorption
  comparator: indiependently trained hotspot specialist, same counterfactual
  facade    : modeled extra shortwave landing on walls near the building when ALL
              roofs are reflective. This is a neighbourhood scenario, NOT a causal
              effect of coating the selected roof alone.

Money is produced only from *user-supplied planning assumptions* (installed cost,
cooling-offset fraction, electricity price, HVAC coefficient of performance).
Nothing here is a quote, a measured saving, or an engineering approval.

Cost structure note: real cool-roof programmes carry a fixed mobilization /
access / inspection cost per building. That fixed term is what makes a
benefit-per-dollar ordering differ from an ordering by raw modeled savings, and
it is the reason a portfolio optimizer is worth having at all.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

# Planning defaults. Replace with a real bid before any decision.
DEFAULT_CONFIG: dict[str, float] = {
    'budget_usd': 500_000.0,
    'fixed_cost_per_building_usd': 4_500.0,
    'cost_per_m2_usd': 16.0,
    'facade_shadow_price_usd_per_kwh_day': 0.0,
    'program_years': 20.0,
    'discount_rate': 0.06,
    'equivalent_sunny_days_per_year': 120.0,
    'heat_to_load_fraction': 0.10,
    'electricity_price_usd_per_kwh': 0.22,
    'hvac_cop': 3.5,
    'risk_aversion': 0.0,
}
COST_GRID_USD = 500.0

BASELINE_PLANS = ('biggest_roofs', 'highest_modeled_savings', 'best_value_per_dollar')


@dataclass(frozen=True)
class Plan:
    name: str
    selected: list[int]
    cost_usd: float
    benefit_ai_kwh_day: float
    benefit_physics_kwh_day: float
    benefit_no_reflection_kwh_day: float
    facade_kwh_day: float
    pv_usd: float
    npv_usd: float
    simple_payback_years: float | None
    building_count: int

    def as_dict(self) -> dict:
        return asdict(self)


def annuity_factor(years: float, rate: float) -> float:
    """Present value of $1/year for `years` at `rate` (rate 0 -> years)."""
    if years <= 0:
        raise ValueError('program_years must be positive')
    if not np.isfinite(years) or not np.isfinite(rate):
        raise ValueError('non-finite economics')
    if abs(rate) < 1e-12:
        return float(years)
    if rate <= -1:
        raise ValueError('discount_rate must be greater than -100%')
    return float((1 - (1 + rate) ** (-years)) / rate)


def value_per_kwh_heat(cfg: dict) -> float:
    """$ of avoided cooling electricity per kWh of modeled absorbed solar heat.

    fraction of absorbed heat that reaches conditioned space
      x electricity price / HVAC coefficient of performance.
    """
    frac = float(cfg['heat_to_load_fraction'])
    price = float(cfg['electricity_price_usd_per_kwh'])
    cop = float(cfg['hvac_cop'])
    if not (0 <= frac <= 1) or price < 0 or cop <= 0:
        raise ValueError('invalid economics assumptions')
    return frac * price / cop


def build_table(rankings: pd.DataFrame, screenings: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Join the two packaged evidence tables into one planning table."""
    need_r = {'building_id', 'roof_area_m2', 'ai_solar_heat_avoided_kWh_simulated_day',
              'physics_solar_heat_avoided_kWh_simulated_day',
              'no_reflection_solar_heat_avoided_kWh_simulated_day'}
    need_s = {'building_id', 'roof_model_spread_kWh_simulated_day',
              'nearby_wall_reflection_change_kWh_all_roofs_reflective', 'review_status'}
    if not need_r.issubset(rankings.columns):
        raise ValueError(f'rankings missing {sorted(need_r - set(rankings))}')
    if not need_s.issubset(screenings.columns):
        raise ValueError(f'screenings missing {sorted(need_s - set(screenings))}')
    r = rankings.copy()
    s = screenings.copy()
    r['building_id'] = r.building_id.astype(str)
    s['building_id'] = s.building_id.astype(str)
    if r.building_id.duplicated().any() or s.building_id.duplicated().any():
        raise ValueError('duplicate building ids')
    # Keep only the screening columns that are actually new; both tables carry
    # roof_area_m2 and a suffix collision would silently break the join.
    keep = sorted(need_s) + (['neighbor_wall_count'] if 'neighbor_wall_count' in s else [])
    shared_area = 'roof_area_m2' in s.columns and 'roof_area_m2' in r.columns
    if shared_area:
        probe = r[['building_id', 'roof_area_m2']].merge(
            s[['building_id', 'roof_area_m2']], on='building_id', how='inner',
            validate='one_to_one', suffixes=('_r', '_s'))
        if not np.allclose(probe.roof_area_m2_r, probe.roof_area_m2_s, rtol=1e-6, atol=1e-6):
            raise ValueError('the two evidence tables disagree on rooftop area')
    table = r.merge(s[keep], on='building_id', how='inner', validate='one_to_one')
    if len(table) != len(r) or len(table) != len(s):
        raise ValueError(f'incomplete join: {len(table)} of {len(r)}/{len(s)}')
    table = table.rename(columns={
        'ai_solar_heat_avoided_kWh_simulated_day': 'benefit_ai_kwh_day',
        'physics_solar_heat_avoided_kWh_simulated_day': 'benefit_physics_kwh_day',
        'no_reflection_solar_heat_avoided_kWh_simulated_day': 'benefit_no_reflection_kwh_day',
        'roof_model_spread_kWh_simulated_day': 'spread_kwh_day',
        'nearby_wall_reflection_change_kWh_all_roofs_reflective': 'facade_kwh_day',
    })
    for col in ('benefit_ai_kwh_day', 'benefit_physics_kwh_day',
                'benefit_no_reflection_kwh_day', 'spread_kwh_day', 'facade_kwh_day'):
        table[col] = pd.to_numeric(table[col], errors='coerce').fillna(0.0).astype(float)
    table['cost_usd'] = (float(cfg['fixed_cost_per_building_usd'])
                         + table.roof_area_m2.astype(float) * float(cfg['cost_per_m2_usd']))
    if (table.cost_usd <= 0).any():
        raise ValueError('non-positive installed cost')
    vpk = value_per_kwh_heat(cfg)
    scale = annuity_factor(float(cfg['program_years']), float(cfg['discount_rate']))
    table['annual_value_usd'] = (table.benefit_ai_kwh_day
                                 * float(cfg['equivalent_sunny_days_per_year']) * vpk)
    table['pv_usd'] = table.annual_value_usd * scale
    # Risk-averse mode shrinks the benefit by the two specialists' relative
    # disagreement. This is an uncalibrated haircut, not a confidence interval.
    risk = float(cfg.get('risk_aversion', 0.0))
    if risk < 0:
        raise ValueError('risk_aversion must be non-negative')
    shrink = np.clip(1.0 - risk * (table.spread_kwh_day / table.benefit_ai_kwh_day.clip(lower=1.0)),
                     0.0, 1.0)
    table['pv_risk_adjusted_usd'] = table.pv_usd * shrink
    table['npv_usd'] = table.pv_risk_adjusted_usd - table.cost_usd
    table['simple_payback_years'] = np.where(
        table.annual_value_usd > 1e-9, table.cost_usd / table.annual_value_usd, np.inf)
    table['score'] = (table.npv_usd
                      - float(cfg['facade_shadow_price_usd_per_kwh_day']) * table.facade_kwh_day)
    return table.reset_index(drop=True)


def solve_knapsack(costs, scores, budget: float, grid: float = COST_GRID_USD) -> list[int]:
    """Exact 0/1 knapsack on a discrete cost grid. Returns selected row indices.

    Costs are rounded UP to the grid so the plan can never exceed the budget that
    the operator typed. Items with non-positive score are never selected.
    """
    costs = np.asarray(costs, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if costs.shape != scores.shape or costs.ndim != 1:
        raise ValueError('costs and scores must be equal-length vectors')
    if not np.isfinite(costs).all() or not np.isfinite(scores).all():
        raise ValueError('non-finite costs or scores')
    if budget < 0 or grid <= 0:
        raise ValueError('budget must be non-negative and grid positive')
    cap = int(np.floor(budget / grid))
    if cap <= 0:
        return []
    weights = np.ceil(costs / grid).astype(int)
    dp = np.zeros(cap + 1)
    keep = np.zeros((len(costs), cap + 1), dtype=bool)
    for i in range(len(costs)):
        w = int(weights[i])
        if w > cap or scores[i] <= 0:
            continue
        # Vectorised relaxation over capacities c in [w, cap].
        candidate = dp[:cap + 1 - w] + scores[i]
        better = candidate > dp[w:]
        if better.any():
            idx = np.flatnonzero(better) + w
            dp[idx] = candidate[better]
            keep[i, idx] = True
    chosen: list[int] = []
    c = cap
    for i in range(len(costs) - 1, -1, -1):
        if c <= 0:
            break
        if keep[i, c]:
            chosen.append(i)
            c -= int(weights[i])
    return sorted(chosen)


def _greedy_under_budget(order: list[int], costs: np.ndarray, budget: float,
                         facade=None, facade_cap: float | None = None) -> list[int]:
    used, picked = 0.0, []
    facade_used = 0.0
    for i in order:
        c = float(costs[i])
        if used + c > budget + 1e-9:
            continue
        if facade is not None and facade_cap is not None:
            add = float(facade[i])
            if facade_used + add > facade_cap + 1e-9:
                continue
            facade_used += add
        used += c
        picked.append(int(i))
    return sorted(picked)


def baseline_selection(table: pd.DataFrame, kind: str, budget: float,
                       facade_cap: float | None = None) -> list[int]:
    """Rules an operator would plausibly use without a portfolio optimizer."""
    costs = table.cost_usd.to_numpy()
    facade = table.facade_kwh_day.to_numpy()
    if kind == 'biggest_roofs':
        order = np.argsort(-table.roof_area_m2.to_numpy(), kind='stable')
    elif kind == 'highest_modeled_savings':
        order = np.argsort(-table.benefit_ai_kwh_day.to_numpy(), kind='stable')
    elif kind == 'best_value_per_dollar':
        ratio = table.benefit_ai_kwh_day.to_numpy() / costs
        order = np.argsort(-ratio, kind='stable')
    elif kind == 'random':
        order = np.random.default_rng(20261115).permutation(len(table))
    else:
        raise ValueError(f'unknown baseline {kind!r}')
    return _greedy_under_budget(list(order), costs, budget, facade, facade_cap)


def summarise(selected, table: pd.DataFrame, cfg: dict, name: str) -> Plan:
    sel = np.asarray(sorted(set(int(i) for i in selected)), dtype=int)
    part = table.iloc[sel]
    cost = float(part.cost_usd.sum()) if len(part) else 0.0
    pv = float(part.pv_risk_adjusted_usd.sum()) if len(part) else 0.0
    annual = float(part.annual_value_usd.sum()) if len(part) else 0.0
    payback = (cost / annual) if annual > 1e-9 else None
    return Plan(
        name=name, selected=[int(i) for i in sel], cost_usd=cost,
        benefit_ai_kwh_day=float(part.benefit_ai_kwh_day.sum()) if len(part) else 0.0,
        benefit_physics_kwh_day=float(part.benefit_physics_kwh_day.sum()) if len(part) else 0.0,
        benefit_no_reflection_kwh_day=float(part.benefit_no_reflection_kwh_day.sum()) if len(part) else 0.0,
        facade_kwh_day=float(part.facade_kwh_day.sum()) if len(part) else 0.0,
        pv_usd=pv, npv_usd=float(part.npv_usd.sum()) if len(part) else 0.0,
        simple_payback_years=None if payback is None else float(payback),
        building_count=len(sel))


def optimise(table: pd.DataFrame, cfg: dict) -> Plan:
    """The planner's plan: exact knapsack on risk-adjusted net present value."""
    chosen = solve_knapsack(table.cost_usd.to_numpy(), table.score.to_numpy(),
                            float(cfg['budget_usd']), COST_GRID_USD)
    return summarise(chosen, table, cfg, 'optimizer')


def benchmark(table: pd.DataFrame, cfg: dict) -> dict:
    """Does the decision layer help at the same budget?

    Every plan is chosen from AI outputs only, then scored against the independent
    multibounce-physics simulator labels. The physics *oracle* is an upper bound:
    it is what you could only pick if you already knew the simulator answer.
    """
    budget = float(cfg['budget_usd'])
    oracle = solve_knapsack(table.cost_usd.to_numpy(),
                            table.benefit_physics_kwh_day.to_numpy(), budget)
    oracle_plan = summarise(oracle, table, cfg, 'physics_oracle')
    plans = [optimise(table, cfg)]
    for kind in BASELINE_PLANS + ('random',):
        plans.append(summarise(baseline_selection(table, kind, budget), table, cfg, kind))
    rows = []
    for p in plans:
        share = (p.benefit_physics_kwh_day / oracle_plan.benefit_physics_kwh_day
                 if oracle_plan.benefit_physics_kwh_day > 0 else 0.0)
        # Both the oracle and each plan live on the $500 cost grid, so a plan may
        # marginally exceed the *discretised* oracle; clamp to keep the metric a
        # bounded share rather than a misleading >100%.
        rows.append({**p.as_dict(),
                     'share_of_physics_oracle_pathways_percent': round(100 * min(1.0, share), 2)})
    oracle_row = {**oracle_plan.as_dict(), 'share_of_physics_oracle_pathways_percent': 100.0}
    best_npv = max(r['npv_usd'] for r in rows)
    table_rows = []
    for r in rows:
        table_rows.append({**r,
                           'npv_gap_to_best_plan_usd': round(best_npv - r['npv_usd'], 2),
                           'npv_shortfall_vs_best_percent':
                               round(100 * (1 - r['npv_usd'] / best_npv), 2) if best_npv > 0 else 0.0})
    return {
        'label': 'SIMULATED decision benchmark; not an observed retrofit outcome',
        'config': {k: float(v) for k, v in cfg.items()},
        'value_per_kwh_heat_usd': value_per_kwh_heat(cfg),
        'annuity_factor': annuity_factor(float(cfg['program_years']), float(cfg['discount_rate'])),
        'budget_usd': budget,
        'cost_grid_usd': COST_GRID_USD,
        'grid_note': ('Costs are rounded up to a $500 grid so a plan can never exceed '
                      'the budget. Both the plan and the physics oracle use that grid, '
                      'so capture shares carry up to ~0.5% discretisation error.'),
        'physics_oracle_upper_bound': oracle_row,
        'plans': table_rows,
        'interpretation': (
            'All plans are selected from AI outputs only and then scored on the '
            'independent multibounce-physics labels. The optimizer maximises the '
            'operator objective (budget-feasible risk-adjusted NPV net of a facade '
            'shadow price); the baselines ignore the per-building fixed cost, the '
            'facade term, or both. Percentage gaps are simulator-referential and do '
            'not demonstrate field savings.'),
    }


def facade_diagnostic(table: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Buildings that dump the most modeled reflection on neighbouring facades.

    Values are whole-neighbourhood scenarios (all roofs reflective), not the
    causal effect of coating one roof.
    """
    cols = ['building_id', 'roof_area_m2', 'benefit_ai_kwh_day', 'facade_kwh_day',
            'neighbor_wall_count', 'review_status']
    out = table.sort_values('facade_kwh_day', ascending=False).head(top_k)
    return out[[c for c in cols if c in out.columns]].reset_index(drop=True)
