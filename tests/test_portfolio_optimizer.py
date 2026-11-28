"""Checks the decision layer: knapsack exactness, budget safety, honest benchmarking."""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from portfolio_optimizer import (DEFAULT_CONFIG, annuity_factor, benchmark,  # noqa: E402
                                 baseline_selection, build_table, optimise,
                                 solve_knapsack, summarise, value_per_kwh_heat)


def _table(n=24, seed=7):
    rng = np.random.default_rng(seed)
    rankings = pd.DataFrame({
        'building_id': [str(1000 + i) for i in range(n)],
        'roof_area_m2': rng.uniform(80, 4000, n),
        'ai_solar_heat_avoided_kWh_simulated_day': rng.uniform(50, 10000, n),
        'physics_solar_heat_avoided_kWh_simulated_day': rng.uniform(50, 10000, n),
        'no_reflection_solar_heat_avoided_kWh_simulated_day': rng.uniform(20, 4000, n),
    })
    screenings = pd.DataFrame({
        'building_id': rankings.building_id,
        'roof_model_spread_kWh_simulated_day': rng.uniform(0, 60, n),
        'nearby_wall_reflection_change_kWh_all_roofs_reflective': rng.uniform(0, 1200, n),
        'neighbor_wall_count': rng.integers(1, 300, n),
        'review_status': 'PRIORITY · CHECK FACADES',
    })
    return build_table(rankings, screenings, DEFAULT_CONFIG)


def test_knapsack_matches_brute_force():
    rng = np.random.default_rng(11)
    for _ in range(6):
        n = 9
        costs = rng.uniform(1000, 90_000, n)
        scores = rng.uniform(-500, 90_000, n)
        budget = 220_000
        grid = 100.0
        got = solve_knapsack(costs, scores, budget, grid)
        best_val, best_set = 0.0, ()
        for r in range(n + 1):
            for combo in combinations(range(n), r):
                if sum(costs[i] for i in combo) > budget:
                    continue
                val = sum(max(0.0, scores[i]) for i in combo)
                if val > best_val:
                    best_val, best_set = val, combo
        got_val = sum(max(0.0, scores[i]) for i in got)
        # The grid rounds costs up, so the discrete optimum can be no better than
        # the continuous one; it must still be at least as good as the exact set
        # when that set fits the *rounded* budget, and never exceed the budget.
        assert sum(costs[i] for i in got) <= budget + 1e-9
        assert got_val >= best_val - 1e-6 or sum(costs[i] for i in best_set) > budget - grid * n


def test_optimiser_respects_budget_and_prefers_positive_value():
    table = _table()
    cfg = {**DEFAULT_CONFIG, 'budget_usd': 400_000.0}
    plan = optimise(table, cfg)
    assert plan.building_count >= 1
    assert plan.cost_usd <= cfg['budget_usd'] + 1e-9
    assert set(plan.selected).issubset(set(range(len(table))))
    assert len(set(plan.selected)) == plan.building_count


def test_zero_budget_selects_nothing():
    table = _table()
    plan = optimise(table, {**DEFAULT_CONFIG, 'budget_usd': 0.0})
    assert plan.building_count == 0 and plan.cost_usd == 0.0


def test_cost_model_includes_fixed_mobilisation():
    table = _table()
    expected = (DEFAULT_CONFIG['fixed_cost_per_building_usd']
                + table.roof_area_m2 * DEFAULT_CONFIG['cost_per_m2_usd'])
    assert np.allclose(table.cost_usd, expected)


def test_baselines_stay_within_budget():
    table = _table()
    for kind in ('biggest_roofs', 'highest_modeled_savings', 'best_value_per_dollar', 'random'):
        sel = baseline_selection(table, kind, 300_000.0)
        assert table.cost_usd.to_numpy()[sel].sum() <= 300_000.0 + 1e-9


def test_facade_shadow_price_changes_the_plan():
    table = _table()
    base = optimise(table, {**DEFAULT_CONFIG, 'budget_usd': 600_000.0})
    costly = optimise(table, {**DEFAULT_CONFIG, 'budget_usd': 600_000.0,
                              'facade_shadow_price_usd_per_kwh_day': 40.0})
    assert costly.facade_kwh_day <= base.facade_kwh_day + 1e-6


def test_benchmark_reports_capture_against_physics_oracle():
    table = _table()
    out = benchmark(table, {**DEFAULT_CONFIG, 'budget_usd': 600_000.0})
    names = {p['name'] for p in out['plans']}
    assert {'optimizer', 'biggest_roofs', 'highest_modeled_savings',
            'best_value_per_dollar', 'random'} <= names
    oracle = out['physics_oracle_upper_bound']['benefit_physics_kwh_day']
    for p in out['plans']:
        assert 0 <= p['share_of_physics_oracle_pathways_percent'] <= 100.0001
        assert p['benefit_physics_kwh_day'] <= oracle + 1e-6
    assert out['label'].startswith('SIMULATED')


def test_economics_are_transparent():
    assert value_per_kwh_heat(DEFAULT_CONFIG) == pytest.approx(
        0.10 * 0.22 / 3.5)
    assert annuity_factor(20.0, 0.0) == pytest.approx(20.0)
    assert annuity_factor(20.0, 0.06) < 20.0


def test_build_table_rejects_incomplete_join():
    rankings = pd.DataFrame({
        'building_id': ['1', '2'], 'roof_area_m2': [10.0, 20.0],
        'ai_solar_heat_avoided_kWh_simulated_day': [1.0, 2.0],
        'physics_solar_heat_avoided_kWh_simulated_day': [1.0, 2.0],
        'no_reflection_solar_heat_avoided_kWh_simulated_day': [1.0, 2.0]})
    screenings = pd.DataFrame({
        'building_id': ['1'], 'roof_model_spread_kWh_simulated_day': [0.1],
        'nearby_wall_reflection_change_kWh_all_roofs_reflective': [1.0],
        'review_status': ['x']})
    with pytest.raises(ValueError):
        build_table(rankings, screenings, DEFAULT_CONFIG)


def test_summarise_totals_are_consistent():
    table = _table()
    plan = summarise([0, 3], table, DEFAULT_CONFIG, 'x')
    assert plan.building_count == 2
    assert plan.cost_usd == pytest.approx(table.cost_usd[[0, 3]].sum())
    assert plan.benefit_ai_kwh_day == pytest.approx(
        table.benefit_ai_kwh_day[[0, 3]].sum())
