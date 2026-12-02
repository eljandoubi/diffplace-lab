"""Tests for C++ simulated annealing legality, best-state tracking, and determinism."""

import numpy as np
import pytest

from diffplace.board import (
    Board,
    Component,
    check_legality,
    compute_hpwl,
    decoupling_distances,
)
from diffplace.generator import make_board
from diffplace.sa import SAParams, run_simulated_annealing


@pytest.mark.parametrize("n,util", [(40, 0.35), (60, 0.60)])
def test_sa_legality_improvement_and_best_tracking(n: int, util: float) -> None:
    board = make_board(seed=15, n=n, utilisation=util)
    res = run_simulated_annealing(
        board,
        seed=99,
        budget_sec=0.0,
        max_moves=25000,
        params=SAParams(
            c_t0=1.5, r_cool=3e-4, p_swap=0.2, s_scale=0.25, dec_weight=0.0
        ),
        use_decoupling=False,
    )
    assert res["legal_ok"] is True
    assert res["total_moves"] == 25000
    assert res["accepted_moves"] > 0

    rep = check_legality(board, res["x"], res["y"])
    assert res["post_legality"] == rep
    assert rep["geometrically_legal"] is True
    assert rep["component_overlap_area"] == 0.0
    assert rep["keepout_overlap_area"] == 0.0
    assert rep["boundary_violation"] == 0.0
    assert rep["fixed_moved"] == 0.0

    # Incremental wirelength in C++ must match exact Python HPWL and beat random start.
    exact = compute_hpwl(board, res["x"], res["y"])
    assert res["best_hpwl"] == pytest.approx(exact, rel=1e-10)
    assert res["best_hpwl"] <= res["initial_hpwl"] + 1e-9
    assert res["best_hpwl"] <= res["final_hpwl"] + 1e-9
    assert res["best_hpwl"] < 0.85 * res["initial_hpwl"]


def test_sa_fixed_moves_determinism_and_wallclock_budget() -> None:
    board = make_board(seed=18, n=50, utilisation=0.35)
    r1 = run_simulated_annealing(board, seed=77, budget_sec=0.0, max_moves=8000)
    r2 = run_simulated_annealing(board, seed=77, budget_sec=0.0, max_moves=8000)
    assert np.allclose(r1["x"], r2["x"], rtol=0.0, atol=0.0)
    assert np.allclose(r1["y"], r2["y"], rtol=0.0, atol=0.0)
    assert r1["best_hpwl"] == r2["best_hpwl"]

    # Wall-clock budget check every 1000 moves stops cleanly and returns a legal board.
    r_timed = run_simulated_annealing(board, seed=78, budget_sec=0.08)
    assert r_timed["total_moves"] >= 1000
    assert (
        check_legality(board, r_timed["x"], r_timed["y"])["geometrically_legal"] is True
    )
    expired = run_simulated_annealing(board, seed=80, budget_sec=1e-9)
    assert expired["total_moves"] == 0
    assert expired["legal_ok"] is True

    # Pure shift moves (p_swap=0.0) must also lower HPWL substantially on their own.
    r_shift = run_simulated_annealing(
        board,
        seed=79,
        budget_sec=0.0,
        max_moves=15000,
        params=SAParams(c_t0=1.2, r_cool=3e-4, p_swap=0.0, s_scale=0.25),
        use_decoupling=False,
    )
    assert r_shift["best_hpwl"] < 0.85 * r_shift["initial_hpwl"]


def test_sa_incremental_energy_matches_full_recomputation() -> None:
    board = make_board(seed=15, n=40, utilisation=0.35)
    params = SAParams(c_t0=1.5, r_cool=3e-4, p_swap=0.2, s_scale=0.25)
    result = run_simulated_annealing(
        board,
        seed=99,
        budget_sec=0.0,
        max_moves=8000,
        params=params,
        use_decoupling=True,
    )

    final_hpwl = compute_hpwl(board, result["final_x"], result["final_y"])
    best_dist, limits = decoupling_distances(board, result["x"], result["y"])
    final_dist, _ = decoupling_distances(board, result["final_x"], result["final_y"])
    best_dec_cost = params.dec_weight * float(
        np.sum(np.maximum(0.0, best_dist - limits))
    )
    final_dec_cost = params.dec_weight * float(
        np.sum(np.maximum(0.0, final_dist - limits))
    )

    assert result["final_hpwl"] == pytest.approx(final_hpwl, rel=1e-10, abs=1e-9)
    assert result["best_energy"] == pytest.approx(
        result["best_hpwl"] + best_dec_cost, rel=1e-10, abs=1e-9
    )
    assert result["final_energy"] == pytest.approx(
        final_hpwl + final_dec_cost, rel=1e-10, abs=1e-9
    )


def test_sa_rejects_invalid_fixed_geometry_before_moves() -> None:
    board = Board(
        12.0,
        12.0,
        [
            Component(0, "fixed", 2.0, 2.0, [], True, 4.0, 4.0),
            Component(1, "fixed", 2.0, 2.0, [], True, 4.0, 4.0),
        ],
        [],
    )
    result = run_simulated_annealing(board, seed=7, budget_sec=0.0, max_moves=100)

    assert result["legal_ok"] is False
    assert result["total_moves"] == 0
    np.testing.assert_array_equal(result["x"], np.zeros(2))
    np.testing.assert_array_equal(result["y"], np.zeros(2))
