"""Tests for the PyTorch gradient placer, schedules, and legalised output."""

import pytest

from diffplace.baselines import run_random_placement
from diffplace.generator import make_board
from diffplace.placer import PlacerConfig, run_gradient_placer


@pytest.mark.parametrize("util", [0.35, 0.60])
def test_gradient_placer_produces_legal_placement_beating_random(util: float) -> None:
    board = make_board(seed=25, n=60, utilisation=util)
    rand_res = run_random_placement(board, seed=25)
    grad_res = run_gradient_placer(
        board,
        seed=25,
        config=PlacerConfig(max_iters=160),
        device="cpu",
    )
    assert grad_res["legal_ok"] is True
    assert grad_res["post_legality"]["geometrically_legal"] is True
    assert grad_res["post_legality"]["component_overlap_area"] == 0.0
    assert grad_res["post_legality"]["keepout_overlap_area"] == 0.0
    assert grad_res["post_legality"]["boundary_violation"] == 0.0
    assert grad_res["post_legality"]["fixed_moved"] == 0.0
    assert grad_res["final_overlap_ratio"] == pytest.approx(
        grad_res["pre_legality"]["overlap_ratio"], rel=1e-12, abs=1e-12
    )
    assert grad_res["hpwl"] < 0.70 * rand_res["hpwl"]


def test_gradient_placer_ablation_modes_run_cleanly() -> None:
    board = make_board(seed=29, n=35, utilisation=0.35)
    for g_sched in ("annealed", "fixed_small", "fixed_large"):
        res = run_gradient_placer(
            board,
            seed=1,
            config=PlacerConfig(max_iters=40, gamma_schedule=g_sched),
        )
        assert res["post_legality"]["geometrically_legal"] is True

    for l_sched, init_m in [("fixed_low", "random"), ("fixed_high", "quadratic")]:
        res = run_gradient_placer(
            board,
            seed=2,
            config=PlacerConfig(
                max_iters=40, lambda_schedule=l_sched, init_mode=init_m
            ),
        )
        assert res["post_legality"]["geometrically_legal"] is True


def test_gradient_placer_opt_in_decoupling_repair_is_nonincreasing() -> None:
    board = make_board(seed=41, n=60, utilisation=0.35)
    base = run_gradient_placer(
        board, seed=4, config=PlacerConfig(max_iters=80), device="cpu"
    )
    repaired = run_gradient_placer(
        board,
        seed=4,
        config=PlacerConfig(max_iters=80, repair_decoupling=True),
        device="cpu",
    )

    assert repaired["repair_sec"] > 0.0
    assert repaired["post_legality"]["geometrically_legal"] is True
    assert (
        repaired["post_legality"]["decoupling_violations"]
        <= base["post_legality"]["decoupling_violations"]
    )
