"""Tests for quadratic clique solve on a 3-component hand case and baselines."""

import pytest

from diffplace.baselines import (
    run_quadratic_placement,
    run_random_placement,
    solve_quadratic_unlegalised,
)
from diffplace.board import Board, Component, check_legality
from diffplace.generator import make_board


def test_quadratic_solve_three_component_hand_case() -> None:
    c0 = Component(
        0, "conn", 2.0, 2.0, [(0.5, 0.0), (0.0, 0.0)], fixed=True, x=1.0, y=2.0
    )
    c1 = Component(
        1, "ic", 2.0, 2.0, [(-1.0, 0.0), (1.0, 0.0)], fixed=False, x=0.0, y=0.0
    )
    c2 = Component(
        2, "conn", 2.0, 2.0, [(-0.5, 0.0), (0.0, 0.0)], fixed=True, x=13.0, y=8.0
    )
    # Net 0 (w=1): (1.5, 2) to (x1-1, y1) -> (x1 - 2.5)^2 + (y1 - 2)^2
    # Net 1 (w=1): (x1+1, y1) to (12.5, 8) -> (x1 - 11.5)^2 + (y1 - 8)^2
    # Net 2 (w=0.5): 0.5 * ((x1 - 2.5)^2 + (x1 - 13.5)^2)
    # Stationary point: 3*x1 = 22.0 -> x1 = 22/3, 3*y1 = 15.0 -> y1 = 5.0.
    board = Board(
        width=20.0,
        height=12.0,
        components=[c0, c1, c2],
        nets=[[(0, 0), (1, 0)], [(1, 1), (2, 0)], [(0, 0), (1, 0), (2, 0)]],
    )
    qx, qy = solve_quadratic_unlegalised(board, reg=1e-12)
    assert qx[0] == pytest.approx(1.0, abs=1e-12)
    assert qx[2] == pytest.approx(13.0, abs=1e-12)
    assert qx[1] == pytest.approx(22.0 / 3.0, rel=1e-9, abs=1e-9)
    assert qy[1] == pytest.approx(5.0, rel=1e-9, abs=1e-9)


def test_quadratic_beats_random_on_structured_board() -> None:
    board = make_board(seed=33, n=100, utilisation=0.35)
    q_res = run_quadratic_placement(board)
    r_res = run_random_placement(board, seed=33)
    assert q_res["legal_ok"] is True
    assert r_res["legal_ok"] is True
    assert check_legality(board, q_res["x"], q_res["y"])["geometrically_legal"] is True
    assert check_legality(board, r_res["x"], r_res["y"])["geometrically_legal"] is True
    assert q_res["hpwl"] < r_res["hpwl"]
