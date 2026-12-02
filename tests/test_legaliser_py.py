"""Property tests for the pure Python spiral-search legaliser."""

import numpy as np
import pytest

from diffplace.board import Board, Component, KeepOut, check_legality
from diffplace.generator import make_board
from diffplace.legaliser_py import legalise_python_detailed


@pytest.mark.parametrize("n,util,seed", [(30, 0.35, 1), (50, 0.60, 2), (80, 0.60, 3)])
def test_python_legaliser_satisfies_all_hard_constraints(
    n: int, util: float, seed: int
) -> None:
    board = make_board(seed=seed, n=n, utilisation=util)
    rng = np.random.default_rng(seed + 100)
    # Test both random scattered start and adversarial all-collapsed-at-centre start.
    for mode in ("random", "collapsed"):
        if mode == "random":
            x_in = rng.uniform(-5.0, board.width + 5.0, size=n)
            y_in = rng.uniform(-5.0, board.height + 5.0, size=n)
        else:
            x_in = np.full(n, 0.5 * board.width)
            y_in = np.full(n, 0.5 * board.height)

        lx, ly, ok, reason = legalise_python_detailed(board, x_in, y_in)
        assert ok is True and reason == "ok"
        rep = check_legality(board, lx, ly)
        assert rep["geometrically_legal"] is True
        assert rep["component_overlap_area"] == 0.0
        assert rep["keepout_overlap_area"] == 0.0
        assert rep["boundary_violation"] == 0.0
        assert rep["fixed_moved"] == 0.0


@pytest.mark.parametrize(
    ("components", "keepouts", "reason"),
    [
        (
            [
                Component(0, "fixed", 2.0, 2.0, [], True, 4.0, 4.0),
                Component(1, "fixed", 2.0, 2.0, [], True, 4.0, 4.0),
            ],
            [],
            "fixed_overlap",
        ),
        (
            [Component(0, "fixed", 2.0, 2.0, [], True, 1.0, 4.0)],
            [],
            "fixed_outside_board",
        ),
        (
            [Component(0, "fixed", 2.0, 2.0, [], True, 4.0, 4.0)],
            [KeepOut(4.0, 4.0, 1.0, 1.0)],
            "fixed_keepout_overlap",
        ),
    ],
)
def test_invalid_fixed_geometry_fails_without_placing(
    components: list[Component], keepouts: list[KeepOut], reason: str
) -> None:
    board = Board(12.0, 12.0, components, [], keepouts)
    target = np.full(len(components), 6.0)
    out_x, out_y, ok, actual_reason = legalise_python_detailed(board, target, target)

    assert ok is False
    assert actual_reason == reason
    np.testing.assert_array_equal(out_x, np.zeros(len(components)))
    np.testing.assert_array_equal(out_y, np.zeros(len(components)))
