"""Property tests for the pure Python spiral-search legaliser."""

import numpy as np
import pytest

from diffplace.board import check_legality
from diffplace.generator import make_board
from diffplace.legaliser_py import legalise_python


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

        lx, ly, ok = legalise_python(board, x_in, y_in)
        assert ok is True
        rep = check_legality(board, lx, ly)
        assert rep["legal"] is True
        assert rep["component_overlap_area"] == 0.0
        assert rep["keepout_overlap_area"] == 0.0
        assert rep["boundary_violation"] == 0.0
        assert rep["fixed_moved"] == 0.0
