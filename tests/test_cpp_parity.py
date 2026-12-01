"""Parity and property tests between the C++17 and Python legalisers."""

import numpy as np
import pytest

from diffplace._cpp import get_cpp_lib, legalise_cpp
from diffplace.board import check_legality, compute_hpwl
from diffplace.generator import make_board
from diffplace.legaliser_py import legalise_python


def test_abi_version() -> None:
    assert get_cpp_lib().diffplace_abi_version() == 1


@pytest.mark.parametrize(
    "n,util,seed",
    [(25, 0.35, 4), (50, 0.35, 5), (60, 0.60, 6), (100, 0.60, 7)],
)
def test_cpp_and_python_legaliser_parity(n: int, util: float, seed: int) -> None:
    board = make_board(seed=seed, n=n, utilisation=util)
    rng = np.random.default_rng(seed + 50)
    for start_kind in ("random", "collapsed"):
        if start_kind == "random":
            tx = rng.uniform(-3.0, board.width + 3.0, size=n)
            ty = rng.uniform(-3.0, board.height + 3.0, size=n)
        else:
            tx = np.full(n, 0.5 * board.width)
            ty = np.full(n, 0.5 * board.height)

        px, py, p_ok = legalise_python(board, tx, ty)
        cx, cy, c_ok = legalise_cpp(board, tx, ty)
        assert c_ok is True and p_ok is True

        rep_c = check_legality(board, cx, cy)
        rep_p = check_legality(board, px, py)
        assert rep_c["legal"] is True
        assert rep_p["legal"] is True

        hpwl_c = compute_hpwl(board, cx, cy)
        hpwl_p = compute_hpwl(board, px, py)
        assert hpwl_c == pytest.approx(hpwl_p, rel=1e-6)
        assert np.allclose(cx, px, rtol=1e-9, atol=1e-9)
        assert np.allclose(cy, py, rtol=1e-9, atol=1e-9)


def test_cpp_legaliser_large_board_high_utilisation() -> None:
    board = make_board(seed=21, n=800, utilisation=0.60)
    rng = np.random.default_rng(22)
    tx = rng.uniform(0.0, board.width, size=800)
    ty = rng.uniform(0.0, board.height, size=800)
    cx, cy, ok = legalise_cpp(board, tx, ty)
    assert ok is True
    rep = check_legality(board, cx, cy)
    assert rep["legal"] is True
    assert rep["component_overlap_area"] == 0.0
    assert rep["keepout_overlap_area"] == 0.0
    assert rep["boundary_violation"] == 0.0
    assert rep["fixed_moved"] == 0.0


def test_dense_small_boards_macro_fallback_parity_and_legality() -> None:
    for seed in range(1, 16):
        board = make_board(seed=seed, n=50, utilisation=0.60)
        tx = np.full(50, 0.5 * board.width)
        ty = np.full(50, 0.5 * board.height)
        px, py, p_ok = legalise_python(board, tx, ty)
        cx, cy, c_ok = legalise_cpp(board, tx, ty)
        assert p_ok is True and c_ok is True
        assert check_legality(board, cx, cy)["legal"] is True
        assert check_legality(board, px, py)["legal"] is True
        assert compute_hpwl(board, cx, cy) == pytest.approx(
            compute_hpwl(board, px, py), rel=1e-6
        )
