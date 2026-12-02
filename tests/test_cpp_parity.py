"""Parity and property tests between the C++17 and Python legalisers."""

import numpy as np
import pytest

from diffplace._cpp import get_cpp_lib, legalise_cpp, legalise_cpp_detailed
from diffplace.board import Board, Component, KeepOut, check_legality, compute_hpwl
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
        assert rep_c["geometrically_legal"] is True
        assert rep_p["geometrically_legal"] is True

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
    assert rep["geometrically_legal"] is True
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
        assert check_legality(board, cx, cy)["geometrically_legal"] is True
        assert check_legality(board, px, py)["geometrically_legal"] is True
        assert compute_hpwl(board, cx, cy) == pytest.approx(
            compute_hpwl(board, px, py), rel=1e-6
        )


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
def test_cpp_invalid_fixed_geometry_fails_without_placing(
    components: list[Component], keepouts: list[KeepOut], reason: str
) -> None:
    board = Board(12.0, 12.0, components, [], keepouts)
    target = np.full(len(components), 6.0)
    out_x, out_y, ok, actual_reason = legalise_cpp_detailed(board, target, target)

    assert ok is False
    assert actual_reason == reason
    np.testing.assert_array_equal(out_x, np.zeros(len(components)))
    np.testing.assert_array_equal(out_y, np.zeros(len(components)))


@pytest.mark.parametrize(
    "targets",
    [
        (np.zeros(1), np.zeros(2)),
        (np.array(["4"]), np.array([4.0])),
        (np.array([np.nan]), np.array([4.0])),
    ],
)
def test_cpp_rejects_invalid_target_arrays(
    targets: tuple[np.ndarray, np.ndarray],
) -> None:
    board = Board(12.0, 12.0, [Component(0, "mov", 2.0, 2.0, [])], [])
    with pytest.raises(ValueError):
        legalise_cpp_detailed(board, *targets)


def test_cpp_rejects_grid_indices_outside_integer_range() -> None:
    board = Board(1e20, 12.0, [Component(0, "mov", 2.0, 2.0, [])], [])
    out_x, out_y, ok, reason = legalise_cpp_detailed(
        board, np.array([4.0]), np.array([4.0])
    )

    assert ok is False
    assert reason == "invalid_input"
    np.testing.assert_array_equal(out_x, np.zeros(1))
    np.testing.assert_array_equal(out_y, np.zeros(1))


def test_native_keepout_rejects_exact_touch_accepted_by_area_verifier() -> None:
    board = Board(
        12.0,
        12.0,
        [Component(0, "mov", 2.0, 2.0, [])],
        [],
        [KeepOut(6.0, 4.0, 2.0, 2.0)],
    )
    target_x = np.array([4.0])
    target_y = np.array([4.0])

    verifier = check_legality(board, target_x, target_y)
    out_x, out_y, ok = legalise_cpp(board, target_x, target_y)

    assert verifier["geometrically_legal"] is True
    assert verifier["keepout_overlap_area"] == 0.0
    assert ok is True
    assert not np.array_equal(out_x, target_x) or not np.array_equal(out_y, target_y)
    assert check_legality(board, out_x, out_y)["geometrically_legal"] is True
