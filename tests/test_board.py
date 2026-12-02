"""Unit tests for board geometry, HPWL, legality checks, and JSON I/O."""

import json
from pathlib import Path

import numpy as np
import pytest

from diffplace.board import (
    Board,
    Component,
    DecouplingRule,
    KeepOut,
    board_from_dict,
    board_to_dict,
    check_legality,
    compute_hpwl,
    load_board,
    pairwise_overlap_area_np,
    save_board,
)


def _hand_board() -> Board:
    c0 = Component(
        0, "conn", 2.0, 2.0, [(0.5, 0.0), (-0.5, 0.0)], fixed=True, x=2.0, y=5.0
    )
    c1 = Component(
        1, "ic", 4.0, 4.0, [(-2.0, 0.0), (2.0, 1.0)], fixed=False, x=10.0, y=5.0
    )
    c2 = Component(
        2, "cap", 1.0, 1.0, [(-0.4, 0.0), (0.4, 0.0)], fixed=False, x=13.5, y=6.0
    )
    nets = [
        [(0, 0), (1, 0)],
        [(1, 1), (2, 0), (0, 1)],
    ]
    keepouts = [KeepOut(x=16.0, y=2.0, width=2.0, height=2.0)]
    dec = [DecouplingRule(cap_id=2, ic_id=1, ic_pin=1, d_max=3.0)]
    return Board(
        width=20.0,
        height=12.0,
        components=[c0, c1, c2],
        nets=nets,
        keepouts=keepouts,
        decoupling=dec,
        clearance=0.2,
        edge_margin=0.5,
    )


def test_hpwl_hand_calculation_and_high_degree_filter() -> None:
    board = _hand_board()
    x = np.array([2.0, 10.0, 13.5])
    y = np.array([5.0, 5.0, 6.0])
    # Net 0 pins: (2.5, 5.0) and (8.0, 5.0) -> dx=5.5, dy=0.0
    # Net 1 pins: (12.0, 6.0), (13.1, 6.0), (1.5, 5.0) -> dx=11.6, dy=1.0
    assert compute_hpwl(board, x, y) == pytest.approx(18.1, abs=1e-12)

    # Add a 51-pin net; it must be ignored by max_net_degree=50.
    big_comps = [
        Component(i, "p", 1.0, 1.0, [(0.0, 0.0), (0.1, 0.0)], x=float(i), y=2.0)
        for i in range(52)
    ]
    big_net = [(i, 0) for i in range(51)]
    small_net = [(0, 0), (10, 0)]
    b2 = Board(
        width=100.0, height=10.0, components=big_comps, nets=[big_net, small_net]
    )
    xb = np.array([float(i) for i in range(52)])
    yb = np.full(52, 2.0)
    assert compute_hpwl(b2, xb, yb) == pytest.approx(10.0, abs=1e-12)


def test_pairwise_overlap_hand_cases() -> None:
    # Two 2x2 components with clearance 0.2 -> inflated 2.2x2.2.
    # At dx=2.1, dy=0.0: x overlap = 2.2 - 2.1 = 0.1, y overlap = 2.2 -> area = 0.22.
    x = np.array([0.0, 2.1])
    y = np.array([0.0, 0.0])
    w = np.array([2.0, 2.0])
    h = np.array([2.0, 2.0])
    assert pairwise_overlap_area_np(x, y, w, h, clearance=0.2) == pytest.approx(
        0.22, abs=1e-12
    )
    # At dx=2.2, dy=0.0: exact clearance boundary -> zero overlap.
    assert pairwise_overlap_area_np(
        np.array([0.0, 2.2]), y, w, h, clearance=0.2
    ) == pytest.approx(0.0, abs=1e-12)
    # Chunked evaluation matches single-chunk evaluation.
    rng = np.random.default_rng(7)
    xr = rng.uniform(0.0, 15.0, size=45)
    yr = rng.uniform(0.0, 15.0, size=45)
    wr = rng.uniform(1.0, 3.0, size=45)
    hr = rng.uniform(1.0, 3.0, size=45)
    a_full = pairwise_overlap_area_np(xr, yr, wr, hr, clearance=0.2, chunk_size=100)
    a_chunk = pairwise_overlap_area_np(xr, yr, wr, hr, clearance=0.2, chunk_size=11)
    assert a_chunk == pytest.approx(a_full, rel=1e-12, abs=1e-12)


def test_legality_and_json_roundtrip(tmp_path: Path) -> None:
    board = _hand_board()
    x = np.array([2.0, 10.0, 13.5])
    y = np.array([5.0, 5.0, 6.0])
    rep = check_legality(board, x, y)
    assert rep["geometrically_legal"] is True
    assert rep["decoupling_violations"] == 0

    # Move cap away to violate decoupling without breaking hard placement legality.
    rep_dec = check_legality(
        board, np.array([2.0, 10.0, 17.5]), np.array([5.0, 5.0, 9.0])
    )
    assert rep_dec["geometrically_legal"] is True
    assert rep_dec["decoupling_violations"] == 1

    # Move fixed component -> illegal.
    rep_fix = check_legality(board, np.array([2.1, 10.0, 13.5]), y)
    assert rep_fix["geometrically_legal"] is False
    assert rep_fix["fixed_moved"] == pytest.approx(0.1, abs=1e-12)

    # Overlap keep-out -> illegal.
    rep_ko = check_legality(
        board, np.array([2.0, 10.0, 16.0]), np.array([5.0, 5.0, 2.0])
    )
    assert rep_ko["geometrically_legal"] is False
    assert rep_ko["keepout_overlap_area"] == pytest.approx(1.0, abs=1e-12)

    out = tmp_path / "board.json"
    save_board(board, out)
    loaded = load_board(out)
    assert compute_hpwl(loaded, x, y) == pytest.approx(
        compute_hpwl(board, x, y), abs=1e-12
    )
    assert check_legality(loaded, x, y)["geometrically_legal"] is True


def test_full_precision_layout_roundtrip_preserves_legality() -> None:
    board = _hand_board()
    x = np.array([2.0000000123, 10.0000000456, 13.5000000789])
    y = np.array([5.0000000321, 5.0000000654, 6.0000000987])
    payload = json.loads(
        json.dumps(
            {
                "board": board_to_dict(board),
                "x": [float(value) for value in x],
                "y": [float(value) for value in y],
            }
        )
    )
    restored_board = board_from_dict(payload["board"])
    restored_x = np.asarray(payload["x"], dtype=np.float64)
    restored_y = np.asarray(payload["y"], dtype=np.float64)

    np.testing.assert_array_equal(restored_x, x)
    np.testing.assert_array_equal(restored_y, y)
    assert check_legality(restored_board, restored_x, restored_y)["geometrically_legal"]
