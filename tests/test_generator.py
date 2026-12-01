"""Unit tests for synthetic board generation and connectivity shuffling."""

from collections import Counter

import pytest

from diffplace.board import board_to_dict, pairwise_overlap_area_np
from diffplace.generator import make_board, shuffle_connectivity


@pytest.mark.parametrize("n,util", [(20, 0.35), (50, 0.35), (100, 0.60), (400, 0.35)])
def test_generator_invariants(n: int, util: float) -> None:
    board = make_board(seed=11, n=n, utilisation=util)
    assert len(board.components) == n

    comp_area = sum(c.width * c.height for c in board.components)
    board_area = board.width * board.height
    assert comp_area / board_area == pytest.approx(util, rel=1e-12)

    for c in board.components:
        assert 2 <= len(c.pins) <= 40
        for dx, dy in c.pins:
            assert abs(dx) <= 0.5 * c.width + 1e-9
            assert abs(dy) <= 0.5 * c.height + 1e-9

    for net in board.nets:
        assert len(net) >= 2
        comp_ids = [cid for cid, _ in net]
        assert len(set(comp_ids)) == len(comp_ids)
        for cid, pid in net:
            assert 0 <= cid < n
            assert 0 <= pid < len(board.components[cid].pins)

    # Fixed components must lie inside board margins, clear of keep-outs and each other.
    fixed_comps = [c for c in board.components if c.fixed]
    assert len(fixed_comps) >= 2
    for c in fixed_comps:
        assert c.x - 0.5 * c.width >= board.edge_margin - 1e-9
        assert c.x + 0.5 * c.width <= board.width - board.edge_margin + 1e-9
        assert c.y - 0.5 * c.height >= board.edge_margin - 1e-9
        assert c.y + 0.5 * c.height <= board.height - board.edge_margin + 1e-9

    fx = [c.x for c in fixed_comps]
    fy = [c.y for c in fixed_comps]
    fw = [c.width for c in fixed_comps]
    fh = [c.height for c in fixed_comps]
    assert pairwise_overlap_area_np(
        fx, fy, fw, fh, clearance=board.clearance
    ) == pytest.approx(0.0, abs=1e-12)
    assert len(board.keepouts) >= 1
    assert len(board.decoupling) >= 1


def test_generator_determinism() -> None:
    b1 = make_board(seed=42, n=80, utilisation=0.45)
    b2 = make_board(seed=42, n=80, utilisation=0.45)
    b3 = make_board(seed=43, n=80, utilisation=0.45)
    assert board_to_dict(b1) == board_to_dict(b2)
    assert board_to_dict(b1) != board_to_dict(b3)


def test_shuffle_connectivity_preserves_degrees_and_pin_counts() -> None:
    board = make_board(seed=9, n=120, utilisation=0.35)
    shuf = shuffle_connectivity(board, seed=109)

    assert [len(net) for net in shuf.nets] == [len(net) for net in board.nets]

    orig_stubs = Counter(pin for net in board.nets for pin in net)
    shuf_stubs = Counter(pin for net in shuf.nets for pin in net)
    assert shuf_stubs == orig_stubs

    orig_comp_deg = Counter(cid for net in board.nets for cid, _ in net)
    shuf_comp_deg = Counter(cid for net in shuf.nets for cid, _ in net)
    assert shuf_comp_deg == orig_comp_deg

    for net in shuf.nets:
        cids = [cid for cid, _ in net]
        assert len(set(cids)) == len(cids)
    assert shuf.nets != board.nets
