"""Tests for overlap area, chunk invariance, and constraint penalty gradient signs."""

import numpy as np
import pytest
import torch

from diffplace.board import pairwise_overlap_area_np
from diffplace.generator import make_board
from diffplace.objectives import (
    boundary_penalty,
    build_constraint_tensors,
    chunked_overlap_penalty_and_area,
    decoupling_penalty,
    keepout_penalty,
)


def test_overlap_area_hand_cases_and_chunk_invariance() -> None:
    x = torch.tensor([0.0, 2.1], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    w_inf = torch.tensor([2.2, 2.2], dtype=torch.float64)
    h_inf = torch.tensor([2.2, 2.2], dtype=torch.float64)
    pen, area = chunked_overlap_penalty_and_area(x, y, w_inf, h_inf)
    assert area.item() == pytest.approx(0.22, abs=1e-12)
    assert pen.item() == pytest.approx(0.22 / 2.2, abs=1e-12)

    board = make_board(seed=13, n=40, utilisation=0.5)
    ct = build_constraint_tensors(board, dtype=torch.float64)
    rng = np.random.default_rng(17)
    x_np = rng.uniform(2.0, board.width - 2.0, size=40)
    y_np = rng.uniform(2.0, board.height - 2.0, size=40)

    xt1 = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    yt1 = torch.tensor(y_np, dtype=torch.float64, requires_grad=True)
    p1, a1 = chunked_overlap_penalty_and_area(
        xt1, yt1, ct.w_inf, ct.h_inf, chunk_size=1024
    )
    p1.backward()

    xt2 = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    yt2 = torch.tensor(y_np, dtype=torch.float64, requires_grad=True)
    p2, a2 = chunked_overlap_penalty_and_area(
        xt2, yt2, ct.w_inf, ct.h_inf, chunk_size=7
    )
    p2.backward()

    w_np, h_np, _, _, _ = board.component_arrays()
    ref_area = pairwise_overlap_area_np(
        x_np, y_np, w_np, h_np, clearance=board.clearance
    )
    assert a1.item() == pytest.approx(ref_area, rel=1e-12, abs=1e-12)
    assert a2.item() == pytest.approx(ref_area, rel=1e-12, abs=1e-12)
    assert p2.item() == pytest.approx(p1.item(), rel=1e-12, abs=1e-12)
    assert xt1.grad is not None and xt2.grad is not None
    assert yt1.grad is not None and yt2.grad is not None
    assert torch.allclose(xt1.grad, xt2.grad, rtol=1e-12, atol=1e-12)
    assert torch.allclose(yt1.grad, yt2.grad, rtol=1e-12, atol=1e-12)


def test_overlap_penalty_gradient_repels_even_when_passive_inside_bga() -> None:
    # Comp 0: 14x14 BGA at (10, 10); Comp 1: 1x0.5 cap inside at (11, 10.5).
    x = torch.tensor([10.0, 11.0], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([10.0, 10.5], dtype=torch.float64, requires_grad=True)
    w_inf = torch.tensor([14.2, 1.2], dtype=torch.float64)
    h_inf = torch.tensor([14.2, 0.7], dtype=torch.float64)

    pen, area = chunked_overlap_penalty_and_area(x, y, w_inf, h_inf)
    assert area.item() == pytest.approx(1.2 * 0.7, abs=1e-12)
    pen.backward()
    assert x.grad is not None and y.grad is not None
    # Descent (-grad) pushes comp 1 right (+x) and up (+y), away from comp 0.
    assert x.grad[1].item() < 0.0
    assert x.grad[0].item() > 0.0
    assert y.grad[1].item() < 0.0
    assert y.grad[0].item() > 0.0

    # Separated beyond clearance -> zero penalty and zero gradient.
    xs = torch.tensor([10.0, 20.0], dtype=torch.float64, requires_grad=True)
    ys = torch.tensor([10.0, 10.0], dtype=torch.float64, requires_grad=True)
    pen_sep, area_sep = chunked_overlap_penalty_and_area(xs, ys, w_inf, h_inf)
    pen_sep.backward()
    assert pen_sep.item() == 0.0
    assert area_sep.item() == 0.0
    assert xs.grad is not None and torch.all(xs.grad == 0.0)


def test_boundary_keepout_and_decoupling_gradient_signs() -> None:
    # Boundary: component 0 below xmin, component 1 above xmax.
    x = torch.tensor([0.2, 19.9], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([5.0, 5.0], dtype=torch.float64, requires_grad=True)
    xmin = torch.tensor([1.0, 1.0], dtype=torch.float64)
    xmax = torch.tensor([19.0, 19.0], dtype=torch.float64)
    ymin = torch.tensor([1.0, 1.0], dtype=torch.float64)
    ymax = torch.tensor([9.0, 9.0], dtype=torch.float64)
    bp = boundary_penalty(x, y, xmin, xmax, ymin, ymax)
    # Violations: 0.8 -> 0.8 + 0.32 = 1.12; 0.9 -> 0.9 + 0.405 = 1.305 -> sum 2.425.
    assert bp.item() == pytest.approx(2.425, abs=1e-12)
    bp.backward()
    assert x.grad is not None and y.grad is not None
    assert x.grad[0].item() < 0.0  # pushes x[0] right toward xmin
    assert x.grad[1].item() > 0.0  # pushes x[1] left toward xmax
    assert torch.all(y.grad == 0.0)
    bp_inside = boundary_penalty(
        torch.tensor([5.0, 10.0], dtype=torch.float64),
        y.detach(),
        xmin,
        xmax,
        ymin,
        ymax,
    )
    assert bp_inside.item() == 0.0

    # Keep-out at (10, 10) size (4, 4); comp at (11, 10) size (2, 2) -> push +x.
    xk = torch.tensor([11.0], dtype=torch.float64, requires_grad=True)
    yk = torch.tensor([10.0], dtype=torch.float64, requires_grad=True)
    kp = keepout_penalty(
        xk,
        yk,
        torch.tensor([2.0], dtype=torch.float64),
        torch.tensor([2.0], dtype=torch.float64),
        torch.tensor([10.0], dtype=torch.float64),
        torch.tensor([10.0], dtype=torch.float64),
        torch.tensor([4.0], dtype=torch.float64),
        torch.tensor([4.0], dtype=torch.float64),
    )
    kp.backward()
    assert xk.grad is not None
    assert xk.grad[0].item() < 0.0

    # Decoupling: IC at (5, 5) with pin offset (1, 0) -> pin at (6, 5).
    # Cap at (11, 5) -> distance 5.0 > d_max=3.0 -> gradient pulls cap left (grad > 0).
    xd = torch.tensor([5.0, 11.0], dtype=torch.float64, requires_grad=True)
    yd = torch.tensor([5.0, 5.0], dtype=torch.float64, requires_grad=True)
    dp = decoupling_penalty(
        xd,
        yd,
        torch.tensor([1], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([3.0], dtype=torch.float64),
    )
    dp.backward()
    assert xd.grad is not None
    assert xd.grad[1].item() > 0.0  # -grad pulls cap left toward IC pin
    assert xd.grad[0].item() < 0.0  # -grad pulls IC right toward cap

    # Within d_max -> zero decoupling penalty.
    xd_ok = torch.tensor([5.0, 8.0], dtype=torch.float64, requires_grad=True)
    dp_ok = decoupling_penalty(
        xd_ok,
        yd.detach(),
        torch.tensor([1], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([3.0], dtype=torch.float64),
    )
    assert dp_ok.item() == 0.0
