"""Tests for smooth weighted-average wirelength gradients, bounds, and stability."""

import numpy as np
import pytest
import torch

from diffplace.board import compute_hpwl
from diffplace.generator import make_board
from diffplace.wirelength import build_net_tensors, exact_hpwl_torch, smooth_wirelength


def test_wirelength_gradient_matches_finite_differences_float64() -> None:
    board = make_board(seed=3, n=16, utilisation=0.35)
    nets = build_net_tensors(board, dtype=torch.float64)
    rng = np.random.default_rng(19)
    x0 = rng.uniform(1.0, board.width - 1.0, size=16)
    y0 = rng.uniform(1.0, board.height - 1.0, size=16)

    # Also include an exact coordinate tie to test tie stability.
    x0[3] = x0[2] - board.components[3].pins[0][0] + board.components[2].pins[0][0]

    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(y0, dtype=torch.float64, requires_grad=True)
    gamma = 1.25
    val = smooth_wirelength(x, y, nets, gamma=gamma)
    val.backward()
    assert x.grad is not None and y.grad is not None
    gx = x.grad.detach().numpy()
    gy = y.grad.detach().numpy()

    eps = 1e-6
    for i in range(16):
        xp = x0.copy()
        xm = x0.copy()
        xp[i] += eps
        xm[i] -= eps
        fp = smooth_wirelength(
            torch.tensor(xp, dtype=torch.float64),
            torch.tensor(y0, dtype=torch.float64),
            nets,
            gamma,
        ).item()
        fm = smooth_wirelength(
            torch.tensor(xm, dtype=torch.float64),
            torch.tensor(y0, dtype=torch.float64),
            nets,
            gamma,
        ).item()
        assert gx[i] == pytest.approx((fp - fm) / (2 * eps), rel=1e-7, abs=1e-7)

        yp = y0.copy()
        ym = y0.copy()
        yp[i] += eps
        ym[i] -= eps
        fp_y = smooth_wirelength(
            torch.tensor(x0, dtype=torch.float64),
            torch.tensor(yp, dtype=torch.float64),
            nets,
            gamma,
        ).item()
        fm_y = smooth_wirelength(
            torch.tensor(x0, dtype=torch.float64),
            torch.tensor(ym, dtype=torch.float64),
            nets,
            gamma,
        ).item()
        assert gy[i] == pytest.approx((fp_y - fm_y) / (2 * eps), rel=1e-7, abs=1e-7)


def test_smooth_wirelength_below_hpwl_and_converges_as_gamma_shrinks() -> None:
    board = make_board(seed=5, n=30, utilisation=0.4)
    nets = build_net_tensors(board, dtype=torch.float64)
    rng = np.random.default_rng(23)
    x0 = rng.uniform(2.0, board.width - 2.0, size=30)
    y0 = rng.uniform(2.0, board.height - 2.0, size=30)
    xt = torch.tensor(x0, dtype=torch.float64)
    yt = torch.tensor(y0, dtype=torch.float64)

    hpwl = compute_hpwl(board, x0, y0)
    assert exact_hpwl_torch(xt, yt, nets).item() == pytest.approx(hpwl, rel=1e-12)

    gammas = [5.0, 1.0, 0.2, 0.02, 0.001]
    vals = [smooth_wirelength(xt, yt, nets, gamma=g).item() for g in gammas]
    for v in vals:
        assert v <= hpwl + 1e-9
    # Decreasing gamma tightens the lower bound monotonically on typical configurations
    # and converges tightly to exact HPWL as gamma -> 0.
    assert vals[-1] == pytest.approx(hpwl, rel=1e-4)
    assert vals[0] < vals[-1]


def test_stability_with_coordinates_near_1e4() -> None:
    board = make_board(seed=8, n=24, utilisation=0.35)
    rng = np.random.default_rng(31)
    base_x = rng.uniform(1.0, 20.0, size=24)
    base_y = rng.uniform(1.0, 20.0, size=24)
    shift = 1.0e4

    # In float64, shifting coordinates by +1e4 leaves value and gradients unchanged.
    nets64 = build_net_tensors(board, dtype=torch.float64)
    xb64 = torch.tensor(base_x, dtype=torch.float64, requires_grad=True)
    yb64 = torch.tensor(base_y, dtype=torch.float64, requires_grad=True)
    wb64 = smooth_wirelength(xb64, yb64, nets64, gamma=0.05)
    wb64.backward()

    xs64 = torch.tensor(base_x + shift, dtype=torch.float64, requires_grad=True)
    ys64 = torch.tensor(base_y + shift, dtype=torch.float64, requires_grad=True)
    ws64 = smooth_wirelength(xs64, ys64, nets64, gamma=0.05)
    ws64.backward()
    assert ws64.item() == pytest.approx(wb64.item(), rel=1e-10, abs=1e-10)
    assert xs64.grad is not None and xb64.grad is not None
    assert ys64.grad is not None and yb64.grad is not None
    assert torch.allclose(xs64.grad, xb64.grad, rtol=1e-10, atol=1e-10)
    assert torch.allclose(ys64.grad, yb64.grad, rtol=1e-10, atol=1e-10)

    # In float32 near 1e4, value and gradients stay finite and match float64.
    nets32 = build_net_tensors(board, dtype=torch.float32)
    xs32 = torch.tensor(base_x + shift, dtype=torch.float32, requires_grad=True)
    ys32 = torch.tensor(base_y + shift, dtype=torch.float32, requires_grad=True)
    ws32 = smooth_wirelength(xs32, ys32, nets32, gamma=0.05)
    ws32.backward()
    assert torch.isfinite(ws32)
    assert xs32.grad is not None and ys32.grad is not None
    assert torch.all(torch.isfinite(xs32.grad))
    assert torch.all(torch.isfinite(ys32.grad))

    xref = xs32.detach().to(torch.float64).requires_grad_(True)
    yref = ys32.detach().to(torch.float64).requires_grad_(True)
    wref = smooth_wirelength(xref, yref, nets64, gamma=0.05)
    wref.backward()
    assert ws32.item() == pytest.approx(wref.item(), rel=1e-5, abs=1e-3)
    assert xref.grad is not None and yref.grad is not None
    assert torch.allclose(xs32.grad.double(), xref.grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(ys32.grad.double(), yref.grad, rtol=1e-4, atol=1e-4)
