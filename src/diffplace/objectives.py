"""Differentiable overlap, boundary, keep-out, and decoupling objective terms."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from diffplace.board import Board


@dataclass
class TorchConstraintTensors:
    """Device tensors for placement geometry and constraint penalties."""

    w_raw: torch.Tensor
    h_raw: torch.Tensor
    w_inf: torch.Tensor
    h_inf: torch.Tensor
    xmin: torch.Tensor
    xmax: torch.Tensor
    ymin: torch.Tensor
    ymax: torch.Tensor
    movable_mask: torch.Tensor
    total_comp_area: float
    ko_x: torch.Tensor
    ko_y: torch.Tensor
    ko_w: torch.Tensor
    ko_h: torch.Tensor
    dec_cap: torch.Tensor
    dec_ic: torch.Tensor
    dec_dx: torch.Tensor
    dec_dy: torch.Tensor
    dec_dmax: torch.Tensor


def build_constraint_tensors(
    board: Board, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
) -> TorchConstraintTensors:
    """Convert board geometry, keep-outs, and decoupling rules to PyTorch tensors."""
    dev = torch.device(device)
    w_np, h_np, fixed_np, _, _ = board.component_arrays()
    w_raw = torch.as_tensor(w_np, dtype=dtype, device=dev)
    h_raw = torch.as_tensor(h_np, dtype=dtype, device=dev)
    w_inf = w_raw + float(board.clearance)
    h_inf = h_raw + float(board.clearance)
    xmin = float(board.edge_margin) + 0.5 * w_raw
    xmax = float(board.width - board.edge_margin) - 0.5 * w_raw
    ymin = float(board.edge_margin) + 0.5 * h_raw
    ymax = float(board.height - board.edge_margin) - 0.5 * h_raw
    movable_mask = torch.as_tensor(~fixed_np, dtype=torch.bool, device=dev)
    total_area = float((w_np * h_np).sum()) if len(w_np) else 1.0

    if board.keepouts:
        ko_x = torch.tensor([k.x for k in board.keepouts], dtype=dtype, device=dev)
        ko_y = torch.tensor([k.y for k in board.keepouts], dtype=dtype, device=dev)
        ko_w = torch.tensor([k.width for k in board.keepouts], dtype=dtype, device=dev)
        ko_h = torch.tensor([k.height for k in board.keepouts], dtype=dtype, device=dev)
    else:
        ko_x = torch.zeros(0, dtype=dtype, device=dev)
        ko_y = torch.zeros(0, dtype=dtype, device=dev)
        ko_w = torch.zeros(0, dtype=dtype, device=dev)
        ko_h = torch.zeros(0, dtype=dtype, device=dev)

    if board.decoupling:
        dec_cap = torch.tensor(
            [r.cap_id for r in board.decoupling], dtype=torch.long, device=dev
        )
        dec_ic = torch.tensor(
            [r.ic_id for r in board.decoupling], dtype=torch.long, device=dev
        )
        dec_dx = torch.tensor(
            [board.components[r.ic_id].pins[r.ic_pin][0] for r in board.decoupling],
            dtype=dtype,
            device=dev,
        )
        dec_dy = torch.tensor(
            [board.components[r.ic_id].pins[r.ic_pin][1] for r in board.decoupling],
            dtype=dtype,
            device=dev,
        )
        dec_dmax = torch.tensor(
            [r.d_max for r in board.decoupling], dtype=dtype, device=dev
        )
    else:
        dec_cap = torch.zeros(0, dtype=torch.long, device=dev)
        dec_ic = torch.zeros(0, dtype=torch.long, device=dev)
        dec_dx = torch.zeros(0, dtype=dtype, device=dev)
        dec_dy = torch.zeros(0, dtype=dtype, device=dev)
        dec_dmax = torch.zeros(0, dtype=dtype, device=dev)

    return TorchConstraintTensors(
        w_raw=w_raw,
        h_raw=h_raw,
        w_inf=w_inf,
        h_inf=h_inf,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        movable_mask=movable_mask,
        total_comp_area=max(total_area, 1e-12),
        ko_x=ko_x,
        ko_y=ko_y,
        ko_w=ko_w,
        ko_h=ko_h,
        dec_cap=dec_cap,
        dec_ic=dec_ic,
        dec_dx=dec_dx,
        dec_dy=dec_dy,
        dec_dmax=dec_dmax,
    )


def chunked_overlap_penalty_and_area(
    x: torch.Tensor,
    y: torch.Tensor,
    w_inf: torch.Tensor,
    h_inf: torch.Tensor,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute normalised pairwise overlap penalty and exact inflated overlap area."""
    n = x.shape[0]
    if n <= 1:
        z = (x.sum() + y.sum()) * 0.0
        return z, z.detach()

    pen_total = x.new_zeros(())
    area_total = x.new_zeros(())
    xj = x.unsqueeze(0)
    yj = y.unsqueeze(0)
    wj = w_inf.unsqueeze(0)
    hj = h_inf.unsqueeze(0)

    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        xi = x[i0:i1].unsqueeze(1)
        yi = y[i0:i1].unsqueeze(1)
        wi = w_inf[i0:i1].unsqueeze(1)
        hi = h_inf[i0:i1].unsqueeze(1)

        px = torch.relu(0.5 * (wi + wj) - torch.abs(xi - xj))
        py = torch.relu(0.5 * (hi + hj) - torch.abs(yi - yj))
        scale = 0.5 * (torch.minimum(wi, wj) + torch.minimum(hi, hj)).clamp_min(1e-6)
        pair_pen = torch.triu((px * py) / scale, diagonal=i0 + 1)
        pen_total = pen_total + pair_pen.sum()

        with torch.no_grad():
            ox = torch.minimum(px.detach(), torch.minimum(wi, wj))
            oy = torch.minimum(py.detach(), torch.minimum(hi, hj))
            area_total = area_total + torch.triu(ox * oy, diagonal=i0 + 1).sum()

    return pen_total, area_total


def boundary_penalty(
    x: torch.Tensor,
    y: torch.Tensor,
    xmin: torch.Tensor,
    xmax: torch.Tensor,
    ymin: torch.Tensor,
    ymax: torch.Tensor,
) -> torch.Tensor:
    """Penalise excursions of component rectangles outside board edge margins."""
    vx = torch.relu(xmin - x) + torch.relu(x - xmax)
    vy = torch.relu(ymin - y) + torch.relu(y - ymax)
    return (vx + 0.5 * vx * vx + vy + 0.5 * vy * vy).sum()


def keepout_penalty(
    x: torch.Tensor,
    y: torch.Tensor,
    w_raw: torch.Tensor,
    h_raw: torch.Tensor,
    ko_x: torch.Tensor,
    ko_y: torch.Tensor,
    ko_w: torch.Tensor,
    ko_h: torch.Tensor,
) -> torch.Tensor:
    """Penalise overlap between components and rectangular keep-out zones."""
    if ko_x.numel() == 0 or x.numel() == 0:
        return (x.sum() + y.sum()) * 0.0
    xi = x.unsqueeze(1)
    yi = y.unsqueeze(1)
    wi = w_raw.unsqueeze(1)
    hi = h_raw.unsqueeze(1)
    kx = ko_x.unsqueeze(0)
    ky = ko_y.unsqueeze(0)
    kw = ko_w.unsqueeze(0)
    kh = ko_h.unsqueeze(0)
    px = torch.relu(0.5 * (wi + kw) - torch.abs(xi - kx))
    py = torch.relu(0.5 * (hi + kh) - torch.abs(yi - ky))
    scale = 0.5 * (torch.minimum(wi, kw) + torch.minimum(hi, kh)).clamp_min(1e-6)
    return ((px * py) / scale).sum()


def decoupling_penalty(
    x: torch.Tensor,
    y: torch.Tensor,
    dec_cap: torch.Tensor,
    dec_ic: torch.Tensor,
    dec_dx: torch.Tensor,
    dec_dy: torch.Tensor,
    dec_dmax: torch.Tensor,
) -> torch.Tensor:
    """Penalise decoupling capacitor distances exceeding d_max from target IC pins."""
    if dec_cap.numel() == 0:
        return (x.sum() + y.sum()) * 0.0
    dx = x[dec_cap] - (x[dec_ic] + dec_dx)
    dy = y[dec_cap] - (y[dec_ic] + dec_dy)
    dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
    excess = torch.relu(dist - dec_dmax)
    return (excess + 0.5 * excess * excess).sum()
