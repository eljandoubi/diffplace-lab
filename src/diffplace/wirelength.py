"""Smooth weighted-average wirelength using scatter_reduce and index_add."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from diffplace.board import Board


@dataclass
class TorchNetTensors:
    """Device tensors for vectorised active-net wirelength evaluation."""

    num_nets: int
    pin_comp: torch.Tensor
    pin_dx: torch.Tensor
    pin_dy: torch.Tensor
    pin_net: torch.Tensor


def build_net_tensors(
    board: Board, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
) -> TorchNetTensors:
    """Pack active board nets (degree <= 50) into flat PyTorch tensors."""
    packed = board.packed_nets()
    dev = torch.device(device)
    return TorchNetTensors(
        num_nets=packed.num_nets,
        pin_comp=torch.as_tensor(packed.pin_comp, dtype=torch.long, device=dev),
        pin_dx=torch.as_tensor(packed.pin_dx, dtype=dtype, device=dev),
        pin_dy=torch.as_tensor(packed.pin_dy, dtype=dtype, device=dev),
        pin_net=torch.as_tensor(packed.pin_net, dtype=torch.long, device=dev),
    )


def _wa_1d(
    p: torch.Tensor, pin_net: torch.Tensor, num_nets: int, gamma: float
) -> torch.Tensor:
    """Compute max-shifted weighted-average span per net along one coordinate axis."""
    if num_nets == 0:
        return p.new_zeros(())
    inv_gamma = 1.0 / max(float(gamma), 1e-12)
    p_det = p.detach()

    p_max = p.new_zeros(num_nets)
    p_min = p.new_zeros(num_nets)
    p_max.scatter_reduce_(0, pin_net, p_det, reduce="amax", include_self=False)
    p_min.scatter_reduce_(0, pin_net, p_det, reduce="amin", include_self=False)

    diff_pos = p - p_max[pin_net]
    w_pos = torch.exp(diff_pos * inv_gamma)
    num_pos = p.new_zeros(num_nets)
    den_pos = p.new_zeros(num_nets)
    num_pos.index_add_(0, pin_net, diff_pos * w_pos)
    den_pos.index_add_(0, pin_net, w_pos)

    diff_neg = p - p_min[pin_net]
    w_neg = torch.exp(-diff_neg * inv_gamma)
    num_neg = p.new_zeros(num_nets)
    den_neg = p.new_zeros(num_nets)
    num_neg.index_add_(0, pin_net, diff_neg * w_neg)
    den_neg.index_add_(0, pin_net, w_neg)

    span = (p_max - p_min) + (num_pos / den_pos) - (num_neg / den_neg)
    return span.sum()


def smooth_wirelength(
    x: torch.Tensor, y: torch.Tensor, nets: TorchNetTensors, gamma: float
) -> torch.Tensor:
    """Compute smooth weighted-average wirelength summed over all active nets."""
    if nets.num_nets == 0:
        return (x.sum() + y.sum()) * 0.0
    x_rel = x - x.detach().mean()
    y_rel = y - y.detach().mean()
    px = x_rel[nets.pin_comp] + nets.pin_dx
    py = y_rel[nets.pin_comp] + nets.pin_dy
    return _wa_1d(px, nets.pin_net, nets.num_nets, gamma) + _wa_1d(
        py, nets.pin_net, nets.num_nets, gamma
    )


def exact_hpwl_torch(
    x: torch.Tensor, y: torch.Tensor, nets: TorchNetTensors
) -> torch.Tensor:
    """Compute exact non-smooth half-perimeter wirelength on device tensors."""
    if nets.num_nets == 0:
        return x.new_zeros(())
    px = (x[nets.pin_comp] + nets.pin_dx).detach()
    py = (y[nets.pin_comp] + nets.pin_dy).detach()
    xmax = px.new_zeros(nets.num_nets).scatter_reduce_(
        0, nets.pin_net, px, reduce="amax", include_self=False
    )
    xmin = px.new_zeros(nets.num_nets).scatter_reduce_(
        0, nets.pin_net, px, reduce="amin", include_self=False
    )
    ymax = py.new_zeros(nets.num_nets).scatter_reduce_(
        0, nets.pin_net, py, reduce="amax", include_self=False
    )
    ymin = py.new_zeros(nets.num_nets).scatter_reduce_(
        0, nets.pin_net, py, reduce="amin", include_self=False
    )
    return ((xmax - xmin) + (ymax - ymin)).sum()
