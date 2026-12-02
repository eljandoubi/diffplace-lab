"""PyTorch gradient-based placer with smooth wirelength and penalty schedules."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from diffplace._cpp import legalise_cpp, repair_decoupling_cpp
from diffplace.baselines import solve_quadratic_unlegalised
from diffplace.board import Board, check_legality, compute_hpwl
from diffplace.objectives import (
    boundary_penalty,
    build_constraint_tensors,
    chunked_overlap_penalty_and_area,
    decoupling_penalty,
    keepout_penalty,
)
from diffplace.wirelength import build_net_tensors, exact_hpwl_torch, smooth_wirelength


@dataclass
class PlacerConfig:
    """Configuration for gradient-based placement schedules and ablations."""

    max_iters: int = 260
    lr_init_frac: float = 0.025
    lr_final_frac: float = 0.001
    gamma_start_frac: float = 0.10
    gamma_end_frac: float = 0.005
    gamma_schedule: str = "annealed"
    lambda_init: float = 0.25
    lambda_growth: float = 1.032
    lambda_max: float = 400.0
    lambda_schedule: str = "ramped"
    overlap_tol: float = 1e-3
    init_mode: str = "centre"
    use_keepout: bool = True
    use_decoupling: bool = True
    stop_on_converge: bool = True
    chunk_size: int = 1024
    repair_decoupling: bool = False


def _sync_if_cuda(dev: torch.device) -> None:
    """Synchronise CUDA stream before and after wall-clock measurements."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _initial_positions(
    board: Board, seed: int, init_mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Build initial coordinates for movable and fixed components."""
    rng = np.random.default_rng(seed)
    w, h, fixed, x0, y0 = board.component_arrays()
    ix = x0.copy()
    iy = y0.copy()
    mov = ~fixed
    if not np.any(mov):
        return ix, iy

    xmin = board.edge_margin + 0.5 * w[mov]
    xmax = np.maximum(xmin, board.width - board.edge_margin - 0.5 * w[mov])
    ymin = board.edge_margin + 0.5 * h[mov]
    ymax = np.maximum(ymin, board.height - board.edge_margin - 0.5 * h[mov])
    min_dim = min(board.width, board.height)

    if init_mode == "centre":
        noise_std = 0.025 * min_dim
        ix[mov] = np.clip(
            0.5 * board.width + rng.normal(0.0, noise_std, size=int(np.sum(mov))),
            xmin,
            xmax,
        )
        iy[mov] = np.clip(
            0.5 * board.height + rng.normal(0.0, noise_std, size=int(np.sum(mov))),
            ymin,
            ymax,
        )
    elif init_mode == "random":
        ix[mov] = rng.uniform(xmin, xmax)
        iy[mov] = rng.uniform(ymin, ymax)
    elif init_mode == "quadratic":
        qx, qy = solve_quadratic_unlegalised(board)
        jitter = 1e-3 * min_dim
        ix[mov] = np.clip(
            qx[mov] + rng.normal(0.0, jitter, size=int(np.sum(mov))), xmin, xmax
        )
        iy[mov] = np.clip(
            qy[mov] + rng.normal(0.0, jitter, size=int(np.sum(mov))), ymin, ymax
        )
    else:
        raise ValueError(f"Unknown init_mode: {init_mode!r}")

    return ix, iy


def run_gradient_placer(
    board: Board,
    seed: int = 0,
    config: PlacerConfig | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Optimise smooth wirelength and penalties with Adam, then legalise in C++."""
    cfg = config if config is not None else PlacerConfig()
    dev = torch.device(device)
    _sync_if_cuda(dev)
    t_total_start = time.perf_counter()

    init_x, init_y = _initial_positions(board, seed=seed, init_mode=cfg.init_mode)
    nets = build_net_tensors(board, device=dev, dtype=torch.float32)
    ct = build_constraint_tensors(board, device=dev, dtype=torch.float32)

    mov_mask = ct.movable_mask
    mov_idx = torch.nonzero(mov_mask, as_tuple=False).squeeze(-1)

    base_x = torch.as_tensor(init_x, dtype=torch.float32, device=dev)
    base_y = torch.as_tensor(init_y, dtype=torch.float32, device=dev)

    if mov_idx.numel() == 0:
        _sync_if_cuda(dev)
        t_opt = time.perf_counter() - t_total_start
        t_leg0 = time.perf_counter()
        lx, ly, ok = legalise_cpp(board, init_x, init_y)
        t_leg = time.perf_counter() - t_leg0
        repair_sec = 0.0
        if cfg.repair_decoupling and ok:
            t_repair = time.perf_counter()
            repaired_x, repaired_y, repair_ok = repair_decoupling_cpp(board, lx, ly)
            repair_sec = time.perf_counter() - t_repair
            if repair_ok:
                lx, ly = repaired_x, repaired_y
            else:
                ok = False
        total_sec = time.perf_counter() - t_total_start
        hpwl_val = compute_hpwl(board, lx, ly)
        leg_rep = check_legality(board, lx, ly)
        return {
            "x": lx,
            "y": ly,
            "pre_x": init_x,
            "pre_y": init_y,
            "legal_ok": ok,
            "pre_hpwl": hpwl_val,
            "hpwl": hpwl_val,
            "iters_run": 0,
            "opt_sec": t_opt,
            "iter_sec": 0.0,
            "sec_per_iter": 0.0,
            "legal_sec": t_leg,
            "repair_sec": repair_sec,
            "elapsed_sec": total_sec,
            "final_overlap_ratio": 0.0,
            "pre_legality": leg_rep,
            "post_legality": leg_rep,
        }

    mx = torch.nn.Parameter(base_x[mov_idx].clone())
    my = torch.nn.Parameter(base_y[mov_idx].clone())

    min_dim = min(float(board.width), float(board.height))
    max_dim = max(float(board.width), float(board.height))
    lr_init = cfg.lr_init_frac * max_dim
    lr_final = cfg.lr_final_frac * min_dim
    opt = torch.optim.Adam([mx, my], lr=lr_init)

    gamma_hi = cfg.gamma_start_frac * min_dim
    gamma_lo = cfg.gamma_end_frac * min_dim

    if cfg.lambda_schedule == "ramped":
        lam = cfg.lambda_init
    elif cfg.lambda_schedule == "fixed_low":
        lam = 0.5
    elif cfg.lambda_schedule == "fixed_high":
        lam = 50.0
    else:
        raise ValueError(f"Unknown lambda_schedule: {cfg.lambda_schedule!r}")

    _sync_if_cuda(dev)
    t_loop_start = time.perf_counter()

    prev_check_hpwl: float | None = None
    iters_run = 0
    max_iters = max(1, cfg.max_iters)

    for it in range(max_iters):
        frac = it / float(max(1, max_iters - 1))
        lr_cur = lr_final + 0.5 * (lr_init - lr_final) * (
            1.0 + math.cos(math.pi * frac)
        )
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        if cfg.gamma_schedule == "annealed":
            gamma = gamma_hi * ((gamma_lo / gamma_hi) ** frac)
        elif cfg.gamma_schedule == "fixed_small":
            gamma = gamma_lo
        elif cfg.gamma_schedule == "fixed_large":
            gamma = gamma_hi
        else:
            raise ValueError(f"Unknown gamma_schedule: {cfg.gamma_schedule!r}")

        opt.zero_grad(set_to_none=True)
        full_x = base_x.index_put((mov_idx,), mx)
        full_y = base_y.index_put((mov_idx,), my)

        wl = smooth_wirelength(full_x, full_y, nets, gamma=gamma)
        ov_pen, ov_area = chunked_overlap_penalty_and_area(
            full_x, full_y, ct.w_inf, ct.h_inf, chunk_size=cfg.chunk_size
        )
        bd_pen = boundary_penalty(
            full_x[mov_idx],
            full_y[mov_idx],
            ct.xmin[mov_idx],
            ct.xmax[mov_idx],
            ct.ymin[mov_idx],
            ct.ymax[mov_idx],
        )

        pen_geom = ov_pen + 2.0 * bd_pen
        if cfg.use_keepout and ct.ko_x.numel() > 0:
            pen_geom = pen_geom + keepout_penalty(
                full_x[mov_idx],
                full_y[mov_idx],
                ct.w_raw[mov_idx],
                ct.h_raw[mov_idx],
                ct.ko_x,
                ct.ko_y,
                ct.ko_w,
                ct.ko_h,
            )

        loss = wl + lam * pen_geom
        if cfg.use_decoupling and ct.dec_cap.numel() > 0:
            dec_w = max(2.5, min(25.0, lam))
            loss = loss + dec_w * decoupling_penalty(
                full_x,
                full_y,
                ct.dec_cap,
                ct.dec_ic,
                ct.dec_dx,
                ct.dec_dy,
                ct.dec_dmax,
            )

        loss.backward()
        opt.step()
        iters_run = it + 1

        ov_ratio = float(ov_area.item()) / ct.total_comp_area
        if cfg.lambda_schedule == "ramped" and ov_ratio > cfg.overlap_tol:
            lam = min(cfg.lambda_max, lam * cfg.lambda_growth)

        if cfg.stop_on_converge and it >= int(0.65 * max_iters) and (it % 10 == 0):
            cur_hpwl = float(exact_hpwl_torch(full_x, full_y, nets).item())
            if (
                ov_ratio <= cfg.overlap_tol
                and prev_check_hpwl is not None
                and abs(cur_hpwl - prev_check_hpwl) / max(prev_check_hpwl, 1e-6) < 1e-3
            ):
                break
            prev_check_hpwl = cur_hpwl

    _sync_if_cuda(dev)
    iter_sec = time.perf_counter() - t_loop_start

    with torch.no_grad():
        final_x_t = base_x.index_put((mov_idx,), mx)
        final_y_t = base_y.index_put((mov_idx,), my)
        pre_x = final_x_t.detach().cpu().numpy().astype(np.float64)
        pre_y = final_y_t.detach().cpu().numpy().astype(np.float64)

    _sync_if_cuda(dev)
    opt_sec = time.perf_counter() - t_total_start

    t_leg0 = time.perf_counter()
    lx, ly, ok = legalise_cpp(board, pre_x, pre_y)
    legal_sec = time.perf_counter() - t_leg0
    repair_sec = 0.0
    if cfg.repair_decoupling and ok:
        t_repair = time.perf_counter()
        repaired_x, repaired_y, repair_ok = repair_decoupling_cpp(board, lx, ly)
        repair_sec = time.perf_counter() - t_repair
        if repair_ok:
            lx, ly = repaired_x, repaired_y
        else:
            ok = False
    total_sec = time.perf_counter() - t_total_start

    pre_hpwl = compute_hpwl(board, pre_x, pre_y)
    post_hpwl = compute_hpwl(board, lx, ly)
    pre_leg = check_legality(board, pre_x, pre_y)
    post_leg = check_legality(board, lx, ly)

    return {
        "x": lx,
        "y": ly,
        "pre_x": pre_x,
        "pre_y": pre_y,
        "legal_ok": ok,
        "pre_hpwl": pre_hpwl,
        "hpwl": post_hpwl,
        "iters_run": iters_run,
        "opt_sec": opt_sec,
        "iter_sec": iter_sec,
        "sec_per_iter": iter_sec / float(max(1, iters_run)),
        "legal_sec": legal_sec,
        "repair_sec": repair_sec,
        "elapsed_sec": total_sec,
        "final_overlap_ratio": float(pre_leg["overlap_ratio"]),
        "pre_legality": pre_leg,
        "post_legality": post_leg,
    }
