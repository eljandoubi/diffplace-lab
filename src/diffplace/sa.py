"""Python interface to the single-threaded C++17 simulated annealing baseline."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np

from diffplace._cpp import _keepout_flat, get_cpp_lib
from diffplace.board import Board, check_legality


@dataclass
class SAParams:
    """Hyperparameters for geometric-cooling simulated annealing."""

    c_t0: float = 1.5
    r_cool: float = 3e-4
    p_swap: float = 0.2
    s_scale: float = 0.25
    dec_weight: float = 4.0


def _validate_decoupling(board: Board) -> None:
    """Reject rules that would index outside the component and pin arrays."""
    count = len(board.components)
    for rule in board.decoupling:
        if not (0 <= rule.cap_id < count and 0 <= rule.ic_id < count):
            raise ValueError("A decoupling rule names a component outside the board")
        if not 0 <= rule.ic_pin < len(board.components[rule.ic_id].pins):
            raise ValueError("A decoupling rule names a pin the component lacks")
        if not np.isfinite(rule.d_max) or rule.d_max <= 0.0:
            raise ValueError("A decoupling distance must be finite and positive")


def run_simulated_annealing(
    board: Board,
    seed: int,
    budget_sec: float,
    params: SAParams | None = None,
    max_moves: int = 0,
    use_decoupling: bool = True,
) -> dict[str, Any]:
    """Run C++ simulated annealing from a legalised random start within budget_sec."""
    if not np.isfinite(budget_sec) or (budget_sec <= 0.0 and max_moves <= 0):
        raise ValueError("Give a finite budget_sec above 0 or a positive max_moves")
    if use_decoupling:
        _validate_decoupling(board)
    cfg = params if params is not None else SAParams()
    n = len(board.components)
    out_x = np.zeros(n, dtype=np.float64)
    out_y = np.zeros(n, dtype=np.float64)
    final_x = np.zeros(n, dtype=np.float64)
    final_y = np.zeros(n, dtype=np.float64)
    stats = np.zeros(8, dtype=np.float64)
    if n == 0:
        return {
            "x": out_x,
            "y": out_y,
            "final_x": final_x,
            "final_y": final_y,
            "legal_ok": True,
            "initial_hpwl": 0.0,
            "best_hpwl": 0.0,
            "final_hpwl": 0.0,
            "best_energy": 0.0,
            "final_energy": 0.0,
            "total_moves": 0,
            "accepted_moves": 0,
            "elapsed_sec": 0.0,
        }

    lib = get_cpp_lib()
    w, h, fixed_bool, x0, y0 = board.component_arrays()
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    h_c = np.ascontiguousarray(h, dtype=np.float64)
    f_c = np.ascontiguousarray(fixed_bool, dtype=np.uint8)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)
    y0_c = np.ascontiguousarray(y0, dtype=np.float64)
    ko_c = _keepout_flat(board)

    packed = board.packed_nets()
    net_off_c = np.ascontiguousarray(packed.net_offsets, dtype=np.int32)
    pin_comp_c = np.ascontiguousarray(
        packed.pin_comp if len(packed.pin_comp) else [0], dtype=np.int32
    )
    pin_dx_c = np.ascontiguousarray(
        packed.pin_dx if len(packed.pin_dx) else [0.0], dtype=np.float64
    )
    pin_dy_c = np.ascontiguousarray(
        packed.pin_dy if len(packed.pin_dy) else [0.0], dtype=np.float64
    )

    n_dec = len(board.decoupling) if use_decoupling else 0
    if n_dec > 0:
        dec_cap_c = np.ascontiguousarray(
            [r.cap_id for r in board.decoupling], dtype=np.int32
        )
        dec_ic_c = np.ascontiguousarray(
            [r.ic_id for r in board.decoupling], dtype=np.int32
        )
        dec_dx_c = np.ascontiguousarray(
            [board.components[r.ic_id].pins[r.ic_pin][0] for r in board.decoupling],
            dtype=np.float64,
        )
        dec_dy_c = np.ascontiguousarray(
            [board.components[r.ic_id].pins[r.ic_pin][1] for r in board.decoupling],
            dtype=np.float64,
        )
        dec_dmax_c = np.ascontiguousarray(
            [r.d_max for r in board.decoupling], dtype=np.float64
        )
    else:
        dec_cap_c = np.zeros(1, dtype=np.int32)
        dec_ic_c = np.zeros(1, dtype=np.int32)
        dec_dx_c = np.zeros(1, dtype=np.float64)
        dec_dy_c = np.zeros(1, dtype=np.float64)
        dec_dmax_c = np.zeros(1, dtype=np.float64)

    dbl_p = ctypes.POINTER(ctypes.c_double)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    ok = lib.diffplace_anneal(
        n,
        float(board.width),
        float(board.height),
        float(board.clearance),
        float(board.edge_margin),
        w_c.ctypes.data_as(dbl_p),
        h_c.ctypes.data_as(dbl_p),
        f_c.ctypes.data_as(u8_p),
        x0_c.ctypes.data_as(dbl_p),
        y0_c.ctypes.data_as(dbl_p),
        len(board.keepouts),
        ko_c.ctypes.data_as(dbl_p),
        packed.num_nets,
        net_off_c.ctypes.data_as(i32_p),
        pin_comp_c.ctypes.data_as(i32_p),
        pin_dx_c.ctypes.data_as(dbl_p),
        pin_dy_c.ctypes.data_as(dbl_p),
        n_dec,
        dec_cap_c.ctypes.data_as(i32_p),
        dec_ic_c.ctypes.data_as(i32_p),
        dec_dx_c.ctypes.data_as(dbl_p),
        dec_dy_c.ctypes.data_as(dbl_p),
        dec_dmax_c.ctypes.data_as(dbl_p),
        float(cfg.dec_weight if use_decoupling else 0.0),
        int(seed),
        float(budget_sec),
        int(max_moves),
        float(cfg.c_t0),
        float(cfg.r_cool),
        float(cfg.p_swap),
        float(cfg.s_scale),
        out_x.ctypes.data_as(dbl_p),
        out_y.ctypes.data_as(dbl_p),
        final_x.ctypes.data_as(dbl_p),
        final_y.ctypes.data_as(dbl_p),
        stats.ctypes.data_as(dbl_p),
    )
    final_legality = check_legality(board, out_x, out_y)
    return {
        "x": out_x,
        "y": out_y,
        "final_x": final_x,
        "final_y": final_y,
        "legal_ok": bool(ok == 1 and final_legality["geometrically_legal"]),
        "post_legality": final_legality,
        "initial_hpwl": float(stats[0]),
        "best_hpwl": float(stats[1]),
        "final_hpwl": float(stats[2]),
        "total_moves": int(round(stats[3])),
        "accepted_moves": int(round(stats[4])),
        "elapsed_sec": float(stats[5]),
        "final_energy": float(stats[6]),
        "best_energy": float(stats[7]),
    }
