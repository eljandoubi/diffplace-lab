"""Sparse quadratic clique placement and uniform random legalised baselines."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from diffplace._cpp import legalise_cpp
from diffplace.board import Board, compute_hpwl


def solve_quadratic_unlegalised(
    board: Board, reg: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the unlegalised clique-model quadratic wirelength linear system."""
    n = len(board.components)
    w, h, fixed, x0, y0 = board.component_arrays()
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    mov_ids = np.flatnonzero(~fixed)
    m = len(mov_ids)
    if m == 0:
        return x0.copy(), y0.copy()

    m_idx = np.full(n, -1, dtype=np.int32)
    m_idx[mov_ids] = np.arange(m, dtype=np.int32)

    diag = np.full(m, reg, dtype=np.float64)
    bx = np.full(m, reg * 0.5 * board.width, dtype=np.float64)
    by = np.full(m, reg * 0.5 * board.height, dtype=np.float64)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for net in board.nets:
        k = len(net)
        if k < 2 or k > board.max_net_degree:
            continue
        weight = 1.0 / float(k - 1)
        for a in range(k):
            ci, pi = net[a]
            dxi, dyi = board.components[ci].pins[pi]
            mi = int(m_idx[ci])
            for b in range(a + 1, k):
                cj, pj = net[b]
                if ci == cj:
                    continue
                dxj, dyj = board.components[cj].pins[pj]
                mj = int(m_idx[cj])
                if mi >= 0 and mj >= 0:
                    diag[mi] += weight
                    diag[mj] += weight
                    rows.append(mi)
                    cols.append(mj)
                    vals.append(-weight)
                    rows.append(mj)
                    cols.append(mi)
                    vals.append(-weight)
                    bx[mi] += weight * (dxj - dxi)
                    bx[mj] += weight * (dxi - dxj)
                    by[mi] += weight * (dyj - dyi)
                    by[mj] += weight * (dyi - dyj)
                elif mi >= 0:
                    diag[mi] += weight
                    bx[mi] += weight * (x0[cj] + dxj - dxi)
                    by[mi] += weight * (y0[cj] + dyj - dyi)
                elif mj >= 0:
                    diag[mj] += weight
                    bx[mj] += weight * (x0[ci] + dxi - dxj)
                    by[mj] += weight * (y0[ci] + dyi - dyj)

    all_rows = np.concatenate(
        [np.arange(m, dtype=np.int32), np.asarray(rows, dtype=np.int32)]
    )
    all_cols = np.concatenate(
        [np.arange(m, dtype=np.int32), np.asarray(cols, dtype=np.int32)]
    )
    all_vals = np.concatenate([diag, np.asarray(vals, dtype=np.float64)])
    mat = sparse.csc_matrix((all_vals, (all_rows, all_cols)), shape=(m, m))

    lu = spla.splu(mat)
    xm = lu.solve(bx)
    ym = lu.solve(by)

    out_x = x0.copy()
    out_y = y0.copy()
    out_x[mov_ids] = xm
    out_y[mov_ids] = ym
    return out_x, out_y


def run_quadratic_placement(board: Board) -> dict[str, Any]:
    """Run sparse clique quadratic solve followed by C++ legalisation."""
    t0 = time.perf_counter()
    qx, qy = solve_quadratic_unlegalised(board)
    pre_hpwl = compute_hpwl(board, qx, qy)
    lx, ly, ok = legalise_cpp(board, qx, qy)
    elapsed = time.perf_counter() - t0
    post_hpwl = compute_hpwl(board, lx, ly)
    return {
        "x": lx,
        "y": ly,
        "pre_x": qx,
        "pre_y": qy,
        "legal_ok": ok,
        "pre_hpwl": pre_hpwl,
        "hpwl": post_hpwl,
        "elapsed_sec": elapsed,
    }


def run_random_placement(board: Board, seed: int) -> dict[str, Any]:
    """Sample uniform random movable positions inside margins and legalise in C++."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    w, h, fixed, x0, y0 = board.component_arrays()
    rx = x0.copy()
    ry = y0.copy()
    mov = ~fixed
    if np.any(mov):
        xmin = board.edge_margin + 0.5 * w[mov]
        xmax = board.width - board.edge_margin - 0.5 * w[mov]
        ymin = board.edge_margin + 0.5 * h[mov]
        ymax = board.height - board.edge_margin - 0.5 * h[mov]
        rx[mov] = rng.uniform(xmin, np.maximum(xmin, xmax))
        ry[mov] = rng.uniform(ymin, np.maximum(ymin, ymax))
    pre_hpwl = compute_hpwl(board, rx, ry)
    lx, ly, ok = legalise_cpp(board, rx, ry)
    elapsed = time.perf_counter() - t0
    post_hpwl = compute_hpwl(board, lx, ly)
    return {
        "x": lx,
        "y": ly,
        "legal_ok": ok,
        "pre_hpwl": pre_hpwl,
        "hpwl": post_hpwl,
        "elapsed_sec": elapsed,
    }
