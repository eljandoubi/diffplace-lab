"""Pure Python reference legaliser using a spatial grid hash and spiral search."""

from __future__ import annotations

import math

import numpy as np

from diffplace.board import Board, fixed_geometry_reason

_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.25, 0.25),
    (0.75, 0.75),
    (0.75, 0.25),
    (0.25, 0.75),
    (0.18, 0.50),
    (0.82, 0.50),
    (0.50, 0.18),
    (0.50, 0.82),
    (0.0, 0.0),
    (1.0, 1.0),
    (1.0, 0.0),
    (0.0, 1.0),
)


def _legalise_single_pass(
    board: Board, tx: np.ndarray, ty: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Run one largest-first spiral-search legalisation pass."""
    n = len(board.components)
    out_x = np.zeros(n, dtype=np.float64)
    out_y = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out_x, out_y, True

    w, h, fixed, x0, y0 = board.component_arrays()
    clearance = float(board.clearance)
    margin = float(board.edge_margin)
    bw = float(board.width)
    bh = float(board.height)
    eps = 1e-6

    ko_list = [(k.x, k.y, k.width, k.height) for k in board.keepouts]

    cell = max(2.0, 0.05 * min(bw, bh))
    nx = max(1, int(math.ceil(bw / cell)))
    ny = max(1, int(math.ceil(bh / cell)))
    buckets: list[list[int]] = [[] for _ in range(nx * ny)]

    def _cell_bounds(
        cx: float, cy: float, wi: float, hi: float
    ) -> tuple[int, int, int, int]:
        hx = 0.5 * wi + 0.5 * clearance + eps
        hy = 0.5 * hi + 0.5 * clearance + eps
        gx0 = max(0, min(nx - 1, int(math.floor((cx - hx) / cell))))
        gx1 = max(0, min(nx - 1, int(math.floor((cx + hx) / cell))))
        gy0 = max(0, min(ny - 1, int(math.floor((cy - hy) / cell))))
        gy1 = max(0, min(ny - 1, int(math.floor((cy + hy) / cell))))
        return gx0, gx1, gy0, gy1

    def _insert(cid: int, cx: float, cy: float) -> None:
        gx0, gx1, gy0, gy1 = _cell_bounds(cx, cy, float(w[cid]), float(h[cid]))
        for gy in range(gy0, gy1 + 1):
            row_off = gy * nx
            for gx in range(gx0, gx1 + 1):
                buckets[row_off + gx].append(cid)

    def _feasible(cid: int, cx: float, cy: float) -> bool:
        wi = float(w[cid])
        hi = float(h[cid])
        if cx < margin + 0.5 * wi - 1e-12 or cx > bw - margin - 0.5 * wi + 1e-12:
            return False
        if cy < margin + 0.5 * hi - 1e-12 or cy > bh - margin - 0.5 * hi + 1e-12:
            return False
        for kx, ky, kw, kh in ko_list:
            if (
                abs(cx - kx) < 0.5 * (wi + kw) + eps
                and abs(cy - ky) < 0.5 * (hi + kh) + eps
            ):
                return False
        gx0, gx1, gy0, gy1 = _cell_bounds(cx, cy, wi, hi)
        for gy in range(gy0, gy1 + 1):
            row_off = gy * nx
            for gx in range(gx0, gx1 + 1):
                for j in buckets[row_off + gx]:
                    if (
                        abs(cx - out_x[j]) < 0.5 * (wi + w[j]) + clearance + eps
                        and abs(cy - out_y[j]) < 0.5 * (hi + h[j]) + clearance + eps
                    ):
                        return False
        return True

    # Register fixed components at their exact coordinates first.
    for i in range(n):
        if fixed[i]:
            out_x[i] = x0[i]
            out_y[i] = y0[i]
            _insert(i, float(x0[i]), float(y0[i]))

    movable = [i for i in range(n) if not fixed[i]]
    movable.sort(key=lambda idx: (-float(w[idx] * h[idx]), idx))

    step = max(0.25, min(1.0, 0.012 * min(bw, bh)))
    all_ok = True

    for i in movable:
        wi = float(w[i])
        hi = float(h[i])
        xmin = margin + 0.5 * wi
        xmax = bw - margin - 0.5 * wi
        ymin = margin + 0.5 * hi
        ymax = bh - margin - 0.5 * hi
        t_xi = float(tx[i])
        t_yi = float(ty[i])
        cx0 = min(max(t_xi, xmin), xmax)
        cy0 = min(max(t_yi, ymin), ymax)

        if _feasible(i, cx0, cy0):
            out_x[i] = cx0
            out_y[i] = cy0
            _insert(i, cx0, cy0)
            continue

        max_span = max(cx0 - xmin, xmax - cx0, cy0 - ymin, ymax - cy0)
        max_r = int(math.ceil(max_span / step)) + 1
        stop_r = max_r
        best_d2 = float("inf")
        best_cx = cx0
        best_cy = cy0
        found = False

        for r in range(1, max_r + 1):
            if r > stop_r:
                break
            ring_pts: list[tuple[int, int]] = []
            for dx in range(-r, r + 1):
                ring_pts.append((dx, -r))
            for dx in range(-r, r + 1):
                ring_pts.append((dx, r))
            for dy in range(-r + 1, r):
                ring_pts.append((-r, dy))
                ring_pts.append((r, dy))

            for dx, dy in ring_pts:
                raw_x = cx0 + dx * step
                raw_y = cy0 + dy * step
                if raw_x < xmin - step or raw_x > xmax + step:
                    continue
                if raw_y < ymin - step or raw_y > ymax + step:
                    continue
                cx = min(max(raw_x, xmin), xmax)
                cy = min(max(raw_y, ymin), ymax)
                d2 = (cx - t_xi) * (cx - t_xi) + (cy - t_yi) * (cy - t_yi)
                if d2 >= best_d2 - 1e-12:
                    continue
                if _feasible(i, cx, cy):
                    best_d2 = d2
                    best_cx = cx
                    best_cy = cy
                    found = True
                    bound_r = int(math.ceil(math.sqrt(best_d2) / step))
                    if bound_r < stop_r:
                        stop_r = bound_r

        if not found:
            fine_step = 0.2
            xs = np.arange(xmin, xmax + 0.5 * fine_step, fine_step)
            ys = np.arange(ymin, ymax + 0.5 * fine_step, fine_step)
            for raw_y in ys:
                cy = min(max(float(raw_y), ymin), ymax)
                for raw_x in xs:
                    cx = min(max(float(raw_x), xmin), xmax)
                    d2 = (cx - t_xi) * (cx - t_xi) + (cy - t_yi) * (cy - t_yi)
                    if d2 < best_d2 - 1e-12 and _feasible(i, cx, cy):
                        best_d2 = d2
                        best_cx = cx
                        best_cy = cy
                        found = True

        if not found:
            all_ok = False
        out_x[i] = best_cx
        out_y[i] = best_cy
        _insert(i, best_cx, best_cy)

    return out_x, out_y, all_ok


def legalise_python_detailed(
    board: Board, x_in: np.ndarray, y_in: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """Legalise a board and return a reason code on failure."""
    n = len(board.components)
    tx = np.asarray(x_in)
    ty = np.asarray(y_in)
    if tx.ndim != 1 or ty.ndim != 1 or len(tx) != n or len(ty) != n:
        raise ValueError("x_in and y_in must be one-dimensional component arrays.")
    if not np.issubdtype(tx.dtype, np.number) or not np.issubdtype(ty.dtype, np.number):
        raise ValueError("x_in and y_in must contain numeric values.")
    if np.iscomplexobj(tx) or np.iscomplexobj(ty):
        raise ValueError("x_in and y_in must contain real values.")
    tx = np.asarray(tx, dtype=np.float64)
    ty = np.asarray(ty, dtype=np.float64)
    if not np.all(np.isfinite(tx)) or not np.all(np.isfinite(ty)):
        raise ValueError("x_in and y_in must contain only finite values.")

    reason = fixed_geometry_reason(board)
    if reason is not None:
        empty_x = np.zeros(n, dtype=np.float64)
        empty_y = np.zeros(n, dtype=np.float64)
        return empty_x, empty_y, False, reason

    out_x, out_y, ok = _legalise_single_pass(board, tx, ty)
    if ok:
        return out_x, out_y, True, "ok"

    w, h, fixed, _, _ = board.component_arrays()
    margin = float(board.edge_margin)
    bw = float(board.width)
    bh = float(board.height)
    ordered = sorted(
        [i for i in range(len(board.components)) if not fixed[i]],
        key=lambda idx: (-w[idx] * h[idx], idx),
    )
    if not ordered:
        return out_x, out_y, False, "placement_failed"

    for attempt in range(16):
        alt_x = tx.copy()
        alt_y = ty.copy()
        k_top = min(len(ordered), 2 + (attempt // 2))
        for k in range(k_top):
            cid = ordered[k]
            ux, uy = _ANCHORS[(attempt + k) % len(_ANCHORS)]
            xmin = margin + 0.5 * float(w[cid])
            xmax = max(xmin, bw - margin - 0.5 * float(w[cid]))
            ymin = margin + 0.5 * float(h[cid])
            ymax = max(ymin, bh - margin - 0.5 * float(h[cid]))
            alt_x[cid] = xmin + ux * (xmax - xmin)
            alt_y[cid] = ymin + uy * (ymax - ymin)
        cand_x, cand_y, cand_ok = _legalise_single_pass(board, alt_x, alt_y)
        if cand_ok:
            return cand_x, cand_y, True, "ok"

    return out_x, out_y, False, "placement_failed"


def legalise_python(
    board: Board, x_in: np.ndarray, y_in: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Place components largest-first with quadrant fallback on tight boards."""
    out_x, out_y, ok, _ = legalise_python_detailed(board, x_in, y_in)
    return out_x, out_y, ok
