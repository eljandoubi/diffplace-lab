"""Board data structures, JSON serialisation, wirelength, and legality checks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Component:
    """Single rectangular board component with fixed pin offsets."""

    comp_id: int
    kind: str
    width: float
    height: float
    pins: list[tuple[float, float]]
    fixed: bool = False
    x: float = 0.0
    y: float = 0.0


@dataclass
class KeepOut:
    """Rectangular keep-out zone specified by centre and size in mm."""

    x: float
    y: float
    width: float
    height: float


@dataclass
class DecouplingRule:
    """Maximum centre-to-pin distance rule between a capacitor and an IC pin."""

    cap_id: int
    ic_id: int
    ic_pin: int
    d_max: float = 3.0


@dataclass
class PackedNets:
    """CSR arrays for active nets used by vectorised evaluators and C++ solvers."""

    num_nets: int
    net_offsets: np.ndarray
    pin_comp: np.ndarray
    pin_dx: np.ndarray
    pin_dy: np.ndarray
    pin_net: np.ndarray


@dataclass
class Board:
    """Circuit board placement instance with components, nets, and constraints."""

    width: float
    height: float
    components: list[Component]
    nets: list[list[tuple[int, int]]]
    keepouts: list[KeepOut] = field(default_factory=list)
    decoupling: list[DecouplingRule] = field(default_factory=list)
    clearance: float = 0.2
    edge_margin: float = 0.5
    max_net_degree: int = 50
    meta: dict[str, Any] = field(default_factory=dict)
    _packed: PackedNets | None = field(default=None, init=False, repr=False)

    def packed_nets(self) -> PackedNets:
        """Return cached CSR arrays for nets with degree in [2, max_net_degree]."""
        if self._packed is not None:
            return self._packed
        offsets = [0]
        p_comp: list[int] = []
        p_dx: list[float] = []
        p_dy: list[float] = []
        p_net: list[int] = []
        net_idx = 0
        for net in self.nets:
            if 2 <= len(net) <= self.max_net_degree:
                for comp_id, pin_idx in net:
                    dx, dy = self.components[comp_id].pins[pin_idx]
                    p_comp.append(comp_id)
                    p_dx.append(dx)
                    p_dy.append(dy)
                    p_net.append(net_idx)
                offsets.append(len(p_comp))
                net_idx += 1
        self._packed = PackedNets(
            num_nets=net_idx,
            net_offsets=np.asarray(offsets, dtype=np.int32),
            pin_comp=np.asarray(p_comp, dtype=np.int32),
            pin_dx=np.asarray(p_dx, dtype=np.float64),
            pin_dy=np.asarray(p_dy, dtype=np.float64),
            pin_net=np.asarray(p_net, dtype=np.int32),
        )
        return self._packed

    def component_arrays(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (w, h, fixed_mask, x0, y0) NumPy arrays across all components."""
        w = np.array([c.width for c in self.components], dtype=np.float64)
        h = np.array([c.height for c in self.components], dtype=np.float64)
        fixed = np.array([c.fixed for c in self.components], dtype=bool)
        x0 = np.array([c.x for c in self.components], dtype=np.float64)
        y0 = np.array([c.y for c in self.components], dtype=np.float64)
        return w, h, fixed, x0, y0


def fixed_geometry_reason(board: Board) -> str | None:
    """Return a reason code when fixed components violate hard geometry."""
    w, h, fixed, x0, y0 = board.component_arrays()
    fixed_ids = np.flatnonzero(fixed).tolist()
    margin = float(board.edge_margin)
    eps = 1e-6

    for cid in fixed_ids:
        if not np.isfinite(x0[cid]) or not np.isfinite(y0[cid]):
            return "fixed_nonfinite"
        if (
            x0[cid] < margin + 0.5 * w[cid] - 1e-12
            or x0[cid] > board.width - margin - 0.5 * w[cid] + 1e-12
            or y0[cid] < margin + 0.5 * h[cid] - 1e-12
            or y0[cid] > board.height - margin - 0.5 * h[cid] + 1e-12
        ):
            return "fixed_outside_board"
        for keepout in board.keepouts:
            if (
                abs(x0[cid] - keepout.x) < 0.5 * (w[cid] + keepout.width) + eps
                and abs(y0[cid] - keepout.y) < 0.5 * (h[cid] + keepout.height) + eps
            ):
                return "fixed_keepout_overlap"

    for offset, first in enumerate(fixed_ids):
        for second in fixed_ids[offset + 1 :]:
            if (
                abs(x0[first] - x0[second])
                < 0.5 * (w[first] + w[second]) + board.clearance + eps
                and abs(y0[first] - y0[second])
                < 0.5 * (h[first] + h[second]) + board.clearance + eps
            ):
                return "fixed_overlap"
    return None


def compute_hpwl(board: Board, x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact half-perimeter wirelength over active nets (degree <= 50)."""
    packed = board.packed_nets()
    if packed.num_nets == 0:
        return 0.0
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    px = xv[packed.pin_comp] + packed.pin_dx
    py = yv[packed.pin_comp] + packed.pin_dy
    starts = packed.net_offsets[:-1]
    dx = np.maximum.reduceat(px, starts) - np.minimum.reduceat(px, starts)
    dy = np.maximum.reduceat(py, starts) - np.minimum.reduceat(py, starts)
    return float(np.sum(dx + dy))


def pairwise_overlap_area_np(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    h: np.ndarray,
    clearance: float = 0.0,
    chunk_size: int = 1024,
) -> float:
    """Compute exact sum of pairwise rectangle intersection areas with clearance."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    wv = np.asarray(w, dtype=np.float64) + clearance
    hv = np.asarray(h, dtype=np.float64) + clearance
    n = len(xv)
    total = 0.0
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        xi = xv[i0:i1, None]
        yi = yv[i0:i1, None]
        wi = wv[i0:i1, None]
        hi = hv[i0:i1, None]
        ox = np.minimum(xi + 0.5 * wi, xv[None, :] + 0.5 * wv[None, :]) - np.maximum(
            xi - 0.5 * wi, xv[None, :] - 0.5 * wv[None, :]
        )
        oy = np.minimum(yi + 0.5 * hi, yv[None, :] + 0.5 * hv[None, :]) - np.maximum(
            yi - 0.5 * hi, yv[None, :] - 0.5 * hv[None, :]
        )
        area = np.maximum(0.0, ox) * np.maximum(0.0, oy)
        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(n)[None, :]
        total += float(np.sum(np.where(rows < cols, area, 0.0)))
    return total


def decoupling_distances(
    board: Board, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return Euclidean distances and d_max thresholds for all decoupling pairs."""
    if not board.decoupling:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    caps = np.array([r.cap_id for r in board.decoupling], dtype=np.int32)
    ics = np.array([r.ic_id for r in board.decoupling], dtype=np.int32)
    pin_dx = np.array(
        [board.components[r.ic_id].pins[r.ic_pin][0] for r in board.decoupling],
        dtype=np.float64,
    )
    pin_dy = np.array(
        [board.components[r.ic_id].pins[r.ic_pin][1] for r in board.decoupling],
        dtype=np.float64,
    )
    d_max = np.array([r.d_max for r in board.decoupling], dtype=np.float64)
    dist = np.hypot(xv[caps] - (xv[ics] + pin_dx), yv[caps] - (yv[ics] + pin_dy))
    return dist, d_max


def check_legality(
    board: Board, x: np.ndarray, y: np.ndarray, tol: float = 1e-7
) -> dict[str, Any]:
    """Evaluate all placement hard constraints and decoupling soft-rule violations."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    w, h, fixed, x0, y0 = board.component_arrays()

    if np.any(fixed):
        fixed_moved = float(
            np.max(np.hypot(xv[fixed] - x0[fixed], yv[fixed] - y0[fixed]))
        )
    else:
        fixed_moved = 0.0

    xmin = board.edge_margin + 0.5 * w
    xmax = board.width - board.edge_margin - 0.5 * w
    ymin = board.edge_margin + 0.5 * h
    ymax = board.height - board.edge_margin - 0.5 * h
    bx = np.maximum(0.0, np.maximum(xmin - xv, xv - xmax))
    by = np.maximum(0.0, np.maximum(ymin - yv, yv - ymax))
    boundary_violation = float(np.max(np.maximum(bx, by))) if len(xv) else 0.0

    keepout_area = 0.0
    if board.keepouts and len(xv):
        kx = np.array([k.x for k in board.keepouts], dtype=np.float64)[None, :]
        ky = np.array([k.y for k in board.keepouts], dtype=np.float64)[None, :]
        kw = np.array([k.width for k in board.keepouts], dtype=np.float64)[None, :]
        kh = np.array([k.height for k in board.keepouts], dtype=np.float64)[None, :]
        ox = np.minimum(xv[:, None] + 0.5 * w[:, None], kx + 0.5 * kw) - np.maximum(
            xv[:, None] - 0.5 * w[:, None], kx - 0.5 * kw
        )
        oy = np.minimum(yv[:, None] + 0.5 * h[:, None], ky + 0.5 * kh) - np.maximum(
            yv[:, None] - 0.5 * h[:, None], ky - 0.5 * kh
        )
        keepout_area = float(np.sum(np.maximum(0.0, ox) * np.maximum(0.0, oy)))

    comp_overlap = pairwise_overlap_area_np(xv, yv, w, h, clearance=board.clearance)
    total_comp_area = float(np.sum(w * h)) if len(w) else 1.0

    dist, d_max = decoupling_distances(board, xv, yv)
    if len(dist):
        excess = np.maximum(0.0, dist - d_max)
        dec_violations = int(np.sum(dist > d_max + tol))
        dec_mean_excess = float(np.mean(excess))
        dec_max_excess = float(np.max(excess))
    else:
        dec_violations = 0
        dec_mean_excess = 0.0
        dec_max_excess = 0.0

    geometrically_legal = (
        fixed_moved <= tol
        and boundary_violation <= tol
        and keepout_area <= tol
        and comp_overlap <= tol
    )
    return {
        "geometrically_legal": bool(geometrically_legal),
        "fixed_moved": fixed_moved,
        "boundary_violation": boundary_violation,
        "keepout_overlap_area": keepout_area,
        "component_overlap_area": comp_overlap,
        "overlap_ratio": comp_overlap / max(total_comp_area, 1e-12),
        "decoupling_violations": dec_violations,
        "decoupling_total": len(board.decoupling),
        "decoupling_mean_excess": dec_mean_excess,
        "decoupling_max_excess": dec_max_excess,
    }


def board_to_dict(board: Board) -> dict[str, Any]:
    """Serialise a Board instance into a JSON-compatible dictionary."""
    return {
        "width": board.width,
        "height": board.height,
        "clearance": board.clearance,
        "edge_margin": board.edge_margin,
        "max_net_degree": board.max_net_degree,
        "meta": dict(board.meta),
        "components": [
            {
                "comp_id": c.comp_id,
                "kind": c.kind,
                "width": c.width,
                "height": c.height,
                "pins": [[dx, dy] for dx, dy in c.pins],
                "fixed": c.fixed,
                "x": c.x,
                "y": c.y,
            }
            for c in board.components
        ],
        "nets": [[[cid, pid] for cid, pid in net] for net in board.nets],
        "keepouts": [
            {"x": k.x, "y": k.y, "width": k.width, "height": k.height}
            for k in board.keepouts
        ],
        "decoupling": [
            {
                "cap_id": r.cap_id,
                "ic_id": r.ic_id,
                "ic_pin": r.ic_pin,
                "d_max": r.d_max,
            }
            for r in board.decoupling
        ],
    }


def board_from_dict(data: dict[str, Any]) -> Board:
    """Reconstruct a Board instance from its dictionary representation."""
    components = [
        Component(
            comp_id=int(c["comp_id"]),
            kind=str(c["kind"]),
            width=float(c["width"]),
            height=float(c["height"]),
            pins=[(float(p[0]), float(p[1])) for p in c["pins"]],
            fixed=bool(c["fixed"]),
            x=float(c["x"]),
            y=float(c["y"]),
        )
        for c in data["components"]
    ]
    nets = [[(int(p[0]), int(p[1])) for p in net] for net in data["nets"]]
    keepouts = [
        KeepOut(
            x=float(k["x"]),
            y=float(k["y"]),
            width=float(k["width"]),
            height=float(k["height"]),
        )
        for k in data.get("keepouts", [])
    ]
    decoupling = [
        DecouplingRule(
            cap_id=int(r["cap_id"]),
            ic_id=int(r["ic_id"]),
            ic_pin=int(r["ic_pin"]),
            d_max=float(r["d_max"]),
        )
        for r in data.get("decoupling", [])
    ]
    return Board(
        width=float(data["width"]),
        height=float(data["height"]),
        components=components,
        nets=nets,
        keepouts=keepouts,
        decoupling=decoupling,
        clearance=float(data.get("clearance", 0.2)),
        edge_margin=float(data.get("edge_margin", 0.5)),
        max_net_degree=int(data.get("max_net_degree", 50)),
        meta=dict(data.get("meta", {})),
    )


def save_board(board: Board, path: str | Path) -> None:
    """Write a Board instance to a UTF-8 JSON file."""
    Path(path).write_text(json.dumps(board_to_dict(board), indent=2) + "\n")


def load_board(path: str | Path) -> Board:
    """Read a Board instance from a UTF-8 JSON file."""
    return board_from_dict(json.loads(Path(path).read_text()))
