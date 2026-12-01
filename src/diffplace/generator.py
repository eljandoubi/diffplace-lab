"""Synthetic circuit board generator and degree-preserving netlist shuffler."""

from __future__ import annotations

import copy
import math

import numpy as np

from diffplace.board import Board, Component, DecouplingRule, KeepOut


def _perimeter_pins(
    w: float, h: float, count_per_side: int
) -> list[tuple[float, float]]:
    """Build evenly spaced pins inset slightly inside all four package edges."""
    pins: list[tuple[float, float]] = []
    inset = min(0.25, 0.1 * min(w, h))
    xs = np.linspace(-0.5 * w + 2 * inset, 0.5 * w - 2 * inset, count_per_side)
    ys = np.linspace(-0.5 * h + 2 * inset, 0.5 * h - 2 * inset, count_per_side)
    for x in xs:
        pins.append((float(x), float(-0.5 * h + inset)))
    for y in ys:
        pins.append((float(0.5 * w - inset), float(y)))
    for x in xs[::-1]:
        pins.append((float(x), float(0.5 * h - inset)))
    for y in ys[::-1]:
        pins.append((float(-0.5 * w + inset), float(y)))
    return pins


def _dual_row_pins(w: float, h: float, total_pins: int) -> list[tuple[float, float]]:
    """Build dual in-line pins along top and bottom edges of a package."""
    half = total_pins // 2
    inset_y = min(0.25, 0.15 * h)
    inset_x = min(0.4, 0.15 * w)
    xs = np.linspace(-0.5 * w + inset_x, 0.5 * w - inset_x, half)
    pins = [(float(x), float(-0.5 * h + inset_y)) for x in xs]
    pins.extend((float(x), float(0.5 * h - inset_y)) for x in xs[::-1])
    return pins


def _bga_pins(
    w: float, h: float, grid_n: int, extra_outer: int = 0
) -> list[tuple[float, float]]:
    """Build BGA grid pins with outer-ring pins within 0.8 mm of package edges."""
    inset = 0.75
    xs = np.linspace(-0.5 * w + inset, 0.5 * w - inset, grid_n)
    ys = np.linspace(-0.5 * h + inset, 0.5 * h - inset, grid_n)
    # Put outer ring first so pin indices 0..ring-1 are perimeter power/signal pins.
    outer: list[tuple[float, float]] = []
    inner: list[tuple[float, float]] = []
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            if ix in (0, grid_n - 1) or iy in (0, grid_n - 1):
                outer.append((float(x), float(y)))
            else:
                inner.append((float(x), float(y)))
    if extra_outer > 0:
        # Subdivide top/bottom outer edges while staying <= 40 total pins.
        mid_xs = np.linspace(-0.4 * w, 0.4 * w, extra_outer // 2)
        for x in mid_xs:
            outer.append((float(x), float(-0.5 * h + inset)))
            outer.append((float(x), float(0.5 * h - inset)))
    return (outer + inner)[:40]


def _footprint_catalog(
    small_board: bool = False,
) -> dict[str, tuple[float, float, list[tuple[float, float]]]]:
    """Return footprint dictionary mapping package name to (width, height, pins)."""
    cat: dict[str, tuple[float, float, list[tuple[float, float]]]] = {
        "cap_0402": (1.0, 0.5, [(-0.35, 0.0), (0.35, 0.0)]),
        "cap_0603": (1.6, 0.8, [(-0.55, 0.0), (0.55, 0.0)]),
        "res_0805": (2.0, 1.25, [(-0.70, 0.0), (0.70, 0.0)]),
        "sot23_6": (2.9, 2.8, _dual_row_pins(2.9, 2.8, 6)),
        "soic_8": (5.0, 4.0, _dual_row_pins(5.0, 4.0, 8)),
        "soic_16": (8.5, 4.0, _dual_row_pins(8.5, 4.0, 16)),
        "qfp_32": (7.0, 7.0, _perimeter_pins(7.0, 7.0, 8)),
        "qfp_40": (9.5, 9.5, _perimeter_pins(9.5, 9.5, 10)),
        "bga_36": (11.0, 11.0, _bga_pins(11.0, 11.0, 6, extra_outer=0)),
        "bga_40": (13.0, 13.0, _bga_pins(13.0, 13.0, 6, extra_outer=4)),
        "conn_h": (5.0, 2.0, _dual_row_pins(5.0, 2.0, 8))
        if small_board
        else (7.5, 2.4, _dual_row_pins(7.5, 2.4, 12)),
        "conn_v": (2.0, 5.0, _dual_row_pins(2.0, 5.0, 8))
        if small_board
        else (2.4, 7.5, _dual_row_pins(2.4, 7.5, 12)),
        "hole": (2.2, 2.2, [(-0.6, 0.0), (0.6, 0.0)])
        if small_board
        else (3.0, 3.0, [(-0.8, 0.0), (0.8, 0.0)]),
    }
    return cat


def _rects_overlap(
    x1: float,
    y1: float,
    w1: float,
    h1: float,
    x2: float,
    y2: float,
    w2: float,
    h2: float,
    pad: float,
) -> bool:
    """Return True if two axis-aligned rectangles overlap within padding pad."""
    return abs(x1 - x2) < 0.5 * (w1 + w2) + pad and abs(y1 - y2) < 0.5 * (h1 + h2) + pad


def make_board(
    seed: int,
    n: int,
    utilisation: float = 0.35,
    clearance: float = 0.2,
    edge_margin: float = 0.5,
    d_max: float = 3.0,
    keepout_frac: float = 0.035,
    aspect: float = 1.0,
) -> Board:
    """Generate a deterministic synthetic circuit board instance with n components."""
    if n < 8:
        raise ValueError("Board generator requires at least 8 components.")
    if not (0.05 <= utilisation <= 0.85):
        raise ValueError("Utilisation must lie in [0.05, 0.85].")

    rng = np.random.default_rng(seed)
    small_board = n < 35
    cat = _footprint_catalog(small_board=small_board)

    n_holes = 2 if n < 30 else 4
    n_conns = max(2, min(12, int(round(0.03 * n))))
    n_fixed = min(n // 3, n_holes + n_conns)
    n_holes = min(n_holes, n_fixed // 2)
    n_conns = n_fixed - n_holes
    n_mov = n - n_fixed

    n_blocks = max(2, min(n_mov // 5, int(round(n_mov / 16.0))))
    large_choices = (
        ["soic_16", "qfp_32"]
        if small_board
        else ["qfp_32", "qfp_40", "bga_36", "bga_40"]
    )
    large_probs = [0.5, 0.5] if small_board else [0.35, 0.30, 0.20, 0.15]

    specs: list[tuple[str, bool, int]] = []
    for _ in range(n_holes):
        specs.append(("hole", True, -1))
    for i in range(n_conns):
        kind = "conn_h" if i % 2 == 0 else "conn_v"
        specs.append((kind, True, -1))

    block_anchors: list[int] = []
    block_caps: list[list[int]] = [[] for _ in range(n_blocks)]
    block_members: list[list[int]] = [[] for _ in range(n_blocks)]

    # Create one anchor IC and 1 or 2 decoupling caps per functional block.
    for b in range(n_blocks):
        ic_kind = str(rng.choice(large_choices, p=large_probs))
        ic_idx = len(specs)
        specs.append((ic_kind, False, b))
        block_anchors.append(ic_idx)
        block_members[b].append(ic_idx)
        n_dec = (
            1
            if (len(specs) + (n_blocks - 1 - b) * 2 >= n)
            else int(rng.choice([1, 2], p=[0.4, 0.6]))
        )
        for _ in range(n_dec):
            if len(specs) < n:
                cap_kind = str(rng.choice(["cap_0402", "cap_0603"], p=[0.6, 0.4]))
                cap_idx = len(specs)
                specs.append((cap_kind, False, b))
                block_caps[b].append(cap_idx)
                block_members[b].append(cap_idx)

    filler_kinds = ["cap_0402", "cap_0603", "res_0805", "sot23_6", "soic_8", "soic_16"]
    filler_probs = [0.28, 0.24, 0.20, 0.12, 0.11, 0.05]
    while len(specs) < n:
        b = int(rng.integers(0, n_blocks))
        f_kind = str(rng.choice(filler_kinds, p=filler_probs))
        idx = len(specs)
        specs.append((f_kind, False, b))
        block_members[b].append(idx)

    total_area = sum(cat[k][0] * cat[k][1] for k, _, _ in specs)
    board_area = total_area / utilisation
    board_w = math.sqrt(board_area * aspect)
    board_h = board_area / board_w

    components: list[Component] = []
    for cid, (kind, fixed, _) in enumerate(specs):
        w, h, pins = cat[kind]
        components.append(
            Component(
                comp_id=cid,
                kind=kind,
                width=w,
                height=h,
                pins=list(pins),
                fixed=fixed,
                x=0.5 * board_w,
                y=0.5 * board_h,
            )
        )

    # Place mounting holes near corners and connectors along perimeter without overlap.
    placed_fixed: list[Component] = []
    corners = [
        (edge_margin, edge_margin),
        (board_w - edge_margin, edge_margin),
        (edge_margin, board_h - edge_margin),
        (board_w - edge_margin, board_h - edge_margin),
    ]
    hole_idx = 0
    conn_idx = 0
    for c in components:
        if not c.fixed:
            continue
        if c.kind == "hole":
            cx_ref, cy_ref = corners[hole_idx % 4]
            tx = cx_ref + (
                0.5 * c.width + 0.2 if cx_ref < 0.5 * board_w else -0.5 * c.width - 0.2
            )
            ty = cy_ref + (
                0.5 * c.height + 0.2
                if cy_ref < 0.5 * board_h
                else -0.5 * c.height - 0.2
            )
            c.x = float(
                np.clip(
                    tx,
                    edge_margin + 0.5 * c.width,
                    board_w - edge_margin - 0.5 * c.width,
                )
            )
            c.y = float(
                np.clip(
                    ty,
                    edge_margin + 0.5 * c.height,
                    board_h - edge_margin - 0.5 * c.height,
                )
            )
            placed_fixed.append(c)
            hole_idx += 1
        else:
            side = conn_idx % 4
            conn_idx += 1
            placed = False
            for t in np.linspace(0.22, 0.78, 19):
                u = float(rng.uniform(0.18, 0.82)) if t == 0.22 else float(t)
                if side == 0:
                    tx = u * board_w
                    ty = edge_margin + 0.5 * c.height + 0.1
                elif side == 2:
                    tx = u * board_w
                    ty = board_h - edge_margin - 0.5 * c.height - 0.1
                elif side == 1:
                    tx = board_w - edge_margin - 0.5 * c.width - 0.1
                    ty = u * board_h
                else:
                    tx = edge_margin + 0.5 * c.width + 0.1
                    ty = u * board_h
                tx = float(
                    np.clip(
                        tx,
                        edge_margin + 0.5 * c.width,
                        board_w - edge_margin - 0.5 * c.width,
                    )
                )
                ty = float(
                    np.clip(
                        ty,
                        edge_margin + 0.5 * c.height,
                        board_h - edge_margin - 0.5 * c.height,
                    )
                )
                if not any(
                    _rects_overlap(
                        tx,
                        ty,
                        c.width,
                        c.height,
                        pf.x,
                        pf.y,
                        pf.width,
                        pf.height,
                        clearance + 0.2,
                    )
                    for pf in placed_fixed
                ):
                    c.x, c.y = tx, ty
                    placed_fixed.append(c)
                    placed = True
                    break
            if not placed:
                # Fallback scan across inner perimeter.
                for tx in np.linspace(
                    edge_margin + 0.5 * c.width,
                    board_w - edge_margin - 0.5 * c.width,
                    25,
                ):
                    for ty in (
                        edge_margin + 0.5 * c.height + 0.1,
                        board_h - edge_margin - 0.5 * c.height - 0.1,
                    ):
                        if not any(
                            _rects_overlap(
                                float(tx),
                                float(ty),
                                c.width,
                                c.height,
                                pf.x,
                                pf.y,
                                pf.width,
                                pf.height,
                                clearance + 0.2,
                            )
                            for pf in placed_fixed
                        ):
                            c.x, c.y = float(tx), float(ty)
                            placed_fixed.append(c)
                            placed = True
                            break
                    if placed:
                        break

    # On small boards (n<=65), keep slots clear for large packages before keep-outs.
    macro_slots: list[tuple[float, float, float, float]] = []
    if n <= 65:
        big_mov = sorted(
            [c for c in components if not c.fixed and c.width >= 9.0],
            key=lambda c: (-c.width * c.height, c.comp_id),
        )
        for bm in big_mov:
            placed_slot = False
            for uy in np.linspace(0.0, 1.0, 11):
                for ux in np.linspace(0.0, 1.0, 11):
                    sx = (edge_margin + 0.5 * bm.width) + float(ux) * max(
                        0.0, board_w - 2.0 * edge_margin - bm.width
                    )
                    sy = (edge_margin + 0.5 * bm.height) + float(uy) * max(
                        0.0, board_h - 2.0 * edge_margin - bm.height
                    )
                    bad_fix = any(
                        _rects_overlap(
                            sx,
                            sy,
                            bm.width,
                            bm.height,
                            pf.x,
                            pf.y,
                            pf.width,
                            pf.height,
                            clearance + 0.1,
                        )
                        for pf in placed_fixed
                    )
                    bad_prev = any(
                        _rects_overlap(
                            sx, sy, bm.width, bm.height, px, py, pw, ph, clearance + 0.1
                        )
                        for px, py, pw, ph in macro_slots
                    )
                    if not bad_fix and not bad_prev:
                        macro_slots.append((sx, sy, bm.width, bm.height))
                        placed_slot = True
                        break
                if placed_slot:
                    break

    # Place 3 interior keep-out rectangles totalling ~keepout_frac of board area.
    keepouts: list[KeepOut] = []
    if keepout_frac > 0.0:
        n_ko = 3
        each_area = (keepout_frac * board_area) / n_ko
        for _ in range(n_ko):
            ar = float(rng.uniform(0.7, 1.4))
            kw = min(0.22 * board_w, math.sqrt(each_area * ar))
            kh = min(0.22 * board_h, each_area / max(kw, 1e-6))
            for _attempt in range(80):
                kx = float(
                    rng.uniform(0.18 * board_w + 0.5 * kw, 0.82 * board_w - 0.5 * kw)
                )
                ky = float(
                    rng.uniform(0.18 * board_h + 0.5 * kh, 0.82 * board_h - 0.5 * kh)
                )
                clash_fixed = any(
                    _rects_overlap(
                        kx, ky, kw, kh, pf.x, pf.y, pf.width, pf.height, clearance + 0.5
                    )
                    for pf in placed_fixed
                )
                clash_ko = any(
                    _rects_overlap(kx, ky, kw, kh, ko.x, ko.y, ko.width, ko.height, 0.5)
                    for ko in keepouts
                )
                clash_macro = any(
                    _rects_overlap(kx, ky, kw, kh, sx, sy, sw, sh, 0.2)
                    for sx, sy, sw, sh in macro_slots
                )
                if not clash_fixed and not clash_ko and not clash_macro:
                    keepouts.append(KeepOut(x=kx, y=ky, width=kw, height=kh))
                    break

    # Assign virtual block coordinates only to build realistic spatial netlist topology.
    grid_cols = max(1, int(math.ceil(math.sqrt(n_blocks))))
    grid_rows = max(1, int(math.ceil(n_blocks / grid_cols)))
    block_xy = [
        (
            ((b % grid_cols) + 0.5) / grid_cols * board_w,
            ((b // grid_cols) + 0.5) / grid_rows * board_h,
        )
        for b in range(n_blocks)
    ]

    nets: list[list[tuple[int, int]]] = []
    decoupling: list[DecouplingRule] = []
    pin_cursor = [0] * n

    def _next_pin(cid: int) -> int:
        p = pin_cursor[cid] % len(components[cid].pins)
        pin_cursor[cid] += 1
        return p

    # 1. Decoupling rules and their 2-pin IC-to-capacitor power-rail connections.
    for b, ic_id in enumerate(block_anchors):
        ic = components[ic_id]
        # Pick perimeter pins so d_max=3.0 mm is geometrically feasible.
        perim_pins = [
            idx
            for idx, (dx, dy) in enumerate(ic.pins)
            if abs(dx) >= 0.5 * ic.width - 1.0 or abs(dy) >= 0.5 * ic.height - 1.0
        ]
        if not perim_pins:
            perim_pins = [0]
        for k_idx, cap_id in enumerate(block_caps[b]):
            ic_pin = perim_pins[
                (k_idx * max(1, len(perim_pins) // 3)) % len(perim_pins)
            ]
            decoupling.append(
                DecouplingRule(cap_id=cap_id, ic_id=ic_id, ic_pin=ic_pin, d_max=d_max)
            )
            nets.append([(cap_id, _next_pin(cap_id)), (ic_id, ic_pin)])

    # 2. Dense intra-block signal nets ensuring every block member connects locally.
    for b in range(n_blocks):
        members = block_members[b]
        ic_id = block_anchors[b]
        for cid in members:
            if cid == ic_id:
                continue
            # Connect every member at least once inside its block.
            partner = (
                ic_id
                if rng.random() < 0.65
                else int(rng.choice([m for m in members if m != cid]))
            )
            nets.append([(cid, _next_pin(cid)), (partner, _next_pin(partner))])

        extra_intra = max(2, int(round(1.4 * len(members))))
        for _ in range(extra_intra):
            deg = int(rng.choice([2, 3, 4, 5], p=[0.55, 0.25, 0.13, 0.07]))
            deg = min(deg, len(members))
            if deg < 2:
                continue
            chosen = rng.choice(members, size=deg, replace=False)
            nets.append([(int(cid), _next_pin(int(cid))) for cid in chosen])

    # 3. Connector-to-nearest-block I/O nets so blocks anchor near board ports.
    conn_ids = [c.comp_id for c in components if c.fixed and c.kind != "hole"]
    for cid in conn_ids:
        cx, cy = components[cid].x, components[cid].y
        dists = [math.hypot(cx - bx, cy - by) for bx, by in block_xy]
        near_b = int(np.argsort(dists)[0])
        n_io = min(len(components[cid].pins), max(3, len(components[cid].pins) // 2))
        for _ in range(n_io):
            target_cid = int(rng.choice(block_members[near_b]))
            nets.append([(cid, _next_pin(cid)), (target_cid, _next_pin(target_cid))])

    # 4. Sparse inter-block buses between adjacent blocks on the virtual grid.
    n_inter = max(2, int(round(0.22 * n_mov)))
    for _ in range(n_inter):
        b1 = int(rng.integers(0, n_blocks))
        # Prefer neighbouring block on virtual grid.
        dists = [
            math.hypot(block_xy[b1][0] - bx, block_xy[b1][1] - by) if b != b1 else 1e9
            for b, (bx, by) in enumerate(block_xy)
        ]
        order = np.argsort(dists)
        b2 = int(
            order[0]
            if rng.random() < 0.8
            else rng.choice(order[: max(1, len(order) // 2)])
        )
        deg = int(rng.choice([2, 3, 4], p=[0.65, 0.25, 0.10]))
        pool = list(set(block_members[b1] + block_members[b2]))
        if len(pool) >= deg:
            # Guarantee at least one pin in b1 and one in b2.
            c1 = int(rng.choice(block_members[b1]))
            c2 = int(rng.choice(block_members[b2]))
            picked = [c1, c2]
            rest = [m for m in pool if m not in picked]
            if deg > 2 and len(rest) >= deg - 2:
                picked.extend(
                    int(x) for x in rng.choice(rest, size=deg - 2, replace=False)
                )
            nets.append([(cid, _next_pin(cid)) for cid in picked])

    # 5. Global power and ground rails (~65% of components; >50 pins when n>=85).
    all_ids = [c.comp_id for c in components]
    for rail in range(2):
        rail_size = max(3, int(round((0.68 if rail == 0 else 0.58) * n)))
        rail_size = min(rail_size, n)
        chosen = rng.choice(all_ids, size=rail_size, replace=False)
        nets.append([(int(cid), _next_pin(int(cid))) for cid in chosen])

    return Board(
        width=board_w,
        height=board_h,
        components=components,
        nets=nets,
        keepouts=keepouts,
        decoupling=decoupling,
        clearance=clearance,
        edge_margin=edge_margin,
        max_net_degree=50,
        meta={
            "seed": seed,
            "n": n,
            "target_utilisation": utilisation,
            "n_fixed": n_fixed,
            "n_blocks": n_blocks,
        },
    )


def shuffle_connectivity(board: Board, seed: int) -> Board:
    """Re-wire active nets randomly while keeping net degrees and pin counts."""
    rng = np.random.default_rng(seed)
    new_nets: list[list[tuple[int, int]]] = []
    active_indices: list[int] = []
    stubs: list[tuple[int, int]] = []
    lengths: list[int] = []

    for idx, net in enumerate(board.nets):
        if 2 <= len(net) <= board.max_net_degree:
            active_indices.append(idx)
            lengths.append(len(net))
            stubs.extend(net)
        new_nets.append(list(net))

    if not stubs:
        return copy.deepcopy(board)

    perm = rng.permutation(len(stubs))
    shuffled_stubs = [stubs[int(i)] for i in perm]

    rebuilt: list[list[tuple[int, int]]] = []
    cursor = 0
    for k in lengths:
        rebuilt.append(shuffled_stubs[cursor : cursor + k])
        cursor += k

    # Repair duplicate components inside any net via degree-preserving swaps.
    n_active = len(rebuilt)
    for net_i in range(n_active):
        seen: set[int] = set()
        for pos_a in range(len(rebuilt[net_i])):
            cid_a, pid_a = rebuilt[net_i][pos_a]
            if cid_a not in seen:
                seen.add(cid_a)
                continue
            current_cids = {c for c, _ in rebuilt[net_i]}
            swapped = False
            for _ in range(200):
                net_j = int(rng.integers(0, n_active))
                if net_j == net_i:
                    continue
                pos_b = int(rng.integers(0, len(rebuilt[net_j])))
                cid_b, pid_b = rebuilt[net_j][pos_b]
                other_cids = {
                    rebuilt[net_j][q][0]
                    for q in range(len(rebuilt[net_j]))
                    if q != pos_b
                }
                if cid_b not in current_cids and cid_a not in other_cids:
                    rebuilt[net_i][pos_a] = (cid_b, pid_b)
                    rebuilt[net_j][pos_b] = (cid_a, pid_a)
                    seen.add(cid_b)
                    swapped = True
                    break
            if not swapped:
                for net_j in range(n_active):
                    if net_j == net_i:
                        continue
                    for pos_b, (cid_b, pid_b) in enumerate(rebuilt[net_j]):
                        other_cids = {
                            rebuilt[net_j][q][0]
                            for q in range(len(rebuilt[net_j]))
                            if q != pos_b
                        }
                        if cid_b not in current_cids and cid_a not in other_cids:
                            rebuilt[net_i][pos_a] = (cid_b, pid_b)
                            rebuilt[net_j][pos_b] = (cid_a, pid_a)
                            seen.add(cid_b)
                            swapped = True
                            break
                    if swapped:
                        break

    for idx, net in zip(active_indices, rebuilt, strict=True):
        new_nets[idx] = net

    comps = [copy.deepcopy(c) for c in board.components]
    kos = [copy.deepcopy(k) for k in board.keepouts]
    decs = [copy.deepcopy(d) for d in board.decoupling]
    meta = dict(board.meta)
    meta["shuffled_seed"] = seed
    return Board(
        width=board.width,
        height=board.height,
        components=comps,
        nets=new_nets,
        keepouts=kos,
        decoupling=decs,
        clearance=board.clearance,
        edge_margin=board.edge_margin,
        max_net_degree=board.max_net_degree,
        meta=meta,
    )
