"""Benchmark runners for SA validation tuning and placement studies S1 to S5."""

from __future__ import annotations

import os
import platform
import time
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch

from diffplace._cpp import repair_decoupling_cpp
from diffplace.baselines import run_quadratic_placement, run_random_placement
from diffplace.board import Board, board_to_dict, check_legality, compute_hpwl
from diffplace.generator import make_board, shuffle_connectivity
from diffplace.placer import PlacerConfig, run_gradient_placer
from diffplace.sa import SAParams, run_simulated_annealing
from diffplace.stats import mean_ci, paired_gain_ratio_ci, paired_ratio_ci


def machine_metadata(include_cuda: bool = False) -> dict[str, Any]:
    """Collect public hardware, thread-count, and OS load metadata."""
    load = (
        [round(float(x), 2) for x in os.getloadavg()]
        if hasattr(os, "getloadavg")
        else [0.0, 0.0, 0.0]
    )
    info: dict[str, Any] = {
        "os_arch": f"{platform.system()}-{platform.machine()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "loadavg_1_5_15": load,
    }
    if include_cuda and torch.cuda.is_available():
        info["gpu_name"] = str(torch.cuda.get_device_name(0))
    return info


def _warmup_kernels() -> None:
    """Run one tiny board through PyTorch and C++ to warm up dispatch caches."""
    b = make_board(seed=999, n=16, utilisation=0.35)
    run_gradient_placer(b, seed=1, config=PlacerConfig(max_iters=5), device="cpu")
    run_simulated_annealing(b, seed=1, budget_sec=0.0, max_moves=200)


def _require_geometrically_legal(
    board: Board, x: np.ndarray, y: np.ndarray, label: str
) -> dict[str, Any]:
    """Recheck returned coordinates and stop a study on hard-geometry failure."""
    report = check_legality(board, x, y)
    if not report["geometrically_legal"]:
        raise RuntimeError(f"{label} failed geometric legality.")
    return report


def tune_sa_on_validation(
    val_seeds: list[int] | None = None,
    val_sizes: list[int] | None = None,
    utilisations: list[float] | None = None,
    placer_cfg: PlacerConfig | None = None,
) -> dict[str, Any]:
    """Grid-search SA parameters on validation seeds disjoint from test seeds."""
    torch.set_num_threads(1)
    _warmup_kernels()
    seeds = val_seeds if val_seeds is not None else [101, 102, 103]
    sizes = val_sizes if val_sizes is not None else [100, 400]
    utils = utilisations if utilisations is not None else [0.35, 0.60]
    p_cfg = placer_cfg if placer_cfg is not None else PlacerConfig()

    # Measure reference gradient placer time and HPWL once per validation board.
    val_cases: list[tuple[Board, float, float, int]] = []
    for n in sizes:
        for util in utils:
            for sd in seeds:
                b = make_board(seed=sd, n=n, utilisation=util)
                g = run_gradient_placer(b, seed=sd + 1000, config=p_cfg, device="cpu")
                val_cases.append((b, float(g["elapsed_sec"]), float(g["hpwl"]), sd))

    grid = [
        SAParams(c_t0=0.8, r_cool=1e-3, p_swap=0.15, s_scale=0.20, dec_weight=4.0),
        SAParams(c_t0=1.2, r_cool=5e-4, p_swap=0.20, s_scale=0.25, dec_weight=4.0),
        SAParams(c_t0=1.5, r_cool=3e-4, p_swap=0.20, s_scale=0.25, dec_weight=4.0),
        SAParams(c_t0=1.5, r_cool=1e-4, p_swap=0.25, s_scale=0.30, dec_weight=4.0),
        SAParams(c_t0=2.0, r_cool=3e-4, p_swap=0.30, s_scale=0.25, dec_weight=4.0),
        SAParams(c_t0=1.0, r_cool=2e-4, p_swap=0.10, s_scale=0.35, dec_weight=4.0),
        SAParams(c_t0=1.8, r_cool=5e-4, p_swap=0.20, s_scale=0.18, dec_weight=4.0),
        SAParams(c_t0=1.2, r_cool=2e-4, p_swap=0.25, s_scale=0.22, dec_weight=4.0),
    ]

    records: list[dict[str, Any]] = []
    best_idx = 0
    best_score = float("inf")

    for idx, cand in enumerate(grid):
        norm_hpwls: list[float] = []
        dec_viols: list[float] = []
        for b, budget, ref_hpwl, sd in val_cases:
            res = run_simulated_annealing(
                b, seed=sd + 2000, budget_sec=budget, params=cand
            )
            leg = check_legality(b, res["x"], res["y"])
            norm_hpwls.append(float(res["best_hpwl"]) / max(ref_hpwl, 1e-9))
            dec_viols.append(
                float(leg["decoupling_violations"])
                / float(max(1, leg["decoupling_total"]))
            )
        mean_norm = float(np.mean(norm_hpwls))
        mean_dec = float(np.mean(dec_viols))
        score = mean_norm + 0.05 * mean_dec
        rec = {
            "params": asdict(cand),
            "mean_hpwl_over_grad": round(mean_norm, 5),
            "mean_decoupling_viol_rate": round(mean_dec, 5),
            "val_score": round(score, 5),
        }
        records.append(rec)
        if score < best_score:
            best_score = score
            best_idx = idx

    return {
        "study": "sa_tuning",
        "val_seeds": seeds,
        "val_sizes": sizes,
        "utilisations": utils,
        "best_params": records[best_idx]["params"],
        "best_val_score": records[best_idx]["val_score"],
        "candidates": records,
        "meta": machine_metadata(include_cuda=False),
    }


def run_study_s1(
    sizes: list[int],
    utilisations: list[float],
    seeds: list[int],
    sa_params: SAParams,
    placer_cfg: PlacerConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run S1 equal-wall-clock quality comparison on a single CPU thread."""
    torch.set_num_threads(1)
    _warmup_kernels()
    p_cfg = placer_cfg if placer_cfg is not None else PlacerConfig()
    methods = ["random", "quadratic", "sa_1x", "sa_4x", "grad"]
    cells: list[dict[str, Any]] = []
    layout_snapshot: dict[str, Any] | None = None

    for util in utilisations:
        for n in sizes:
            per_method_hpwl: dict[str, list[float]] = {m: [] for m in methods}
            per_method_sec: dict[str, list[float]] = {m: [] for m in methods}
            per_method_legal: dict[str, list[bool]] = {m: [] for m in methods}
            per_method_dec_v: dict[str, list[int]] = {m: [] for m in methods}
            per_method_dec_tot: list[int] = []
            best_hpwls: list[float] = []
            grad_pre_hpwls: list[float] = []
            instances_out: list[dict[str, Any]] = []

            for sd in seeds:
                board = make_board(seed=sd, n=n, utilisation=util)
                g_res = run_gradient_placer(
                    board, seed=sd + 1000, config=p_cfg, device="cpu"
                )
                budget = float(g_res["elapsed_sec"])

                sa1_res = run_simulated_annealing(
                    board, seed=sd + 2000, budget_sec=budget, params=sa_params
                )
                sa4_res = run_simulated_annealing(
                    board, seed=sd + 3000, budget_sec=4.0 * budget, params=sa_params
                )
                q_res = run_quadratic_placement(board)
                r_res = run_random_placement(board, seed=sd + 4000)

                raw_map = {
                    "random": (r_res["x"], r_res["y"], r_res["elapsed_sec"]),
                    "quadratic": (q_res["x"], q_res["y"], q_res["elapsed_sec"]),
                    "sa_1x": (sa1_res["x"], sa1_res["y"], sa1_res["elapsed_sec"]),
                    "sa_4x": (sa4_res["x"], sa4_res["y"], sa4_res["elapsed_sec"]),
                    "grad": (g_res["x"], g_res["y"], g_res["elapsed_sec"]),
                }

                inst_hpwls: dict[str, float] = {}
                inst_legs: dict[str, dict[str, Any]] = {}
                for m_name, (mx, my, msec) in raw_map.items():
                    leg = check_legality(board, mx, my)
                    if not leg["geometrically_legal"]:
                        raise RuntimeError(
                            f"S1 {m_name} placement is not geometrically legal "
                            f"(N={n}, utilisation={util}, seed={sd})"
                        )
                    hp = compute_hpwl(board, mx, my)
                    inst_hpwls[m_name] = hp
                    inst_legs[m_name] = leg
                    per_method_hpwl[m_name].append(hp)
                    per_method_sec[m_name].append(float(msec))
                    per_method_legal[m_name].append(bool(leg["geometrically_legal"]))
                    per_method_dec_v[m_name].append(int(leg["decoupling_violations"]))

                per_method_dec_tot.append(len(board.decoupling))
                legal_candidates = [
                    inst_hpwls[m_name]
                    for m_name in methods
                    if inst_legs[m_name]["geometrically_legal"]
                ]
                best_h = (
                    min(legal_candidates) if legal_candidates else inst_hpwls["grad"]
                )
                best_hpwls.append(best_h)
                grad_pre_hpwls.append(float(g_res["pre_hpwl"]))

                instances_out.append(
                    {
                        "seed": sd,
                        "best_hpwl": round(best_h, 4),
                        "grad_pre_hpwl": round(float(g_res["pre_hpwl"]), 4),
                        "grad_pre_legal_overlap_ratio": float(
                            g_res["final_overlap_ratio"]
                        ),
                        "grad_iters": int(g_res["iters_run"]),
                        "hpwl": {k: round(v, 4) for k, v in inst_hpwls.items()},
                        "sec": {k: round(float(raw_map[k][2]), 5) for k in methods},
                        "decoupling_violations": {
                            k: int(inst_legs[k]["decoupling_violations"])
                            for k in methods
                        },
                        "geometrically_legal": {
                            k: bool(inst_legs[k]["geometrically_legal"])
                            for k in methods
                        },
                    }
                )

                if layout_snapshot is None and n == 100 and abs(util - 0.35) < 1e-6:
                    layout_snapshot = {
                        "board": board_to_dict(board),
                        "grad_x": [float(v) for v in g_res["x"]],
                        "grad_y": [float(v) for v in g_res["y"]],
                        "grad_hpwl": float(inst_hpwls["grad"]),
                        "sa_1x_x": [float(v) for v in sa1_res["x"]],
                        "sa_1x_y": [float(v) for v in sa1_res["y"]],
                        "sa_1x_hpwl": float(inst_hpwls["sa_1x"]),
                        "meta": machine_metadata(include_cuda=False),
                    }

            summary_methods: dict[str, Any] = {}
            total_dec_pairs = sum(per_method_dec_tot)
            for m_name in methods:
                ratio_best = paired_ratio_ci(
                    per_method_hpwl[m_name], best_hpwls, seed=100 + n
                )
                sec_stats = mean_ci(per_method_sec[m_name], seed=200 + n)
                dec_v_list = per_method_dec_v[m_name]
                summary_methods[m_name] = {
                    "mean_hpwl": round(float(np.mean(per_method_hpwl[m_name])), 3),
                    "ratio_to_best": round(ratio_best["ratio"], 4),
                    "ratio_to_best_lo": round(ratio_best["ratio_lo"], 4),
                    "ratio_to_best_hi": round(ratio_best["ratio_hi"], 4),
                    "mean_sec": round(sec_stats["mean"], 5),
                    "geometrically_legal_rate": round(
                        float(np.mean(per_method_legal[m_name])), 3
                    ),
                    "mean_decoupling_violations": round(float(np.mean(dec_v_list)), 2),
                    "mean_decoupling_total": round(
                        float(np.mean(per_method_dec_tot)), 2
                    ),
                    "decoupling_pair_pass_rate": round(
                        1.0 - (sum(dec_v_list) / float(max(1, total_dec_pairs))), 4
                    ),
                    "decoupling_zero_inst_rate": round(
                        float(np.mean([v == 0 for v in dec_v_list])), 3
                    ),
                }

            vs_sa1 = paired_ratio_ci(
                per_method_hpwl["grad"], per_method_hpwl["sa_1x"], seed=300 + n
            )
            vs_sa4 = paired_ratio_ci(
                per_method_hpwl["grad"], per_method_hpwl["sa_4x"], seed=400 + n
            )
            leg_delta = paired_ratio_ci(
                per_method_hpwl["grad"], grad_pre_hpwls, seed=500 + n
            )

            cells.append(
                {
                    "n": n,
                    "utilisation": util,
                    "n_seeds": len(seeds),
                    "loadavg_after_cell": (
                        [round(float(x), 2) for x in os.getloadavg()]
                        if hasattr(os, "getloadavg")
                        else [0.0, 0.0, 0.0]
                    ),
                    "methods": summary_methods,
                    "grad_vs_sa_1x": {k: round(v, 4) for k, v in vs_sa1.items()},
                    "grad_vs_sa_4x": {k: round(v, 4) for k, v in vs_sa4.items()},
                    "grad_legalisation_change": {
                        k: round(v, 4) for k, v in leg_delta.items()
                    },
                    "instances": instances_out,
                }
            )
            print(
                f"[S1] completed util={util:.2f} N={n}: "
                f"grad_vs_sa1={vs_sa1['pct_change']:+.1f}%",
                flush=True,
            )

    result = {
        "study": "s1_equal_time",
        "sizes": sizes,
        "utilisations": utilisations,
        "seeds": seeds,
        "sa_params": asdict(sa_params),
        "placer_config": asdict(p_cfg),
        "meta": machine_metadata(include_cuda=False),
        "cells": cells,
    }
    return result, layout_snapshot


def run_study_s1b(
    sizes: list[int],
    utilisations: list[float],
    seeds: list[int],
    sa_params: SAParams,
    placer_cfg: PlacerConfig | None = None,
) -> dict[str, Any]:
    """Compare quadratic-start gradient placement with time-matched SA."""
    torch.set_num_threads(1)
    _warmup_kernels()
    base_cfg = placer_cfg if placer_cfg is not None else PlacerConfig()
    p_cfg = replace(base_cfg, init_mode="quadratic")
    cells: list[dict[str, Any]] = []

    for util in utilisations:
        for n in sizes:
            grad_hpwls: list[float] = []
            sa_hpwls: list[float] = []
            grad_secs: list[float] = []
            sa_secs: list[float] = []
            overrun_fractions: list[float] = []
            instances: list[dict[str, Any]] = []

            for sd in seeds:
                board = make_board(seed=sd, n=n, utilisation=util)
                grad = run_gradient_placer(
                    board, seed=sd + 1000, config=p_cfg, device="cpu"
                )
                grad_leg = check_legality(board, grad["x"], grad["y"])
                if not grad["legal_ok"] or not grad_leg["geometrically_legal"]:
                    raise RuntimeError(
                        f"S1b gradient placement failed hard legality for seed {sd}, "
                        f"N={n}, utilisation={util}."
                    )

                budget = float(grad["elapsed_sec"])
                sa = run_simulated_annealing(
                    board, seed=sd + 2000, budget_sec=budget, params=sa_params
                )
                sa_leg = check_legality(board, sa["x"], sa["y"])
                if not sa["legal_ok"] or not sa_leg["geometrically_legal"]:
                    raise RuntimeError(
                        f"S1b SA placement failed hard legality for seed {sd}, "
                        f"N={n}, utilisation={util}."
                    )

                grad_hpwl = compute_hpwl(board, grad["x"], grad["y"])
                sa_hpwl = compute_hpwl(board, sa["x"], sa["y"])
                grad_hpwls.append(grad_hpwl)
                sa_hpwls.append(sa_hpwl)
                grad_secs.append(budget)
                sa_secs.append(float(sa["elapsed_sec"]))
                overrun_fractions.append(
                    (float(sa["elapsed_sec"]) - budget) / max(budget, 1e-12)
                )
                instances.append(
                    {
                        "seed": sd,
                        "budget_sec": budget,
                        "gradient_hpwl": grad_hpwl,
                        "sa_hpwl": sa_hpwl,
                        "gradient_sec": budget,
                        "sa_sec": float(sa["elapsed_sec"]),
                        "sa_overrun_fraction": overrun_fractions[-1],
                        "gradient_geometrically_legal": bool(
                            grad_leg["geometrically_legal"]
                        ),
                        "sa_geometrically_legal": bool(sa_leg["geometrically_legal"]),
                        "gradient_decoupling_violations": int(
                            grad_leg["decoupling_violations"]
                        ),
                        "sa_decoupling_violations": int(
                            sa_leg["decoupling_violations"]
                        ),
                    }
                )

            ratio = paired_ratio_ci(grad_hpwls, sa_hpwls, seed=1100 + n)
            cells.append(
                {
                    "n": n,
                    "utilisation": util,
                    "n_seeds": len(seeds),
                    "gradient_mean_hpwl": float(np.mean(grad_hpwls)),
                    "sa_mean_hpwl": float(np.mean(sa_hpwls)),
                    "gradient_vs_sa": ratio,
                    "gradient_mean_sec": float(np.mean(grad_secs)),
                    "sa_mean_sec": float(np.mean(sa_secs)),
                    "mean_sa_overrun_fraction": float(np.mean(overrun_fractions)),
                    "max_sa_overrun_fraction": float(np.max(overrun_fractions)),
                    "instances": instances,
                }
            )
            print(
                f"[S1b] completed util={util:.2f} N={n}: "
                f"gradient_vs_sa={ratio['pct_change']:+.1f}%",
                flush=True,
            )

    return {
        "study": "s1b_quadratic_equal_time",
        "exploratory": True,
        "sizes": sizes,
        "utilisations": utilisations,
        "seeds": seeds,
        "sa_params": asdict(sa_params),
        "placer_config": asdict(p_cfg),
        "meta": machine_metadata(include_cuda=False),
        "cells": cells,
    }


def _interpolate_crossover(sizes: list[int], speedups: list[float]) -> float | None:
    """Interpolate log-linearly the component count where speedup crosses 1.0x."""
    for i in range(len(sizes) - 1):
        s0, s1 = speedups[i], speedups[i + 1]
        if s0 <= 1.0 < s1:
            frac = (1.0 - s0) / max(s1 - s0, 1e-12)
            log_n = np.log(sizes[i]) + frac * (np.log(sizes[i + 1]) - np.log(sizes[i]))
            return round(float(np.exp(log_n)), 1)
    if speedups and speedups[0] > 1.0:
        return float(sizes[0])
    return None


def run_study_s2(
    sizes: list[int],
    seeds: list[int],
    utilisation: float = 0.35,
    fixed_iters: int = 200,
    gpu_device: str = "cuda",
) -> dict[str, Any]:
    """Run S2 scaling study comparing 1 CPU thread against GPU on the same host."""
    torch.set_num_threads(1)
    b_warm = make_board(seed=998, n=24, utilisation=utilisation)
    warm_cfg = PlacerConfig(max_iters=5, stop_on_converge=False)
    run_gradient_placer(b_warm, seed=1, config=warm_cfg, device="cpu")
    run_gradient_placer(b_warm, seed=1, config=warm_cfg, device=gpu_device)

    bench_cfg = PlacerConfig(max_iters=fixed_iters, stop_on_converge=False)
    rows: list[dict[str, Any]] = []
    ran_sizes: list[int] = []
    iter_speedups: list[float] = []
    total_speedups: list[float] = []

    for n in sizes:
        cpu_iter_s: list[float] = []
        gpu_iter_s: list[float] = []
        cpu_tot_s: list[float] = []
        gpu_tot_s: list[float] = []
        cpu_hpwls: list[float] = []
        gpu_hpwls: list[float] = []
        instances: list[dict[str, Any]] = []

        try:
            for sd in seeds:
                board = make_board(seed=sd, n=n, utilisation=utilisation)
                c_res = run_gradient_placer(
                    board, seed=sd + 1000, config=bench_cfg, device="cpu"
                )
                g_res = run_gradient_placer(
                    board, seed=sd + 1000, config=bench_cfg, device=gpu_device
                )
                cpu_iter_s.append(float(c_res["sec_per_iter"]))
                gpu_iter_s.append(float(g_res["sec_per_iter"]))
                cpu_tot_s.append(float(c_res["elapsed_sec"]))
                gpu_tot_s.append(float(g_res["elapsed_sec"]))
                cpu_hpwls.append(float(c_res["hpwl"]))
                gpu_hpwls.append(float(g_res["hpwl"]))
                instances.append(
                    {
                        "seed": sd,
                        "cpu_sec_per_iter": float(c_res["sec_per_iter"]),
                        "gpu_sec_per_iter": float(g_res["sec_per_iter"]),
                        "cpu_total_sec": float(c_res["elapsed_sec"]),
                        "gpu_total_sec": float(g_res["elapsed_sec"]),
                        "cpu_hpwl": float(c_res["hpwl"]),
                        "gpu_hpwl": float(g_res["hpwl"]),
                    }
                )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                rows.append({"n": n, "oom": True})
                continue
            raise

        it_sp = paired_ratio_ci(cpu_iter_s, gpu_iter_s, seed=600 + n)
        tot_sp = paired_ratio_ci(cpu_tot_s, gpu_tot_s, seed=700 + n)
        ran_sizes.append(n)
        iter_speedups.append(it_sp["ratio"])
        total_speedups.append(tot_sp["ratio"])

        rows.append(
            {
                "n": n,
                "oom": False,
                "fixed_iters": fixed_iters,
                "cpu_ms_per_iter": round(1000.0 * float(np.mean(cpu_iter_s)), 4),
                "gpu_ms_per_iter": round(1000.0 * float(np.mean(gpu_iter_s)), 4),
                "iter_speedup": round(it_sp["ratio"], 3),
                "iter_speedup_lo": round(it_sp["ratio_lo"], 3),
                "iter_speedup_hi": round(it_sp["ratio_hi"], 3),
                "cpu_total_sec": round(float(np.mean(cpu_tot_s)), 4),
                "gpu_total_sec": round(float(np.mean(gpu_tot_s)), 4),
                "total_speedup": round(tot_sp["ratio"], 3),
                "total_speedup_lo": round(tot_sp["ratio_lo"], 3),
                "total_speedup_hi": round(tot_sp["ratio_hi"], 3),
                "cpu_mean_hpwl": round(float(np.mean(cpu_hpwls)), 2),
                "gpu_mean_hpwl": round(float(np.mean(gpu_hpwls)), 2),
                "loadavg_after_row": (
                    [round(float(x), 2) for x in os.getloadavg()]
                    if hasattr(os, "getloadavg")
                    else [0.0, 0.0, 0.0]
                ),
                "instances": instances,
            }
        )
        print(
            f"[S2] completed N={n}: iter_speedup={it_sp['ratio']:.2f}x",
            flush=True,
        )

    return {
        "study": "s2_gpu_scaling",
        "utilisation": utilisation,
        "fixed_iters": fixed_iters,
        "seeds": seeds,
        "gpu_device": gpu_device,
        "iter_crossover_n": _interpolate_crossover(ran_sizes, iter_speedups),
        "total_crossover_n": _interpolate_crossover(ran_sizes, total_speedups),
        "meta": machine_metadata(include_cuda=(gpu_device == "cuda")),
        "rows": rows,
    }


def run_study_s3(
    n: int = 400,
    utilisations: list[float] | None = None,
    seeds: list[int] | None = None,
    max_iters: int = 260,
) -> dict[str, Any]:
    """Run S3 schedule and initialisation ablations at fixed component count n."""
    torch.set_num_threads(1)
    _warmup_kernels()
    utils = utilisations if utilisations is not None else [0.35, 0.60]
    sds = seeds if seeds is not None else [1, 2, 3, 4, 5]

    variants: list[tuple[str, PlacerConfig]] = [
        ("annealed_ramped_centre", PlacerConfig(max_iters=max_iters)),
        (
            "gamma_fixed_small",
            PlacerConfig(max_iters=max_iters, gamma_schedule="fixed_small"),
        ),
        (
            "gamma_fixed_large",
            PlacerConfig(max_iters=max_iters, gamma_schedule="fixed_large"),
        ),
        (
            "lambda_fixed_low",
            PlacerConfig(max_iters=max_iters, lambda_schedule="fixed_low"),
        ),
        (
            "lambda_fixed_high",
            PlacerConfig(max_iters=max_iters, lambda_schedule="fixed_high"),
        ),
        ("init_random", PlacerConfig(max_iters=max_iters, init_mode="random")),
        ("init_quadratic", PlacerConfig(max_iters=max_iters, init_mode="quadratic")),
    ]

    cells: list[dict[str, Any]] = []
    for util in utils:
        boards = [make_board(seed=sd, n=n, utilisation=util) for sd in sds]
        hpwl_by_var: dict[str, list[float]] = {}
        pre_ov_by_var: dict[str, list[float]] = {}
        sec_by_var: dict[str, list[float]] = {}
        dec_by_var: dict[str, list[int]] = {}
        instances_by_var: dict[str, list[dict[str, Any]]] = {}

        for v_name, cfg in variants:
            hpwls: list[float] = []
            ovs: list[float] = []
            secs: list[float] = []
            decs: list[int] = []
            instances: list[dict[str, Any]] = []
            for sd, board in zip(sds, boards, strict=True):
                res = run_gradient_placer(
                    board, seed=sd + 1000, config=cfg, device="cpu"
                )
                post = _require_geometrically_legal(
                    board, res["x"], res["y"], f"S3 {v_name} seed {sd}"
                )
                if not res["legal_ok"]:
                    raise RuntimeError(f"S3 {v_name} seed {sd} legaliser failed.")
                hpwls.append(float(res["hpwl"]))
                ovs.append(float(res["final_overlap_ratio"]))
                secs.append(float(res["elapsed_sec"]))
                decs.append(int(post["decoupling_violations"]))
                instances.append(
                    {
                        "seed": sd,
                        "hpwl": float(res["hpwl"]),
                        "elapsed_sec": float(res["elapsed_sec"]),
                        "pre_legal_overlap_ratio": float(res["final_overlap_ratio"]),
                        "geometrically_legal": bool(post["geometrically_legal"]),
                        "decoupling_violations": int(post["decoupling_violations"]),
                    }
                )
            hpwl_by_var[v_name] = hpwls
            pre_ov_by_var[v_name] = ovs
            sec_by_var[v_name] = secs
            dec_by_var[v_name] = decs
            instances_by_var[v_name] = instances

        base_hpwls = hpwl_by_var["annealed_ramped_centre"]
        var_rows: list[dict[str, Any]] = []
        for idx, (v_name, _) in enumerate(variants):
            cmp = paired_ratio_ci(hpwl_by_var[v_name], base_hpwls, seed=800 + idx)
            var_rows.append(
                {
                    "variant": v_name,
                    "mean_hpwl": round(float(np.mean(hpwl_by_var[v_name])), 2),
                    "vs_default_pct": round(cmp["pct_change"], 3),
                    "vs_default_pct_lo": round(cmp["pct_lo"], 3),
                    "vs_default_pct_hi": round(cmp["pct_hi"], 3),
                    "pre_legal_overlap_ratio": round(
                        float(np.mean(pre_ov_by_var[v_name])), 5
                    ),
                    "mean_decoupling_violations": round(
                        float(np.mean(dec_by_var[v_name])), 2
                    ),
                    "mean_sec": round(float(np.mean(sec_by_var[v_name])), 4),
                    "geometrically_legal_rate": 1.0,
                    "instances": instances_by_var[v_name],
                }
            )
        cells.append({"n": n, "utilisation": util, "variants": var_rows})

    return {
        "study": "s3_ablations",
        "n": n,
        "utilisations": utils,
        "seeds": sds,
        "max_iters": max_iters,
        "meta": machine_metadata(include_cuda=False),
        "cells": cells,
    }


def run_study_s4(
    n: int = 400,
    utilisations: list[float] | None = None,
    seeds: list[int] | None = None,
    max_iters: int = 260,
) -> dict[str, Any]:
    """Run S4 keep-out and decoupling constraint cost before and after legalising."""
    torch.set_num_threads(1)
    _warmup_kernels()
    utils = utilisations if utilisations is not None else [0.35, 0.60]
    sds = seeds if seeds is not None else [1, 2, 3, 4, 5]

    modes = [
        ("none", False, False),
        ("keepout_only", True, False),
        ("decoupling_only", False, True),
        ("both", True, True),
    ]

    cells: list[dict[str, Any]] = []
    for util in utils:
        boards = [make_board(seed=sd, n=n, utilisation=util) for sd in sds]
        post_hpwl_map: dict[str, list[float]] = {}
        raw_rows: dict[str, dict[str, Any]] = {}

        for m_name, use_ko, use_dec in modes:
            cfg = PlacerConfig(
                max_iters=max_iters, use_keepout=use_ko, use_decoupling=use_dec
            )
            pre_hpwls: list[float] = []
            post_hpwls: list[float] = []
            pre_ko_areas: list[float] = []
            post_ko_areas: list[float] = []
            pre_dec_v: list[int] = []
            post_dec_v: list[int] = []
            dec_totals: list[int] = []
            pre_dec_excess: list[float] = []
            post_dec_excess: list[float] = []
            instances: list[dict[str, Any]] = []

            for sd, board in zip(sds, boards, strict=True):
                res = run_gradient_placer(
                    board, seed=sd + 1000, config=cfg, device="cpu"
                )
                post = _require_geometrically_legal(
                    board, res["x"], res["y"], f"S4 {m_name} seed {sd}"
                )
                if not res["legal_ok"]:
                    raise RuntimeError(f"S4 {m_name} seed {sd} legaliser failed.")
                pre_hpwls.append(float(res["pre_hpwl"]))
                post_hpwls.append(float(res["hpwl"]))
                pre_ko_areas.append(float(res["pre_legality"]["keepout_overlap_area"]))
                post_ko_areas.append(
                    float(res["post_legality"]["keepout_overlap_area"])
                )
                pre_dec_v.append(int(res["pre_legality"]["decoupling_violations"]))
                post_dec_v.append(int(post["decoupling_violations"]))
                dec_totals.append(int(post["decoupling_total"]))
                pre_dec_excess.append(
                    float(res["pre_legality"]["decoupling_mean_excess"])
                )
                post_dec_excess.append(float(post["decoupling_mean_excess"]))
                instances.append(
                    {
                        "seed": sd,
                        "pre_hpwl": float(res["pre_hpwl"]),
                        "post_hpwl": float(res["hpwl"]),
                        "elapsed_sec": float(res["elapsed_sec"]),
                        "geometrically_legal": bool(post["geometrically_legal"]),
                        "pre_decoupling_violations": int(
                            res["pre_legality"]["decoupling_violations"]
                        ),
                        "post_decoupling_violations": int(
                            post["decoupling_violations"]
                        ),
                        "pre_decoupling_mean_excess": float(
                            res["pre_legality"]["decoupling_mean_excess"]
                        ),
                        "post_decoupling_mean_excess": float(
                            post["decoupling_mean_excess"]
                        ),
                    }
                )

            post_hpwl_map[m_name] = post_hpwls
            tot_pairs = max(1, sum(dec_totals))
            raw_rows[m_name] = {
                "mode": m_name,
                "use_keepout": use_ko,
                "use_decoupling": use_dec,
                "mean_pre_hpwl": round(float(np.mean(pre_hpwls)), 2),
                "mean_post_hpwl": round(float(np.mean(post_hpwls)), 2),
                "pre_keepout_overlap_area": round(float(np.mean(pre_ko_areas)), 4),
                "pre_keepout_viol_inst_rate": round(
                    float(np.mean([a > 1e-6 for a in pre_ko_areas])), 3
                ),
                "post_keepout_overlap_area": round(float(np.mean(post_ko_areas)), 6),
                "pre_decoupling_viol_rate": round(sum(pre_dec_v) / float(tot_pairs), 4),
                "post_decoupling_viol_rate": round(
                    sum(post_dec_v) / float(tot_pairs), 4
                ),
                "mean_pre_decoupling_violations": round(float(np.mean(pre_dec_v)), 2),
                "mean_post_decoupling_violations": round(float(np.mean(post_dec_v)), 2),
                "mean_pre_decoupling_excess": round(float(np.mean(pre_dec_excess)), 4),
                "mean_post_decoupling_excess": round(
                    float(np.mean(post_dec_excess)), 4
                ),
                "mean_decoupling_total": round(float(np.mean(dec_totals)), 2),
                "geometrically_legal_rate": 1.0,
                "instances": instances,
            }

        ref_none = post_hpwl_map["none"]
        mode_rows: list[dict[str, Any]] = []
        for idx, (m_name, _, _) in enumerate(modes):
            cmp = paired_ratio_ci(post_hpwl_map[m_name], ref_none, seed=900 + idx)
            entry = dict(raw_rows[m_name])
            entry["post_hpwl_vs_none_pct"] = round(cmp["pct_change"], 3)
            entry["post_hpwl_vs_none_lo"] = round(cmp["pct_lo"], 3)
            entry["post_hpwl_vs_none_hi"] = round(cmp["pct_hi"], 3)
            mode_rows.append(entry)

        cells.append({"n": n, "utilisation": util, "modes": mode_rows})

    return {
        "study": "s4_constraints",
        "n": n,
        "utilisations": utils,
        "seeds": sds,
        "max_iters": max_iters,
        "meta": machine_metadata(include_cuda=False),
        "cells": cells,
    }


def run_study_s4b(
    n: int = 400,
    utilisations: list[float] | None = None,
    seeds: list[int] | None = None,
    max_iters: int = 260,
) -> dict[str, Any]:
    """Measure opt-in decoupling repair on the default S4 instances."""
    torch.set_num_threads(1)
    _warmup_kernels()
    utils = utilisations if utilisations is not None else [0.35, 0.60]
    sds = seeds if seeds is not None else [1, 2, 3, 4, 5]
    cfg = PlacerConfig(max_iters=max_iters)
    cells: list[dict[str, Any]] = []

    for util in utils:
        instances: list[dict[str, Any]] = []
        before_hpwls: list[float] = []
        after_hpwls: list[float] = []
        before_violations: list[int] = []
        after_violations: list[int] = []
        totals: list[int] = []
        before_excess: list[float] = []
        after_excess: list[float] = []
        extra_secs: list[float] = []

        for sd in sds:
            board = make_board(seed=sd, n=n, utilisation=util)
            base = run_gradient_placer(board, seed=sd + 1000, config=cfg, device="cpu")
            before = _require_geometrically_legal(
                board, base["x"], base["y"], f"S4b before seed {sd}"
            )
            t_repair = time.perf_counter()
            repaired_x, repaired_y, repair_ok = repair_decoupling_cpp(
                board, base["x"], base["y"]
            )
            repair_sec = time.perf_counter() - t_repair
            if not repair_ok:
                raise RuntimeError(f"S4b repair failed for seed {sd}.")
            after = _require_geometrically_legal(
                board, repaired_x, repaired_y, f"S4b after seed {sd}"
            )
            if after["decoupling_violations"] > before["decoupling_violations"]:
                raise RuntimeError(f"S4b increased violations for seed {sd}.")

            before_hpwl = float(base["hpwl"])
            after_hpwl = compute_hpwl(board, repaired_x, repaired_y)
            before_hpwls.append(before_hpwl)
            after_hpwls.append(after_hpwl)
            before_violations.append(int(before["decoupling_violations"]))
            after_violations.append(int(after["decoupling_violations"]))
            totals.append(int(before["decoupling_total"]))
            before_excess.append(float(before["decoupling_mean_excess"]))
            after_excess.append(float(after["decoupling_mean_excess"]))
            extra_secs.append(float(repair_sec))
            instances.append(
                {
                    "seed": sd,
                    "before_hpwl": before_hpwl,
                    "after_hpwl": after_hpwl,
                    "extra_sec": float(repair_sec),
                    "before_geometrically_legal": True,
                    "after_geometrically_legal": bool(after["geometrically_legal"]),
                    "before_violations": int(before["decoupling_violations"]),
                    "after_violations": int(after["decoupling_violations"]),
                    "before_mean_excess": float(before["decoupling_mean_excess"]),
                    "after_mean_excess": float(after["decoupling_mean_excess"]),
                    "decoupling_total": int(before["decoupling_total"]),
                }
            )

        hpwl_change = paired_ratio_ci(after_hpwls, before_hpwls, seed=920)
        pair_total = max(1, sum(totals))
        cells.append(
            {
                "n": n,
                "utilisation": util,
                "n_seeds": len(sds),
                "before_violation_rate": sum(before_violations) / pair_total,
                "after_violation_rate": sum(after_violations) / pair_total,
                "before_mean_excess": float(np.mean(before_excess)),
                "after_mean_excess": float(np.mean(after_excess)),
                "hpwl_change_pct": hpwl_change["pct_change"],
                "hpwl_change_pct_lo": hpwl_change["pct_lo"],
                "hpwl_change_pct_hi": hpwl_change["pct_hi"],
                "mean_extra_sec": float(np.mean(extra_secs)),
                "max_extra_sec": float(np.max(extra_secs)),
                "instances": instances,
            }
        )

    return {
        "study": "s4b_decoupling_repair",
        "n": n,
        "utilisations": utils,
        "seeds": sds,
        "max_iters": max_iters,
        "meta": machine_metadata(include_cuda=False),
        "cells": cells,
    }


def run_study_s5(
    n: int = 400,
    utilisations: list[float] | None = None,
    seeds: list[int] | None = None,
    max_iters: int = 260,
) -> dict[str, Any]:
    """Run S5 structure control comparing structured vs shuffled connectivity."""
    torch.set_num_threads(1)
    _warmup_kernels()
    utils = utilisations if utilisations is not None else [0.35, 0.60]
    sds = seeds if seeds is not None else [1, 2, 3, 4, 5]
    cfg = PlacerConfig(max_iters=max_iters)

    cells: list[dict[str, Any]] = []
    for util in utils:
        str_rand: list[float] = []
        str_grad: list[float] = []
        shuf_rand: list[float] = []
        shuf_grad: list[float] = []
        instances: list[dict[str, Any]] = []

        for sd in sds:
            b_str = make_board(seed=sd, n=n, utilisation=util)
            b_shuf = shuffle_connectivity(b_str, seed=sd + 500)

            r_str = run_random_placement(b_str, seed=sd + 4000)
            g_str = run_gradient_placer(b_str, seed=sd + 1000, config=cfg, device="cpu")
            r_shuf = run_random_placement(b_shuf, seed=sd + 4000)
            g_shuf = run_gradient_placer(
                b_shuf, seed=sd + 1000, config=cfg, device="cpu"
            )

            placements = [
                ("structured random", r_str, b_str),
                ("structured gradient", g_str, b_str),
                ("shuffled random", r_shuf, b_shuf),
                ("shuffled gradient", g_shuf, b_shuf),
            ]
            legality: dict[str, dict[str, Any]] = {}
            for label, result, board in placements:
                legality[label] = _require_geometrically_legal(
                    board,
                    result["x"],
                    result["y"],
                    f"S5 {label} seed {sd}",
                )
                if not result["legal_ok"]:
                    raise RuntimeError(f"S5 {label} seed {sd} legaliser failed.")

            values = {
                "seed": sd,
                "structured_random_hpwl": float(r_str["hpwl"]),
                "structured_grad_hpwl": float(g_str["hpwl"]),
                "shuffled_random_hpwl": float(r_shuf["hpwl"]),
                "shuffled_grad_hpwl": float(g_shuf["hpwl"]),
                "structured_random_sec": float(r_str["elapsed_sec"]),
                "structured_grad_sec": float(g_str["elapsed_sec"]),
                "shuffled_random_sec": float(r_shuf["elapsed_sec"]),
                "shuffled_grad_sec": float(g_shuf["elapsed_sec"]),
                "geometrically_legal": {
                    label: bool(report["geometrically_legal"])
                    for label, report in legality.items()
                },
            }
            instances.append(values)
            str_rand.append(values["structured_random_hpwl"])
            str_grad.append(values["structured_grad_hpwl"])
            shuf_rand.append(values["shuffled_random_hpwl"])
            shuf_grad.append(values["shuffled_grad_hpwl"])

        gain = paired_gain_ratio_ci(str_rand, str_grad, shuf_rand, shuf_grad, seed=970)
        cells.append(
            {
                "n": n,
                "utilisation": util,
                "structured_random_hpwl": round(float(np.mean(str_rand)), 2),
                "structured_grad_hpwl": round(float(np.mean(str_grad)), 2),
                "structured_gain_pct": round(100.0 * gain["structured_gain"], 2),
                "structured_gain_lo": round(100.0 * gain["structured_gain_lo"], 2),
                "structured_gain_hi": round(100.0 * gain["structured_gain_hi"], 2),
                "shuffled_random_hpwl": round(float(np.mean(shuf_rand)), 2),
                "shuffled_grad_hpwl": round(float(np.mean(shuf_grad)), 2),
                "shuffled_gain_pct": round(100.0 * gain["shuffled_gain"], 2),
                "shuffled_gain_lo": round(100.0 * gain["shuffled_gain_lo"], 2),
                "shuffled_gain_hi": round(100.0 * gain["shuffled_gain_hi"], 2),
                "shuffled_over_structured_gain_ratio": round(gain["ratio"], 4),
                "gain_ratio_lo": round(gain["ratio_lo"], 4),
                "gain_ratio_hi": round(gain["ratio_hi"], 4),
                "instances": instances,
            }
        )

    return {
        "study": "s5_structure",
        "n": n,
        "utilisations": utils,
        "seeds": sds,
        "max_iters": max_iters,
        "meta": machine_metadata(include_cuda=False),
        "cells": cells,
    }
