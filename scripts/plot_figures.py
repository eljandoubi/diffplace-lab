#!/usr/bin/env python3
"""Render benchmark plots (each under 300 KB) from JSON files in results/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def plot_s1(s1_data: dict, out_path: Path) -> None:
    """Plot geometric HPWL ratio to best method across component count N."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    styles = [
        ("random", "Random + legalise", "#888888", ":", "v"),
        ("quadratic", "Quadratic + legalise", "#d95f02", "--", "^"),
        ("sa_1x", "SA (1x budget)", "#7570b3", "-.", "s"),
        ("sa_4x", "SA (4x budget)", "#e7298a", "--", "D"),
        ("grad", "Gradient placer", "#1b9e77", "-", "o"),
    ]
    for ax, util in zip(axes, [0.35, 0.60], strict=True):
        sub = [c for c in s1_data["cells"] if abs(c["utilisation"] - util) < 1e-6]
        sub.sort(key=lambda c: c["n"])
        ns = [c["n"] for c in sub]
        for key, label, color, ls, marker in styles:
            ys = [c["methods"][key]["ratio_to_best"] for c in sub]
            ax.plot(
                ns,
                ys,
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=4.5,
                linewidth=1.5,
            )
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns], fontsize=8)
        ax.set_xlabel("Component count N")
        ax.set_title(f"Utilisation {util:.2f}")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Geometrically legal HPWL / best HPWL")
    axes[1].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(out_path)


def plot_s2(s2_data: dict, out_path: Path) -> None:
    """Plot CPU (1 thread) vs GPU iteration time and total solve time against N."""
    rows = [r for r in s2_data["rows"] if not r.get("oom", False)]
    ns = [r["n"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    ax1.plot(
        ns,
        [r["cpu_ms_per_iter"] for r in rows],
        marker="s",
        color="#7570b3",
        label="CPU (1 thread)",
        linewidth=1.6,
    )
    ax1.plot(
        ns,
        [r["gpu_ms_per_iter"] for r in rows],
        marker="o",
        color="#1b9e77",
        label="GPU (CUDA)",
        linewidth=1.6,
    )
    if s2_data.get("iter_crossover_n") is not None:
        ax1.axvline(
            s2_data["iter_crossover_n"],
            color="#444444",
            linestyle=":",
            linewidth=1.1,
            label=f"Crossover N={s2_data['iter_crossover_n']:.0f}",
        )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.minorticks_off()
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(n) for n in ns], fontsize=7.5, rotation=25)
    ax1.set_xlabel("Component count N")
    ax1.set_ylabel("Time per gradient iteration (ms)")
    ax1.set_title("Per-iteration scaling")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)

    ax2.plot(
        ns,
        [r["cpu_total_sec"] for r in rows],
        marker="s",
        color="#7570b3",
        label="CPU total (opt + legalise)",
        linewidth=1.6,
    )
    ax2.plot(
        ns,
        [r["gpu_total_sec"] for r in rows],
        marker="o",
        color="#1b9e77",
        label="GPU total (opt + legalise)",
        linewidth=1.6,
    )
    if s2_data.get("total_crossover_n") is not None:
        ax2.axvline(
            s2_data["total_crossover_n"],
            color="#444444",
            linestyle=":",
            linewidth=1.1,
            label=f"Crossover N={s2_data['total_crossover_n']:.0f}",
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.minorticks_off()
    ax2.set_xticks(ns)
    ax2.set_xticklabels([str(n) for n in ns], fontsize=7.5, rotation=25)
    ax2.set_xlabel("Component count N")
    ax2.set_ylabel("Total solve time (s)")
    ax2.set_title("End-to-end solve scaling")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(out_path)


def plot_layout(layout_data: dict, out_path: Path) -> None:
    """Plot side-by-side N=100 legalised layouts for SA (1x) and gradient placer."""
    b = layout_data["board"]
    bw = float(b["width"])
    bh = float(b["height"])
    comps = b["components"]
    kos = b["keepouts"]
    decs = b["decoupling"]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1))
    panels = [
        (
            axes[0],
            layout_data["sa_1x_x"],
            layout_data["sa_1x_y"],
            f"SA (1x budget), HPWL = {layout_data['sa_1x_hpwl']:.0f} mm",
        ),
        (
            axes[1],
            layout_data["grad_x"],
            layout_data["grad_y"],
            f"Gradient placer, HPWL = {layout_data['grad_hpwl']:.0f} mm",
        ),
    ]

    for ax, xs, ys, title in panels:
        ax.add_patch(
            patches.Rectangle(
                (0.0, 0.0),
                bw,
                bh,
                fill=True,
                facecolor="#f8f9fa",
                edgecolor="#222222",
                linewidth=1.2,
            )
        )
        for ko in kos:
            ax.add_patch(
                patches.Rectangle(
                    (ko["x"] - 0.5 * ko["width"], ko["y"] - 0.5 * ko["height"]),
                    ko["width"],
                    ko["height"],
                    facecolor="#f2d7d5",
                    edgecolor="#c0392b",
                    hatch="///",
                    linewidth=0.8,
                )
            )
        for c in comps:
            cid = c["comp_id"]
            cx, cy = xs[cid], ys[cid]
            w, h = c["width"], c["height"]
            if c["fixed"]:
                fc, ec = "#34495e", "#1b2631"
            elif c["kind"].startswith(("bga", "qfp")):
                fc, ec = "#5dade2", "#1f618d"
            elif c["kind"].startswith(("soic", "sot")):
                fc, ec = "#82e0aa", "#1e8449"
            else:
                fc, ec = "#f9e79f", "#b7950b"
            ax.add_patch(
                patches.Rectangle(
                    (cx - 0.5 * w, cy - 0.5 * h),
                    w,
                    h,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=0.6,
                    alpha=0.9,
                )
            )
        for d in decs:
            cap_id = d["cap_id"]
            ic_id = d["ic_id"]
            px, py = comps[ic_id]["pins"][d["ic_pin"]]
            ax.plot(
                [xs[cap_id], xs[ic_id] + px],
                [ys[cap_id], ys[ic_id] + py],
                color="#8e44ad",
                linewidth=0.8,
                alpha=0.8,
            )
        ax.set_xlim(-1.0, bw + 1.0)
        ax.set_ylim(-1.0, bh + 1.0)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(title, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=135)
    plt.close(fig)
    print(out_path)


def main() -> None:
    """Generate available plots from results/*.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
    )
    args = parser.parse_args()
    rdir: Path = args.results_dir

    if (rdir / "s1_equal_time.json").exists():
        s1 = json.loads((rdir / "s1_equal_time.json").read_text())
        plot_s1(s1, rdir / "fig_s1_hpwl.png")
    if (rdir / "s2_gpu_scaling.json").exists():
        s2 = json.loads((rdir / "s2_gpu_scaling.json").read_text())
        plot_s2(s2, rdir / "fig_s2_scaling.png")
    if (rdir / "layout_n100.json").exists():
        lay = json.loads((rdir / "layout_n100.json").read_text())
        plot_layout(lay, rdir / "fig_layout_n100.png")


if __name__ == "__main__":
    main()
