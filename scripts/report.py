#!/usr/bin/env python3
"""Format Markdown summary tables directly from JSON files in results/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from diffplace.stats import format_interval


def format_s1_table(s1: dict) -> str:
    """Render Markdown table for Study S1 equal-wall-clock results."""
    hdr = (
        "| Util | N | Random | Quadratic | SA (1x) | SA (4x) | Grad "
        "| Grad vs SA (1x) | Grad time (s) | Dec viol (SA1 / Grad) |"
    )
    lines = [hdr, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in s1["cells"]:
        m = c["methods"]
        vs1 = c["grad_vs_sa_1x"]
        ci_str = format_interval(vs1["pct_lo"], vs1["pct_hi"], decimals=1, suffix="%")
        dec_s = (
            f"{m['sa_1x']['mean_decoupling_violations']:.1f} / "
            f"{m['grad']['mean_decoupling_violations']:.1f} "
            f"(of {m['grad']['mean_decoupling_total']:.0f})"
        )
        lines.append(
            f"| {c['utilisation']:.2f} | {c['n']} "
            f"| {m['random']['ratio_to_best']:.3f} "
            f"| {m['quadratic']['ratio_to_best']:.3f} "
            f"| {m['sa_1x']['ratio_to_best']:.3f} "
            f"| {m['sa_4x']['ratio_to_best']:.3f} "
            f"| {m['grad']['ratio_to_best']:.3f} "
            f"| {vs1['pct_change']:+.1f}% ({ci_str}) "
            f"| {m['grad']['mean_sec']:.3f} "
            f"| {dec_s} |"
        )
    return "\n".join(lines)


def format_s1b_table(s1b: dict) -> str:
    """Render the exploratory quadratic-start equal-time S1b table."""
    hdr = (
        "| Util | N | Quadratic grad HPWL | SA HPWL | Gradient vs SA (95% CI) "
        "| Grad time (s) | SA overrun (max) |"
    )
    lines = [hdr, "|---:|---:|---:|---:|---:|---:|---:|"]
    for cell in s1b["cells"]:
        ratio = cell["gradient_vs_sa"]
        ci_str = format_interval(
            ratio["pct_lo"], ratio["pct_hi"], decimals=1, suffix="%"
        )
        lines.append(
            f"| {cell['utilisation']:.2f} | {cell['n']} "
            f"| {cell['gradient_mean_hpwl']:.1f} "
            f"| {cell['sa_mean_hpwl']:.1f} "
            f"| {ratio['pct_change']:+.1f}% ({ci_str}) "
            f"| {cell['gradient_mean_sec']:.3f} "
            f"| {100.0 * cell['max_sa_overrun_fraction']:.1f}% |"
        )
    return "\n".join(lines)


def format_s2_table(s2: dict) -> str:
    """Render Markdown table for Study S2 CPU vs GPU scaling."""
    hdr = (
        "| N | CPU iter (ms) | GPU iter (ms) | Iter speedup (95% CI) "
        "| CPU total (s) | GPU total (s) | Total speedup (95% CI) |"
    )
    lines = [hdr, "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s2["rows"]:
        if r.get("oom", False):
            lines.append(f"| {r['n']} | OOM | OOM | n/a | n/a | n/a | n/a |")
            continue
        it_ci = format_interval(
            r["iter_speedup_lo"], r["iter_speedup_hi"], decimals=2, suffix="x"
        )
        tot_ci = format_interval(
            r["total_speedup_lo"], r["total_speedup_hi"], decimals=2, suffix="x"
        )
        lines.append(
            f"| {r['n']} | {r['cpu_ms_per_iter']:.2f} | {r['gpu_ms_per_iter']:.2f} "
            f"| {r['iter_speedup']:.2f}x ({it_ci}) "
            f"| {r['cpu_total_sec']:.3f} | {r['gpu_total_sec']:.3f} "
            f"| {r['total_speedup']:.2f}x ({tot_ci}) |"
        )
    return "\n".join(lines)


def format_s3_table(s3: dict) -> str:
    """Render Markdown table for Study S3 ablations at N=400."""
    hdr = (
        "| Util | Variant | Geometrically legal HPWL (mm) | vs default (95% CI) "
        "| Before legalisation overlap | Dec viol |"
    )
    lines = [hdr, "|---:|---|---:|---:|---:|---:|"]
    for cell in s3["cells"]:
        for v in cell["variants"]:
            ci_s = format_interval(
                v["vs_default_pct_lo"], v["vs_default_pct_hi"], decimals=1, suffix="%"
            )
            lines.append(
                f"| {cell['utilisation']:.2f} | `{v['variant']}` "
                f"| {v['mean_hpwl']:.1f} "
                f"| {v['vs_default_pct']:+.1f}% ({ci_s}) "
                f"| {v['pre_legal_overlap_ratio']:.4f} "
                f"| {v['mean_decoupling_violations']:.1f} |"
            )
    return "\n".join(lines)


def format_s4_table(s4: dict) -> str:
    """Render Markdown table for Study S4 keep-out and decoupling constraint cost."""
    hdr = (
        "| Util | Penalties | Pre HPWL | Geometrically legal HPWL "
        "| vs none (95% CI) | Pre keep-out area (mm^2) "
        "| Pre legalisation dec viol / mean excess (mm) "
        "| Post legalisation dec viol / mean excess (mm) |"
    )
    lines = [hdr, "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for cell in s4["cells"]:
        for m in cell["modes"]:
            ci_s = format_interval(
                m["post_hpwl_vs_none_lo"],
                m["post_hpwl_vs_none_hi"],
                decimals=1,
                suffix="%",
            )
            lines.append(
                f"| {cell['utilisation']:.2f} | `{m['mode']}` "
                f"| {m['mean_pre_hpwl']:.1f} | {m['mean_post_hpwl']:.1f} "
                f"| {m['post_hpwl_vs_none_pct']:+.1f}% ({ci_s}) "
                f"| {m['pre_keepout_overlap_area']:.2f} "
                f"| {100.0 * m['pre_decoupling_viol_rate']:.1f}% / "
                f"{m['mean_pre_decoupling_excess']:.3f} "
                f"| {100.0 * m['post_decoupling_viol_rate']:.1f}% / "
                f"{m['mean_post_decoupling_excess']:.3f} |"
            )
    return "\n".join(lines)


def format_s4b_table(s4b: dict) -> str:
    """Render the opt-in S4b decoupling repair comparison."""
    hdr = (
        "| Util | Violation rate before | after | Mean excess before (mm) "
        "| after | HPWL change (95% CI) | Mean extra time (s) |"
    )
    lines = [hdr, "|---:|---:|---:|---:|---:|---:|---:|"]
    for cell in s4b["cells"]:
        ci_s = format_interval(
            cell["hpwl_change_pct_lo"],
            cell["hpwl_change_pct_hi"],
            decimals=2,
            suffix="%",
        )
        lines.append(
            f"| {cell['utilisation']:.2f} "
            f"| {100.0 * cell['before_violation_rate']:.1f}% "
            f"| {100.0 * cell['after_violation_rate']:.1f}% "
            f"| {cell['before_mean_excess']:.3f} "
            f"| {cell['after_mean_excess']:.3f} "
            f"| {cell['hpwl_change_pct']:+.2f}% ({ci_s}) "
            f"| {cell['mean_extra_sec']:.4f} |"
        )
    return "\n".join(lines)


def format_s5_table(s5: dict) -> str:
    """Render Markdown table for Study S5 structured vs shuffled netlists."""
    hdr = (
        "| Util | Structured gain vs random | Shuffled gain vs random "
        "| Shuffled / structured gain ratio (95% CI) |"
    )
    lines = [hdr, "|---:|---:|---:|---:|"]
    for c in s5["cells"]:
        str_ci = format_interval(
            c["structured_gain_lo"], c["structured_gain_hi"], decimals=1, suffix="%"
        )
        shuf_ci = format_interval(
            c["shuffled_gain_lo"], c["shuffled_gain_hi"], decimals=1, suffix="%"
        )
        rat_ci = format_interval(c["gain_ratio_lo"], c["gain_ratio_hi"], decimals=3)
        lines.append(
            f"| {c['utilisation']:.2f} "
            f"| {c['structured_gain_pct']:.1f}% ({str_ci}) "
            f"| {c['shuffled_gain_pct']:.1f}% ({shuf_ci}) "
            f"| {c['shuffled_over_structured_gain_ratio']:.3f} ({rat_ci}) |"
        )
    return "\n".join(lines)


def render_all(results_dir: Path) -> str:
    """Render all available result tables into one Markdown report string."""
    sections: list[str] = []
    p1 = results_dir / "s1_equal_time.json"
    if p1.exists():
        sections.append(
            "### S1: Equal wall-clock quality\n\n"
            + format_s1_table(json.loads(p1.read_text()))
        )
    p1b = results_dir / "s1b_quadratic_equal_time.json"
    if p1b.exists():
        sections.append(
            "### S1b: Quadratic-start equal-time comparison\n\n"
            + format_s1b_table(json.loads(p1b.read_text()))
        )
    p2 = results_dir / "s2_gpu_scaling.json"
    if p2.exists():
        sections.append(
            "### S2: CPU vs GPU scaling\n\n"
            + format_s2_table(json.loads(p2.read_text()))
        )
    p3 = results_dir / "s3_ablations.json"
    if p3.exists():
        sections.append(
            "### S3: Schedule and start ablations\n\n"
            + format_s3_table(json.loads(p3.read_text()))
        )
    p4 = results_dir / "s4_constraints.json"
    if p4.exists():
        sections.append(
            "### S4: Constraint cost\n\n" + format_s4_table(json.loads(p4.read_text()))
        )
    p4b = results_dir / "s4b_decoupling_repair.json"
    if p4b.exists():
        sections.append(
            "### S4b: Opt-in decoupling repair\n\n"
            + format_s4b_table(json.loads(p4b.read_text()))
        )
    p5 = results_dir / "s5_structure.json"
    if p5.exists():
        sections.append(
            "### S5: Shuffled connectivity control\n\n"
            + format_s5_table(json.loads(p5.read_text()))
        )
    return "\n\n".join(sections)


def main() -> None:
    """Print Markdown tables from results/*.json to stdout."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
    )
    args = parser.parse_args()
    print(render_all(args.results_dir))


if __name__ == "__main__":
    main()
