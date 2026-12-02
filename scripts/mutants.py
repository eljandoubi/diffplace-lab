#!/usr/bin/env python3
"""Run hand-made code faults on an isolated copy of the repository."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FAULTS: list[tuple[str, str, str, str, str]] = [
    (
        "M01_hpwl_ignore_pin_dx",
        "src/diffplace/board.py",
        "px = xv[packed.pin_comp] + packed.pin_dx",
        "px = xv[packed.pin_comp]",
        "tests/test_board.py",
    ),
    (
        "M02_hpwl_ignore_pin_dy",
        "src/diffplace/board.py",
        "py = yv[packed.pin_comp] + packed.pin_dy",
        "py = yv[packed.pin_comp]",
        "tests/test_board.py",
    ),
    (
        "M03_hpwl_sum_only_x_span",
        "src/diffplace/board.py",
        "return float(np.sum(dx + dy))",
        "return float(np.sum(dx))",
        "tests/test_board.py",
    ),
    (
        "M04_net_degree_cap_off",
        "src/diffplace/board.py",
        "if 2 <= len(net) <= self.max_net_degree:",
        "if len(net) >= 2:",
        "tests/test_board.py",
    ),
    (
        "M05_overlap_drop_clearance",
        "src/diffplace/board.py",
        "wv = np.asarray(w, dtype=np.float64) + clearance",
        "wv = np.asarray(w, dtype=np.float64)",
        "tests/test_board.py",
    ),
    (
        "M06_overlap_double_count_diagonal",
        "src/diffplace/board.py",
        "total += float(np.sum(np.where(rows < cols, area, 0.0)))",
        "total += float(np.sum(np.where(rows <= cols, area, 0.0)))",
        "tests/test_board.py",
    ),
    (
        "M07_legality_ignore_fixed_motion",
        "src/diffplace/board.py",
        "fixed_moved <= tol",
        "True",
        "tests/test_board.py",
    ),
    (
        "M08_legality_ignore_keepouts",
        "src/diffplace/board.py",
        "and keepout_area <= tol",
        "and True",
        "tests/test_board.py",
    ),
    (
        "M09_decoupling_ignore_ic_pin_offset",
        "src/diffplace/board.py",
        "dist = np.hypot(xv[caps] - (xv[ics] + pin_dx), yv[caps] - (yv[ics] + pin_dy))",
        "dist = np.hypot(xv[caps] - xv[ics], yv[caps] - yv[ics])",
        "tests/test_board.py",
    ),
    (
        "M10_generator_wrong_board_area_formula",
        "src/diffplace/generator.py",
        "board_area = total_area / utilisation",
        "board_area = total_area * utilisation",
        "tests/test_generator.py",
    ),
    (
        "M11_generator_ignore_seed",
        "src/diffplace/generator.py",
        "rng = np.random.default_rng(seed)\n    small_board = n < 35",
        "rng = np.random.default_rng(0)\n    small_board = n < 35",
        "tests/test_generator.py",
    ),
    (
        "M12_shuffle_noop",
        "src/diffplace/generator.py",
        "perm = rng.permutation(len(stubs))",
        "perm = np.arange(len(stubs))",
        "tests/test_generator.py",
    ),
    (
        "M13_wa_wrong_neg_exponent_sign",
        "src/diffplace/wirelength.py",
        "w_neg = torch.exp(-diff_neg * inv_gamma)",
        "w_neg = torch.exp(diff_neg * inv_gamma)",
        "tests/test_wirelength.py",
    ),
    (
        "M14_wa_add_instead_of_subtract_min_branch",
        "src/diffplace/wirelength.py",
        "span = (p_max - p_min) + (num_pos / den_pos) - (num_neg / den_neg)",
        "span = (p_max - p_min) + (num_pos / den_pos) + (num_neg / den_neg)",
        "tests/test_wirelength.py",
    ),
    (
        "M15_wa_drop_extrema_base_span",
        "src/diffplace/wirelength.py",
        "span = (p_max - p_min) + (num_pos / den_pos) - (num_neg / den_neg)",
        "span = (num_pos / den_pos) - (num_neg / den_neg)",
        "tests/test_wirelength.py",
    ),
    (
        "M16_wa_omit_y_axis",
        "src/diffplace/wirelength.py",
        (
            "return _wa_1d(px, nets.pin_net, nets.num_nets, gamma) + _wa_1d(\n"
            "        py, nets.pin_net, nets.num_nets, gamma\n"
            "    )"
        ),
        "return _wa_1d(px, nets.pin_net, nets.num_nets, gamma)",
        "tests/test_wirelength.py",
    ),
    (
        "M17_wa_drop_mean_shift_precision",
        "src/diffplace/wirelength.py",
        "x_rel = x - x.detach().mean()",
        "x_rel = x",
        "tests/test_wirelength.py",
    ),
    (
        "M18_overlap_penalty_wrong_triu_diagonal",
        "src/diffplace/objectives.py",
        "pair_pen = torch.triu((px * py) / scale, diagonal=i0 + 1)",
        "pair_pen = torch.triu((px * py) / scale, diagonal=i0)",
        "tests/test_objectives.py",
    ),
    (
        "M19_overlap_area_wrong_triu_diagonal",
        "src/diffplace/objectives.py",
        "area_total = area_total + torch.triu(ox * oy, diagonal=i0 + 1).sum()",
        "area_total = area_total + torch.triu(ox * oy, diagonal=i0).sum()",
        "tests/test_objectives.py",
    ),
    (
        "M20_overlap_clamped_interior_zero_grad",
        "src/diffplace/objectives.py",
        "pair_pen = torch.triu((px * py) / scale, diagonal=i0 + 1)",
        (
            "pair_pen = torch.triu((torch.minimum(px, torch.minimum(wi, wj)) "
            "* torch.minimum(py, torch.minimum(hi, hj))) / scale, diagonal=i0 + 1)"
        ),
        "tests/test_objectives.py",
    ),
    (
        "M21_boundary_flip_sign",
        "src/diffplace/objectives.py",
        "vx = torch.relu(xmin - x) + torch.relu(x - xmax)",
        "vx = torch.relu(x - xmin) + torch.relu(xmax - x)",
        "tests/test_objectives.py",
    ),
    (
        "M22_keepout_flip_penetration_sign",
        "src/diffplace/objectives.py",
        "px = torch.relu(0.5 * (wi + kw) - torch.abs(xi - kx))",
        "px = torch.relu(torch.abs(xi - kx) - 0.5 * (wi + kw))",
        "tests/test_objectives.py",
    ),
    (
        "M23_decoupling_flip_excess_sign",
        "src/diffplace/objectives.py",
        "excess = torch.relu(dist - dec_dmax)",
        "excess = torch.relu(dec_dmax - dist)",
        "tests/test_objectives.py",
    ),
    (
        "M24_py_legaliser_drop_clearance",
        "src/diffplace/legaliser_py.py",
        "abs(cx - out_x[j]) < 0.5 * (wi + w[j]) + clearance + eps",
        "abs(cx - out_x[j]) < 0.5 * (wi + w[j])",
        "tests/test_legaliser_py.py",
    ),
    (
        "M25_py_legaliser_skip_keepouts",
        "src/diffplace/legaliser_py.py",
        "for kx, ky, kw, kh in ko_list:",
        "for kx, ky, kw, kh in []:",
        "tests/test_cpp_parity.py",
    ),
    (
        "M26_py_legaliser_smallest_first_order",
        "src/diffplace/legaliser_py.py",
        "movable.sort(key=lambda idx: (-float(w[idx] * h[idx]), idx))",
        "movable.sort(key=lambda idx: (float(w[idx] * h[idx]), idx))",
        "tests/test_cpp_parity.py",
    ),
    (
        "M27_quadratic_wrong_clique_weight",
        "src/diffplace/baselines.py",
        "weight = 1.0 / float(k - 1)",
        "weight = 1.0 / float(k + 1)",
        "tests/test_baselines.py",
    ),
    (
        "M28_quadratic_flip_pin_offset_rhs",
        "src/diffplace/baselines.py",
        "bx[mi] += weight * (x0[cj] + dxj - dxi)",
        "bx[mi] += weight * (x0[cj] - dxj + dxi)",
        "tests/test_baselines.py",
    ),
    (
        "M29_placer_ascent_on_wirelength",
        "src/diffplace/placer.py",
        "loss = wl + lam * pen_geom",
        "loss = -wl + lam * pen_geom",
        "tests/test_placer.py",
    ),
    (
        "M30_stats_average_of_ratios_defect",
        "src/diffplace/stats.py",
        "point_ratio = float(np.sum(a) / np.sum(b))",
        "point_ratio = float(np.mean(a / b))",
        "tests/test_stats.py",
    ),
    (
        "M31_stats_allow_degenerate_interval",
        "src/diffplace/stats.py",
        'if s_lo == s_hi:\n        return f"{s_lo}{suffix}"',
        'if False:\n        return f"{s_lo}{suffix}"',
        "tests/test_stats.py",
    ),
    (
        "M32_cpp_legaliser_drop_clearance",
        "cpp/diffplace_core.cpp",
        "if (std::abs(cx - out_x[j]) < 0.5 * (wi + w[j]) + clearance + eps &&",
        "if (std::abs(cx - out_x[j]) < 0.5 * (wi + w[j]) &&",
        "tests/test_cpp_parity.py",
    ),
    (
        "M33_cpp_sa_accept_only_uphill_shifts",
        "cpp/diffplace_core.cpp",
        (
            "if (d_e <= 0.0 || u01(rng) < std::exp(-d_e / temp)) {\n"
            "                grid.remove(ia, ox, oy, w[ia], h[ia]);"
        ),
        ("if (d_e > 0.0) {\n                grid.remove(ia, ox, oy, w[ia], h[ia]);"),
        "tests/test_sa.py",
    ),
    (
        "M34_cpp_sa_skip_net_span_y_axis",
        "cpp/diffplace_core.cpp",
        "return (xmax - xmin) + (ymax - ymin);",
        "return (xmax - xmin);",
        "tests/test_sa.py",
    ),
    (
        "M35_sa_accept_nan_budget",
        "src/diffplace/sa.py",
        "if not np.isfinite(budget_sec) or (budget_sec <= 0.0 and max_moves <= 0):",
        "if budget_sec <= 0.0 and max_moves <= 0:",
        "tests/test_sa_inputs.py",
    ),
    (
        "M36_sa_skip_pin_index_check",
        "src/diffplace/sa.py",
        "if not 0 <= rule.ic_pin < len(board.components[rule.ic_id].pins):",
        "if False:",
        "tests/test_sa_inputs.py",
    ),
    (
        "M37_sa_skip_decoupling_distance_check",
        "src/diffplace/sa.py",
        "if not np.isfinite(rule.d_max) or rule.d_max <= 0.0:",
        "if False:",
        "tests/test_sa_inputs.py",
    ),
    (
        "M38_s1_skip_legality_abort",
        "src/diffplace/studies.py",
        'if not leg["geometrically_legal"]:',
        "if False:",
        "tests/test_schema.py::test_s1_stops_when_a_method_returns_an_illegal_placement",
    ),
    (
        "M39_cpp_fixed_pair_drop_clearance",
        "cpp/diffplace_core.cpp",
        (
            "if (std::abs(x0[i] - x0[j]) <\n"
            "                    0.5 * (w[i] + w[j]) + clearance + eps &&"
        ),
        (
            "if (std::abs(x0[i] - x0[j]) <\n"
            "                    0.5 * (w[i] + w[j]) + eps &&"
        ),
        "tests/test_cpp_parity.py",
    ),
]


def _build_cpp(work_dir: Path) -> None:
    """Compile C++ shared library inside the temporary mutation workspace."""
    cxx = os.environ.get("CXX", "c++")
    subprocess.run(
        [
            cxx,
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(work_dir / "cpp" / "diffplace_core.cpp"),
            "-o",
            str(work_dir / "src" / "diffplace" / "_libdiffplace.so"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _run_pytest(work_dir: Path, target: str) -> subprocess.CompletedProcess[str]:
    """Execute pytest in the isolated workspace and retain its output."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(work_dir / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", target],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
    )


def _run_pytest_with_error_retry(
    work_dir: Path, target: str
) -> subprocess.CompletedProcess[str]:
    """Retry one infrastructure error once before reporting it."""
    result = _run_pytest(work_dir, target)
    if result.returncode not in (0, 1):
        result = _run_pytest(work_dir, target)
    return result


def _pytest_output(result: subprocess.CompletedProcess[str]) -> str:
    """Return combined pytest output with machine specific paths generalised."""
    text = f"{result.stdout}{result.stderr}"
    text = re.sub(r"(?:/private)?/var/folders/[\w/]+/T/", "/tmp/", text)
    return re.sub(r"pytest-of-\w+", "pytest-of-user", text)


def _failed_node(output: str) -> str:
    """Extract the first failing node from pytest output."""
    for line in output.splitlines():
        if line.startswith("FAILED "):
            return line.split(" - ", 1)[0]
    return "unknown (pytest output did not name a failed node)"


def main() -> None:
    """Evaluate all hand-made faults and write results/mutants.txt."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "mutants.txt",
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--failure-log",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "results"
        / "mutants_failures.log",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    for name, rel_path, old_str, _, _ in FAULTS:
        cnt = (repo_root / rel_path).read_text().count(old_str)
        if cnt != 1:
            raise RuntimeError(
                f"Fault {name} matched {cnt} times in {rel_path} (expected 1)."
            )
    if args.check_only:
        print(f"Verified {len(FAULTS)} unique fault anchors.")
        return

    caught = 0
    survived = 0
    errors = 0
    lines: list[str] = []
    failure_lines: list[str] = []

    with tempfile.TemporaryDirectory(prefix="diffplace_mut_") as tmp:
        work = Path(tmp)
        for sub in ("src", "tests", "cpp", "scripts"):
            shutil.copytree(repo_root / sub, work / sub)
        shutil.copy2(repo_root / "pyproject.toml", work / "pyproject.toml")
        shutil.copy2(repo_root / "Makefile", work / "Makefile")

        _build_cpp(work)
        control = _run_pytest_with_error_retry(work, "tests")
        if control.returncode != 0:
            raise RuntimeError(
                "Clean control test run failed in the mutation workspace.\n"
                + _pytest_output(control)
            )
        lines.append("CONTROL   clean full suite passed")
        clean_so = work / "_clean_lib.so"
        shutil.copy2(work / "src" / "diffplace" / "_libdiffplace.so", clean_so)

        for name, rel_path, old_str, new_str, target_test in FAULTS:
            fpath = work / rel_path
            orig = fpath.read_text()
            cnt = orig.count(old_str)
            if cnt != 1:
                raise RuntimeError(
                    f"Fault {name} matched {cnt} times in {rel_path} (expected 1)."
                )
            fpath.write_text(orig.replace(old_str, new_str, 1))
            is_cpp = rel_path.endswith(".cpp")
            try:
                if is_cpp:
                    _build_cpp(work)
                result = _run_pytest_with_error_retry(work, target_test)
                if result.returncode == 0:
                    result = _run_pytest_with_error_retry(work, "tests")
                if result.returncode == 1:
                    status = "CAUGHT"
                    caught += 1
                elif result.returncode == 0:
                    status = "SURVIVED"
                    survived += 1
                else:
                    status = "ERROR"
                    errors += 1
                output = _pytest_output(result)
                if status in ("CAUGHT", "ERROR"):
                    failure_lines.append(
                        f"=== {status} {name} ===\n"
                        f"exit_code={result.returncode}\n"
                        f"failing_node={_failed_node(output)}\n{output}"
                    )
                line = f"{status:8s}  {name}  ({rel_path})"
                print(line, flush=True)
                lines.append(line)
            finally:
                fpath.write_text(orig)
                if is_cpp:
                    shutil.copy2(
                        clean_so, work / "src" / "diffplace" / "_libdiffplace.so"
                    )

    summary = (
        f"Summary: {caught} caught, {survived} survived, {errors} errors "
        f"out of {len(FAULTS)} faults."
    )
    print(summary, flush=True)
    lines.append("")
    lines.append(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    args.failure_log.parent.mkdir(parents=True, exist_ok=True)
    args.failure_log.write_text("\n".join(failure_lines) + "\n")
    print(args.out)
    print(args.failure_log)


if __name__ == "__main__":
    main()
