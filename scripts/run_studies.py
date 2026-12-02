#!/usr/bin/env python3
"""Run placement studies S1 to S5 and write JSON outputs into results/."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch

from diffplace.sa import SAParams
from diffplace.studies import (
    run_study_s1,
    run_study_s1b,
    run_study_s2,
    run_study_s3,
    run_study_s4,
    run_study_s4b,
    run_study_s5,
)


def _machine_results_dir() -> Path:
    """Return a machine-specific untracked output directory."""
    root = Path(__file__).resolve().parents[1]
    machine = f"{platform.system()}-{platform.machine()}".lower().replace("/", "_")
    return root / "results" / "runs" / machine


def _load_sa_params(results_dir: Path, tuning_path: Path | None = None) -> SAParams:
    """Load tuned SA parameters from an explicit path or the tracked tuning file."""
    p = tuning_path if tuning_path is not None else results_dir / "sa_tuning.json"
    if not p.exists() and tuning_path is None:
        p = Path(__file__).resolve().parents[1] / "results" / "sa_tuning.json"
    if not p.exists():
        return SAParams()
    data = json.loads(p.read_text())
    bp = data["best_params"]
    return SAParams(
        c_t0=float(bp["c_t0"]),
        r_cool=float(bp["r_cool"]),
        p_swap=float(bp["p_swap"]),
        s_scale=float(bp["s_scale"]),
        dec_weight=float(bp.get("dec_weight", 4.0)),
    )


def _write_json(path: Path, obj: object) -> None:
    """Write formatted JSON outside the tracked headline directory."""
    tracked_dir = (Path(__file__).resolve().parents[1] / "results").resolve()
    if path.parent.resolve() == tracked_dir:
        raise ValueError("run_studies.py cannot overwrite tracked headline results")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
    print(path)


def main() -> None:
    """Parse CLI arguments and run selected placement studies."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=[
            "s1",
            "s1b",
            "s2",
            "s3",
            "s4",
            "s4b",
            "s5",
            "cpu_ablations",
            "all",
        ],
        default="all",
    )
    parser.add_argument(
        "--s1-sizes",
        type=str,
        default="50,100,200,400,800,1600,3200",
    )
    parser.add_argument(
        "--s1b-sizes",
        type=str,
        default="50,100,200,400,800,1600",
    )
    parser.add_argument(
        "--s2-sizes",
        type=str,
        default="50,100,200,400,800,1600,3200,6400",
    )
    parser.add_argument("--s2-iters", type=int, default=80)
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_machine_results_dir(),
    )
    parser.add_argument(
        "--sa-params",
        type=Path,
        default=None,
        help="Path to tuned SA parameters; the tracked file is used by default.",
    )
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    s1_sizes = [int(s) for s in args.s1_sizes.split(",") if s.strip()]
    s1b_sizes = [int(s) for s in args.s1b_sizes.split(",") if s.strip()]
    s2_sizes = [int(s) for s in args.s2_sizes.split(",") if s.strip()]
    res_dir: Path = args.results_dir

    if args.only in ("s3", "cpu_ablations", "all"):
        _write_json(res_dir / "s3_ablations.json", run_study_s3(n=400, seeds=seeds))

    if args.only in ("s4", "cpu_ablations", "all"):
        _write_json(res_dir / "s4_constraints.json", run_study_s4(n=400, seeds=seeds))

    if args.only in ("s4b", "cpu_ablations", "all"):
        _write_json(
            res_dir / "s4b_decoupling_repair.json",
            run_study_s4b(n=400, seeds=seeds),
        )

    if args.only in ("s5", "cpu_ablations", "all"):
        _write_json(res_dir / "s5_structure.json", run_study_s5(n=400, seeds=seeds))

    if args.only in ("s1", "all"):
        sa_params = _load_sa_params(res_dir, args.sa_params)
        s1_out, layout_out = run_study_s1(
            sizes=s1_sizes,
            utilisations=[0.35, 0.60],
            seeds=seeds,
            sa_params=sa_params,
        )
        _write_json(res_dir / "s1_equal_time.json", s1_out)
        if layout_out is not None:
            _write_json(res_dir / "layout_n100.json", layout_out)

    if args.only in ("s1b", "cpu_ablations", "all"):
        _write_json(
            res_dir / "s1b_quadratic_equal_time.json",
            run_study_s1b(
                sizes=s1b_sizes,
                utilisations=[0.35, 0.60],
                seeds=seeds,
                sa_params=_load_sa_params(res_dir, args.sa_params),
            ),
        )

    if args.only in ("s2", "all"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is required for study S2.")
        s2_out = run_study_s2(
            sizes=s2_sizes,
            seeds=seeds,
            utilisation=0.35,
            fixed_iters=args.s2_iters,
            gpu_device="cuda",
        )
        _write_json(res_dir / "s2_gpu_scaling.json", s2_out)


if __name__ == "__main__":
    main()
