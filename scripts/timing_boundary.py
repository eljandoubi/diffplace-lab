"""Measure the wall-clock the Python wrappers add outside the inner method clocks."""

import argparse
import json
import os
import time
from pathlib import Path

from diffplace.generator import make_board
from diffplace.placer import run_gradient_placer
from diffplace.sa import run_simulated_annealing
from diffplace.studies import machine_metadata


def measure(n: int, seed: int) -> dict:
    """Run the gradient placer, then the annealer with the same inner budget."""
    board = make_board(seed=seed, n=n, utilisation=0.35)
    start = time.perf_counter()
    grad = run_gradient_placer(board, seed=seed + 1000, device="cpu")
    grad_outer = time.perf_counter() - start
    fresh = make_board(seed=seed, n=n, utilisation=0.35)
    start = time.perf_counter()
    sa = run_simulated_annealing(
        fresh, seed=seed + 2000, budget_sec=float(grad["elapsed_sec"])
    )
    sa_outer = time.perf_counter() - start
    return {
        "n": n,
        "seed": seed,
        "gradient_inner_sec": float(grad["elapsed_sec"]),
        "gradient_outer_sec": grad_outer,
        "sa_inner_sec": float(sa["elapsed_sec"]),
        "sa_outer_sec": sa_outer,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[400, 3200])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [measure(n, args.seed) for n in args.sizes]
    payload = {
        "study": "timing_boundary",
        "meta": machine_metadata(include_cuda=False),
        "load_average_at_end": list(os.getloadavg()),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
