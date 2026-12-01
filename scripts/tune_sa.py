#!/usr/bin/env python3
"""Tune simulated annealing hyperparameters on disjoint validation boards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from diffplace.studies import tune_sa_on_validation


def main() -> None:
    """Run validation grid search and save results/sa_tuning.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "sa_tuning.json",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res = tune_sa_on_validation()
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
