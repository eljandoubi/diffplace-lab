"""Differentiable circuit board placement and classical baselines."""

from diffplace._cpp import legalise_cpp
from diffplace.baselines import run_quadratic_placement, run_random_placement
from diffplace.board import (
    Board,
    Component,
    DecouplingRule,
    KeepOut,
    board_from_dict,
    board_to_dict,
    check_legality,
    compute_hpwl,
    load_board,
    save_board,
)
from diffplace.generator import make_board, shuffle_connectivity
from diffplace.legaliser_py import legalise_python
from diffplace.placer import PlacerConfig, run_gradient_placer
from diffplace.sa import SAParams, run_simulated_annealing
from diffplace.stats import format_interval, mean_ci, paired_ratio_ci

__version__ = "0.1.0"

__all__ = [
    "Board",
    "Component",
    "DecouplingRule",
    "KeepOut",
    "PlacerConfig",
    "SAParams",
    "__version__",
    "board_from_dict",
    "board_to_dict",
    "check_legality",
    "compute_hpwl",
    "format_interval",
    "legalise_cpp",
    "legalise_python",
    "load_board",
    "make_board",
    "mean_ci",
    "paired_ratio_ci",
    "run_gradient_placer",
    "run_quadratic_placement",
    "run_random_placement",
    "run_simulated_annealing",
    "save_board",
    "shuffle_connectivity",
]
