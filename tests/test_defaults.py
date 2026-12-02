"""Regression checks for the reviewed default placement behavior."""

import platform

import numpy as np
import pytest

from diffplace._cpp import legalise_cpp
from diffplace.generator import make_board
from diffplace.legaliser_py import legalise_python
from diffplace.placer import run_gradient_placer
from diffplace.sa import run_simulated_annealing

reference_platform_only = pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="reference values were recorded on macOS arm64",
)


def test_defaults_keep_their_structure_on_every_platform() -> None:
    """Float32 optimisation and libstdc++ random draws differ across platforms."""
    board = make_board(seed=11, n=24, utilisation=0.35)

    gradient = run_gradient_placer(board, seed=1011)
    assert gradient["iters_run"] == 260
    assert gradient["hpwl"] == pytest.approx(642.99, rel=0.05)

    anneal = run_simulated_annealing(board, seed=2011, budget_sec=0.0, max_moves=5000)
    assert anneal["total_moves"] == 5000

    rng = np.random.default_rng(9011)
    target_x = rng.uniform(0.0, board.width, len(board.components))
    target_y = rng.uniform(0.0, board.height, len(board.components))
    py_x, py_y, py_ok = legalise_python(board, target_x, target_y)
    cpp_x, cpp_y, cpp_ok = legalise_cpp(board, target_x, target_y)
    assert py_ok and cpp_ok
    np.testing.assert_allclose(cpp_x, py_x, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(cpp_y, py_y, rtol=0.0, atol=1e-9)


@reference_platform_only
def test_committed_defaults_keep_reviewed_tiny_instance_outputs() -> None:
    """Lock valid-input defaults so opt-in additions do not alter their outputs."""
    board = make_board(seed=11, n=24, utilisation=0.35)

    gradient = run_gradient_placer(board, seed=1011)
    assert gradient["iters_run"] == 260
    assert gradient["hpwl"] == pytest.approx(642.9918501856271, abs=1e-9)
    assert np.sum(gradient["x"]) == pytest.approx(334.45930325768904, abs=1e-9)
    assert np.sum(gradient["y"]) == pytest.approx(177.28312220279196, abs=1e-9)

    anneal = run_simulated_annealing(board, seed=2011, budget_sec=0.0, max_moves=5000)
    assert anneal["total_moves"] == 5000
    assert anneal["best_hpwl"] == pytest.approx(636.0990120665613, abs=1e-9)
    assert np.sum(anneal["x"]) == pytest.approx(210.4952016553711, abs=1e-9)
    assert np.sum(anneal["y"]) == pytest.approx(225.68858192552685, abs=1e-9)

    rng = np.random.default_rng(9011)
    target_x = rng.uniform(0.0, board.width, len(board.components))
    target_y = rng.uniform(0.0, board.height, len(board.components))
    py_x, py_y, py_ok = legalise_python(board, target_x, target_y)
    cpp_x, cpp_y, cpp_ok = legalise_cpp(board, target_x, target_y)

    assert py_ok and cpp_ok
    assert np.sum(py_x) == pytest.approx(248.71563986530933, abs=1e-9)
    assert np.sum(py_y) == pytest.approx(229.41247656457074, abs=1e-9)
    np.testing.assert_allclose(cpp_x, py_x, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(cpp_y, py_y, rtol=0.0, atol=1e-9)
