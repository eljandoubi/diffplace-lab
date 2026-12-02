"""Input checks of the annealer wrapper for calls that could hang or crash."""

from dataclasses import replace

import pytest

from diffplace.generator import make_board
from diffplace.sa import run_simulated_annealing


def test_annealer_rejects_a_call_without_a_stopping_rule() -> None:
    board = make_board(seed=15, n=40, utilisation=0.35)
    with pytest.raises(ValueError, match="budget_sec"):
        run_simulated_annealing(board, seed=1, budget_sec=0.0)
    with pytest.raises(ValueError, match="budget_sec"):
        run_simulated_annealing(board, seed=1, budget_sec=float("nan"), max_moves=10)


def test_annealer_rejects_decoupling_rules_that_leave_the_board() -> None:
    board = make_board(seed=15, n=40, utilisation=0.35)
    assert board.decoupling
    rule = board.decoupling[0]
    broken = (
        replace(rule, cap_id=-1),
        replace(rule, ic_id=len(board.components)),
        replace(rule, ic_pin=999),
        replace(rule, d_max=float("nan")),
    )
    for bad_rule in broken:
        board.decoupling[0] = bad_rule
        with pytest.raises(ValueError, match="decoupling"):
            run_simulated_annealing(board, seed=1, budget_sec=0.0, max_moves=10)
    board.decoupling[0] = rule
    ok = run_simulated_annealing(board, seed=1, budget_sec=0.0, max_moves=10)
    assert ok["legal_ok"] is True


def test_native_annealer_refuses_a_capacitor_outside_the_board(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("diffplace.sa._validate_decoupling", lambda board: None)
    board = make_board(seed=15, n=40, utilisation=0.35)
    board.decoupling[0] = replace(board.decoupling[0], cap_id=-1)
    result = run_simulated_annealing(board, seed=1, budget_sec=0.0, max_moves=10)
    assert result["legal_ok"] is False
    assert result["total_moves"] == 0
    assert not result["x"].any()
