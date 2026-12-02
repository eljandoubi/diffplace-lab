"""Hand-case tests for paired ratio bootstrap intervals and summary statistics."""

import pytest

from diffplace.stats import (
    format_interval,
    mean_ci,
    paired_gain_ratio_ci,
    paired_ratio_ci,
)


def test_paired_ratio_ci_hand_cases() -> None:
    # Constant proportional pairs a_i = 0.8 * b_i give 0.8 on every resample.
    den = [100.0, 200.0, 300.0, 400.0, 500.0]
    num = [80.0, 160.0, 240.0, 320.0, 400.0]
    res = paired_ratio_ci(num, den, n_boot=2000, seed=12)
    assert res["ratio"] == pytest.approx(0.8, abs=1e-12)
    assert res["ratio_lo"] == pytest.approx(0.8, abs=1e-12)
    assert res["ratio_hi"] == pytest.approx(0.8, abs=1e-12)
    assert res["pct_change"] == pytest.approx(-20.0, abs=1e-12)

    # Two-point case: sum ratio = 240/300 = 0.80, resamples in {0.75, 0.80, 0.90}.
    r2 = paired_ratio_ci([90.0, 150.0], [100.0, 200.0], n_boot=5000, seed=5)
    assert r2["ratio"] == pytest.approx(0.80, abs=1e-12)
    assert r2["ratio_lo"] == pytest.approx(0.75, abs=1e-12)
    assert r2["ratio_hi"] == pytest.approx(0.90, abs=1e-12)


def test_paired_gain_ratio_hand_case_uses_one_aggregate_estimand() -> None:
    result = paired_gain_ratio_ci(
        [100.0, 200.0],
        [20.0, 100.0],
        [80.0, 220.0],
        [40.0, 140.0],
        n_boot=100,
        seed=4,
    )
    assert result["structured_gain"] == pytest.approx(0.6, abs=1e-12)
    assert result["shuffled_gain"] == pytest.approx(0.4, abs=1e-12)
    assert result["ratio"] == pytest.approx(2.0 / 3.0, abs=1e-12)


def test_mean_ci_and_interval_formatting() -> None:
    s = mean_ci([10.0, 20.0], n_boot=4000, seed=3)
    assert s["mean"] == pytest.approx(15.0, abs=1e-12)
    assert s["lo"] == pytest.approx(10.0, abs=1e-12)
    assert s["hi"] == pytest.approx(20.0, abs=1e-12)

    # Equal rounded endpoints collapse to a single number rather than [x, x].
    assert format_interval(1.234, 1.234, decimals=1, suffix="%") == "1.2%"
    assert format_interval(-8.4, -3.2, decimals=1, suffix="%") == "[-8.4, -3.2]%"
