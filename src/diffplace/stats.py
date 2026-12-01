"""Paired bootstrap ratio confidence intervals and summary statistics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def paired_ratio_ci(
    num: Sequence[float],
    den: Sequence[float],
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute paired ratio sum(num)/sum(den) and relative change with bootstrap CI."""
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("num and den must be non-empty 1D sequences of equal length.")
    if np.any(b <= 0.0):
        raise ValueError("Denominator entries in paired_ratio_ci must be positive.")

    m = len(a)
    point_ratio = float(np.sum(a) / np.sum(b))
    if m == 1:
        pct = 100.0 * (point_ratio - 1.0)
        return {
            "ratio": point_ratio,
            "ratio_lo": point_ratio,
            "ratio_hi": point_ratio,
            "pct_change": pct,
            "pct_lo": pct,
            "pct_hi": pct,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot_num = np.sum(a[idx], axis=1)
    boot_den = np.sum(b[idx], axis=1)
    boot_ratios = boot_num / boot_den

    lo_q = 100.0 * (0.5 * alpha)
    hi_q = 100.0 * (1.0 - 0.5 * alpha)
    r_lo = float(np.percentile(boot_ratios, lo_q))
    r_hi = float(np.percentile(boot_ratios, hi_q))
    return {
        "ratio": point_ratio,
        "ratio_lo": r_lo,
        "ratio_hi": r_hi,
        "pct_change": 100.0 * (point_ratio - 1.0),
        "pct_lo": 100.0 * (r_lo - 1.0),
        "pct_hi": 100.0 * (r_hi - 1.0),
    }


def mean_ci(
    vals: Sequence[float],
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute sample mean, standard deviation, and percentile bootstrap 95% CI."""
    v = np.asarray(vals, dtype=np.float64)
    if v.ndim != 1 or len(v) == 0:
        raise ValueError("vals must be a non-empty 1D sequence.")
    m = len(v)
    mu = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if m > 1 else 0.0
    if m == 1:
        return {
            "mean": mu,
            "std": 0.0,
            "lo": mu,
            "hi": mu,
            "min": mu,
            "max": mu,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot_means = np.mean(v[idx], axis=1)
    lo_q = 100.0 * (0.5 * alpha)
    hi_q = 100.0 * (1.0 - 0.5 * alpha)
    return {
        "mean": mu,
        "std": sd,
        "lo": float(np.percentile(boot_means, lo_q)),
        "hi": float(np.percentile(boot_means, hi_q)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
    }


def format_interval(lo: float, hi: float, decimals: int = 1, suffix: str = "") -> str:
    """Format an interval without emitting degenerate equal-endpoint ranges."""
    s_lo = f"{lo:.{decimals}f}"
    s_hi = f"{hi:.{decimals}f}"
    if s_lo == s_hi:
        return f"{s_lo}{suffix}"
    return f"[{s_lo}, {s_hi}]{suffix}"
