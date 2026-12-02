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


def paired_gain_ratio_ci(
    structured_random: Sequence[float],
    structured_placer: Sequence[float],
    shuffled_random: Sequence[float],
    shuffled_placer: Sequence[float],
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap aggregate gain and its ratio with joint board resampling."""
    arrays = [
        np.asarray(values, dtype=np.float64)
        for values in (
            structured_random,
            structured_placer,
            shuffled_random,
            shuffled_placer,
        )
    ]
    if any(values.ndim != 1 for values in arrays):
        raise ValueError("All gain inputs must be 1D sequences.")
    lengths = {len(values) for values in arrays}
    if len(lengths) != 1 or lengths == {0}:
        raise ValueError("All gain inputs must be non-empty and have equal length.")
    str_rand, str_placer, shuf_rand, shuf_placer = arrays
    if np.any(str_rand <= 0.0) or np.any(shuf_rand <= 0.0):
        raise ValueError("Random-placement HPWL values must be positive.")

    def gains(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        str_gain = 1.0 - np.sum(str_placer[indices], axis=-1) / np.sum(
            str_rand[indices], axis=-1
        )
        shuf_gain = 1.0 - np.sum(shuf_placer[indices], axis=-1) / np.sum(
            shuf_rand[indices], axis=-1
        )
        return str_gain, shuf_gain

    all_idx = np.arange(len(str_rand), dtype=np.int64)
    point_str, point_shuf = gains(all_idx)
    if point_str <= 0.0:
        raise ValueError("Structured aggregate gain must be positive.")
    point_ratio = float(point_shuf / point_str)
    if len(str_rand) == 1:
        return {
            "structured_gain": float(point_str),
            "structured_gain_lo": float(point_str),
            "structured_gain_hi": float(point_str),
            "shuffled_gain": float(point_shuf),
            "shuffled_gain_lo": float(point_shuf),
            "shuffled_gain_hi": float(point_shuf),
            "ratio": point_ratio,
            "ratio_lo": point_ratio,
            "ratio_hi": point_ratio,
        }

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(str_rand), size=(n_boot, len(str_rand)))
    boot_str, boot_shuf = gains(indices)
    if np.any(boot_str <= 0.0):
        raise ValueError("A structured bootstrap resample has non-positive gain.")
    boot_ratio = boot_shuf / boot_str
    lo_q = 100.0 * (0.5 * alpha)
    hi_q = 100.0 * (1.0 - 0.5 * alpha)
    return {
        "structured_gain": float(point_str),
        "structured_gain_lo": float(np.percentile(boot_str, lo_q)),
        "structured_gain_hi": float(np.percentile(boot_str, hi_q)),
        "shuffled_gain": float(point_shuf),
        "shuffled_gain_lo": float(np.percentile(boot_shuf, lo_q)),
        "shuffled_gain_hi": float(np.percentile(boot_shuf, hi_q)),
        "ratio": point_ratio,
        "ratio_lo": float(np.percentile(boot_ratio, lo_q)),
        "ratio_hi": float(np.percentile(boot_ratio, hi_q)),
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
