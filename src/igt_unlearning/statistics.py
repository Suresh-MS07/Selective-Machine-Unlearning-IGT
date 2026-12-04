from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def paired_cohens_d(before, after) -> float:
    """
    Cohen's dz for paired observations, computed on difference = before - after.
    Positive d means the 'after' values are lower on average.
    """
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    diff = before - after
    if len(diff) < 2:
        return float("nan")
    sd = diff.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(diff.mean() / sd)


def bootstrap_mean_difference_ci(
    before,
    after,
    n_boot: int = 5000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    if len(before) != len(after):
        raise ValueError("Paired arrays must have equal length.")
    if len(before) == 0:
        return float("nan"), float("nan")

    diff = before - after
    rng = np.random.default_rng(seed)
    n = len(diff)
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        samples[i] = rng.choice(diff, size=n, replace=True).mean()

    alpha = 1 - confidence
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_comparison_table(
    participant_metrics: pd.DataFrame,
    metric_columns: list[str],
    baseline_mode: str = "baseline",
    compare_mode: str = "unlearned",
) -> pd.DataFrame:
    rows = []
    for metric in metric_columns:
        pivot = participant_metrics.pivot(
            index="participant", columns="mode", values=metric
        ).dropna(subset=[baseline_mode, compare_mode])

        before = pivot[baseline_mode].to_numpy(float)
        after = pivot[compare_mode].to_numpy(float)

        if len(before) >= 2:
            t_stat, p_value = stats.ttest_rel(before, after, nan_policy="omit")
        else:
            t_stat, p_value = np.nan, np.nan

        ci_low, ci_high = bootstrap_mean_difference_ci(before, after)

        rows.append(
            {
                "metric": metric,
                "n": len(before),
                f"{baseline_mode}_mean": float(np.mean(before)) if len(before) else np.nan,
                f"{compare_mode}_mean": float(np.mean(after)) if len(after) else np.nan,
                "mean_difference_before_minus_after": float(np.mean(before - after)) if len(before) else np.nan,
                "paired_t": float(t_stat),
                "p_value": float(p_value),
                "cohens_dz": paired_cohens_d(before, after),
                "bootstrap_ci95_low": ci_low,
                "bootstrap_ci95_high": ci_high,
            }
        )
    return pd.DataFrame(rows)
