from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from .data import DECKS, DECK_TO_IDX

EPS = 1e-12


def _normalise_prob_rows(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.clip(x, eps, None)
    return x / x.sum(axis=1, keepdims=True)


def msd(observed: np.ndarray, simulated: np.ndarray) -> float:
    """
    Mean Squared Deviation across trial x deck probability matrices.
    Equivalent to mean((observed - simulated)^2).
    """
    p = np.asarray(observed, dtype=float)
    q = np.asarray(simulated, dtype=float)
    if p.shape != q.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {q.shape}")
    return float(np.mean((p - q) ** 2))


def kl_divergence(observed: np.ndarray, simulated: np.ndarray, eps: float = EPS) -> float:
    p = _normalise_prob_rows(observed, eps)
    q = _normalise_prob_rows(simulated, eps)
    return float(np.mean(np.sum(p * np.log(p / q), axis=1)))


def negative_log_likelihood(
    choices: list[str],
    predicted_probs: np.ndarray,
    eps: float = EPS,
) -> float:
    probs = _normalise_prob_rows(predicted_probs, eps)
    if len(choices) != len(probs):
        raise ValueError("choices and predicted_probs must have equal length.")
    idx = np.array([DECK_TO_IDX[str(d)] for d in choices], dtype=int)
    chosen_p = probs[np.arange(len(idx)), idx]
    return float(-np.mean(np.log(np.clip(chosen_p, eps, 1.0))))


def brier_score(
    choices: list[str],
    predicted_probs: np.ndarray,
) -> float:
    probs = _normalise_prob_rows(predicted_probs)
    y = np.zeros_like(probs)
    idx = np.array([DECK_TO_IDX[str(d)] for d in choices], dtype=int)
    y[np.arange(len(idx)), idx] = 1.0
    return float(np.mean(np.sum((probs - y) ** 2, axis=1)))


def transition_matrix(
    choices: list[str],
    smoothing: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return row-normalised 4x4 transition matrix and row transition counts.

    Rows are previous deck; columns are next deck.
    Smoothing prevents undefined rows while preserving count weights separately.
    """
    counts = np.zeros((4, 4), dtype=float)
    for a, b in zip(choices[:-1], choices[1:]):
        counts[DECK_TO_IDX[str(a)], DECK_TO_IDX[str(b)]] += 1.0

    row_weights = counts.sum(axis=1)
    smooth_counts = counts + smoothing
    probs = smooth_counts / smooth_counts.sum(axis=1, keepdims=True)
    return probs, row_weights


def simulated_transition_matrix_from_probabilities(
    observed_choices: list[str],
    predicted_probs: np.ndarray,
    smoothing: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build an expected transition matrix using the observed previous state
    and the model's distribution for the next trial.

    For transition t-1 -> t, probability mass predicted at t is assigned
    to the row corresponding to the actual state at t-1.
    """
    probs = _normalise_prob_rows(predicted_probs)
    counts = np.zeros((4, 4), dtype=float)
    if len(observed_choices) != len(probs):
        raise ValueError("Observed choices and predicted probabilities must align.")

    for t in range(1, len(observed_choices)):
        prev_idx = DECK_TO_IDX[str(observed_choices[t - 1])]
        counts[prev_idx] += probs[t]

    row_weights = counts.sum(axis=1)
    smooth_counts = counts + smoothing
    tm = smooth_counts / smooth_counts.sum(axis=1, keepdims=True)
    return tm, row_weights


def _weighted_row_average(values: np.ndarray, row_weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    w = np.asarray(row_weights, dtype=float)
    if w.sum() <= 0:
        return float(np.mean(values))
    return float(np.average(values, weights=w))


def transition_bhattacharyya_distance(
    observed_tm: np.ndarray,
    simulated_tm: np.ndarray,
    row_weights: np.ndarray | None = None,
    eps: float = EPS,
) -> float:
    p = _normalise_prob_rows(observed_tm, eps)
    q = _normalise_prob_rows(simulated_tm, eps)
    bc = np.sum(np.sqrt(p * q), axis=1)
    dist = -np.log(np.clip(bc, eps, 1.0))
    if row_weights is None:
        row_weights = np.ones(len(dist))
    return _weighted_row_average(dist, row_weights)


def transition_hellinger_distance(
    observed_tm: np.ndarray,
    simulated_tm: np.ndarray,
    row_weights: np.ndarray | None = None,
) -> float:
    p = _normalise_prob_rows(observed_tm)
    q = _normalise_prob_rows(simulated_tm)
    dist = np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2, axis=1))
    if row_weights is None:
        row_weights = np.ones(len(dist))
    return _weighted_row_average(dist, row_weights)


def transition_js_divergence(
    observed_tm: np.ndarray,
    simulated_tm: np.ndarray,
    row_weights: np.ndarray | None = None,
) -> float:
    p = _normalise_prob_rows(observed_tm)
    q = _normalise_prob_rows(simulated_tm)
    # scipy returns sqrt(JSD) by default; square to return divergence.
    row_jsd = np.array([jensenshannon(p[i], q[i], base=np.e) ** 2 for i in range(4)])
    if row_weights is None:
        row_weights = np.ones(len(row_jsd))
    return _weighted_row_average(row_jsd, row_weights)


def aggregate_model_trial_probabilities(model_df: pd.DataFrame, use_pre: bool = True) -> pd.DataFrame:
    prefix = "p_pre_" if use_pre else "p_"
    cols = [f"{prefix}{d}" for d in DECKS]
    agg = model_df.groupby("trial", as_index=False)[cols].mean()
    return agg.rename(columns={f"{prefix}{d}": f"p_{d}" for d in DECKS})
