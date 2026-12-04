from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal
import numpy as np
import pandas as pd

from .data import DECKS, DECK_TO_IDX


@dataclass(frozen=True)
class IGTModelConfig:
    phi: float = 0.1
    loss_aversion: float = 0.0
    utility_alpha: float = 1.0
    consistency_c: float = 0.0
    shard_size: int = 5
    repetition_threshold: int = 5
    epsilon: float = 1e-12

    def validate(self) -> None:
        if not 0 <= self.phi <= 1:
            raise ValueError("phi must be in [0, 1].")
        if self.loss_aversion < 0:
            raise ValueError("loss_aversion must be >= 0.")
        if not 0 < self.utility_alpha <= 1:
            raise ValueError("utility_alpha must be in (0, 1].")
        if self.shard_size < 1:
            raise ValueError("shard_size must be >= 1.")
        if self.repetition_threshold < 2:
            raise ValueError("repetition_threshold must be >= 2.")


def prospect_utility(win: float, loss: float, alpha: float, lam: float) -> float:
    """
    Paper-style prospect utility using net outcome x = win - |loss|.

    PU(x) = x^alpha                         for x >= 0
          = -lambda * |x|^alpha             for x < 0
    """
    x = float(win) - abs(float(loss))
    if x >= 0:
        return float(x ** alpha)
    return float(-lam * (abs(x) ** alpha))


def trial_sensitivity(trial: int, c: float) -> float:
    # Avoid a zero base if a caller supplies trial 0.
    t = max(int(trial), 1)
    return float((t / 10.0) ** c)


def softmax(values: np.ndarray) -> np.ndarray:
    z = np.asarray(values, dtype=float)
    z = z - np.max(z)
    exp = np.exp(z)
    denom = exp.sum()
    if denom <= 0 or not np.isfinite(denom):
        return np.full_like(exp, 1.0 / len(exp), dtype=float)
    return exp / denom


def _is_faulty_shard(decks: list[str], threshold: int) -> bool:
    """
    A shard is faulty if it contains threshold consecutive selections
    of the same deck. With shard_size=threshold=5 this matches the paper rule.
    """
    run = 0
    prev = None
    for deck in decks:
        if deck == prev:
            run += 1
        else:
            prev = deck
            run = 1
        if run >= threshold:
            return True
    return False


def _update_expectancy(
    e: np.ndarray,
    selected_idx: int,
    utility: float,
    phi: float,
) -> np.ndarray:
    """
    DRI-style update:
      e_j(t) = phi * e_j(t-1) + delta_j(t) * utility(t)
    """
    new_e = phi * e
    new_e[selected_idx] += utility
    return new_e


def run_participant_model(
    participant_df: pd.DataFrame,
    config: IGTModelConfig | None = None,
    mode: Literal["baseline", "sharded", "unlearned"] = "unlearned",
) -> pd.DataFrame:
    """
    Run the model on one participant.

    baseline:
        continuous update across all trials

    sharded:
        keeps shard boundaries but performs no selective forgetting

    unlearned:
        if a shard is identified as faulty, its learning influence is removed:
        the expectancy state is restored to the last stable pre-shard state.
        Probabilities for trials inside the shard are still recorded so sequence-
        aware evaluation can inspect what the model predicted before correction.
    """
    config = config or IGTModelConfig()
    config.validate()

    g = participant_df.sort_values("trial").reset_index(drop=True)
    if g.empty:
        return pd.DataFrame()

    e = np.zeros(4, dtype=float)
    rows = []

    if mode == "baseline":
        shards = [(0, g)]
    else:
        shards = list(g.groupby((np.arange(len(g)) // config.shard_size), sort=False))

    for shard_id, shard in shards:
        stable_e = e.copy()
        shard_rows = []
        shard_decks = shard["deck"].tolist()
        faulty = mode == "unlearned" and _is_faulty_shard(
            shard_decks, config.repetition_threshold
        )

        # We process predictions in chronological order.
        for _, r in shard.iterrows():
            trial = int(r["trial"])
            selected = str(r["deck"])
            selected_idx = DECK_TO_IDX[selected]

            theta = trial_sensitivity(trial, config.consistency_c)

            # Prediction before observing current reward/update.
            probs_pre = softmax(theta * e)

            utility = prospect_utility(
                r["win"],
                r["loss"],
                config.utility_alpha,
                config.loss_aversion,
            )

            e = _update_expectancy(e, selected_idx, utility, config.phi)
            probs_post = softmax(theta * e)

            shard_rows.append(
                {
                    "participant": str(r["participant"]),
                    "trial": trial,
                    "shard": int(shard_id) + 1,
                    "deck": selected,
                    "win": float(r["win"]),
                    "loss": float(r["loss"]),
                    "utility": utility,
                    "faulty_shard": bool(faulty),
                    **{f"e_{d}": float(e[i]) for i, d in enumerate(DECKS)},
                    **{f"p_pre_{d}": float(probs_pre[i]) for i, d in enumerate(DECKS)},
                    **{f"p_{d}": float(probs_post[i]) for i, d in enumerate(DECKS)},
                }
            )

        if faulty:
            # Selective forgetting: do not allow this shard to affect future state.
            e = stable_e.copy()

        rows.extend(shard_rows)

    return pd.DataFrame(rows)


def run_dataset_model(
    df: pd.DataFrame,
    config: IGTModelConfig | None = None,
    mode: Literal["baseline", "sharded", "unlearned"] = "unlearned",
) -> pd.DataFrame:
    config = config or IGTModelConfig()
    outputs = []
    for _, g in df.groupby("participant", sort=False):
        outputs.append(run_participant_model(g, config=config, mode=mode))
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()
