"""Participant-wise repeated simulation evaluation for the IGT model.

Kept separate from ``experiment.py`` as requested by the project mentor.
For each participant the model is simulated up to the largest checkpoint; the
first 20/40/60/80/100 draws form cumulative simulation means. Experimental and
simulation means are then compared using MSD and complementary metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd

from .data import DECKS, DECK_TO_IDX, load_igt_csv, validate_equal_trial_counts
from .metrics import (
    brier_score, kl_divergence, msd, negative_log_likelihood,
    transition_bhattacharyya_distance, transition_hellinger_distance,
    transition_js_divergence, transition_matrix,
)
from .model import IGTModelConfig, run_participant_model
from .statistics import paired_comparison_table

SimulationMode = Literal["baseline", "sharded", "unlearned"]
SUMMARY_METRICS = (
    "msd", "kl", "mean_nll", "mean_brier",
    "transition_bhattacharyya", "transition_jsd", "transition_hellinger",
)
PARTICIPANT_METRICS = (
    "msd", "kl", "nll", "brier",
    "transition_bhattacharyya", "transition_jsd", "transition_hellinger",
)


@dataclass(frozen=True)
class RepeatedSimulationConfig:
    checkpoints: tuple[int, ...] = (20, 40, 60, 80, 100)
    seed: int = 20260905
    modes: tuple[SimulationMode, ...] = ("sharded", "unlearned")
    expected_participants: int | None = None

    def validate(self) -> None:
        if not self.checkpoints or any(x <= 0 for x in self.checkpoints):
            raise ValueError("Simulation checkpoints must be positive integers.")
        if tuple(sorted(set(self.checkpoints))) != self.checkpoints:
            raise ValueError("Simulation checkpoints must be unique and increasing.")
        allowed = {"baseline", "sharded", "unlearned"}
        if not self.modes or not set(self.modes).issubset(allowed):
            raise ValueError(f"modes must be selected from {sorted(allowed)}.")
        if self.expected_participants is not None and self.expected_participants <= 0:
            raise ValueError("expected_participants must be positive.")


def _one_hot_choices(choices: Iterable[str]) -> np.ndarray:
    choices = [str(d) for d in choices]
    out = np.zeros((len(choices), 4), dtype=float)
    indices = np.array([DECK_TO_IDX[d] for d in choices])
    out[np.arange(len(indices)), indices] = 1.0
    return out


def draw_choice_sequences(
    predicted_probabilities: np.ndarray,
    runs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorised categorical draws; result shape is (runs, trials)."""
    probs = np.asarray(predicted_probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != 4:
        raise ValueError("predicted_probabilities must have shape (trials, 4).")
    if runs <= 0 or np.any(probs < 0) or not np.all(np.isfinite(probs)):
        raise ValueError("runs/probabilities are invalid.")
    sums = probs.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("Every probability row must have positive mass.")
    cdf = np.cumsum(probs / sums, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((runs, len(probs)))
    return np.sum(u[:, :, None] > cdf[None, :, :], axis=2).astype(np.int8)


def cumulative_choice_mean(samples: np.ndarray, runs: int) -> np.ndarray:
    """Trial x deck empirical probability from the first ``runs`` simulations."""
    samples = np.asarray(samples)
    if samples.ndim != 2 or not 0 < runs <= samples.shape[0]:
        raise ValueError("runs must select a non-empty prefix of samples.")
    return np.eye(4, dtype=float)[samples[:runs]].mean(axis=0)


def _to_decks(indices: np.ndarray) -> list[str]:
    return [DECKS[int(x)] for x in indices]


def _mean_simulated_tm(samples: np.ndarray) -> np.ndarray:
    return np.mean([transition_matrix(_to_decks(row))[0] for row in samples], axis=0)


def _participant_metrics(
    choices: list[str], simulated_mean: np.ndarray, samples: np.ndarray
) -> dict[str, float]:
    observed = _one_hot_choices(choices)
    observed_tm, weights = transition_matrix(choices)
    simulated_tm = _mean_simulated_tm(samples)
    return {
        "msd": msd(observed, simulated_mean),
        "kl": kl_divergence(observed, simulated_mean),
        "nll": negative_log_likelihood(choices, simulated_mean),
        "brier": brier_score(choices, simulated_mean),
        "transition_bhattacharyya": transition_bhattacharyya_distance(observed_tm, simulated_tm, weights),
        "transition_jsd": transition_js_divergence(observed_tm, simulated_tm, weights),
        "transition_hellinger": transition_hellinger_distance(observed_tm, simulated_tm, weights),
    }


def _pooled_transition_matrix(sequences: list[list[str]]) -> tuple[np.ndarray, np.ndarray]:
    """Pool transitions without false participant/run boundary transitions."""
    counts = np.zeros((4, 4), dtype=float)
    for sequence in sequences:
        for a, b in zip(sequence[:-1], sequence[1:]):
            counts[DECK_TO_IDX[str(a)], DECK_TO_IDX[str(b)]] += 1.0
    weights = counts.sum(axis=1)
    counts += 1e-6
    return counts / counts.sum(axis=1, keepdims=True), weights


def _wide_table(summary: pd.DataFrame, mode: str) -> pd.DataFrame:
    selected = summary[summary["mode"] == mode].set_index("simulations")
    rows = []
    for metric in SUMMARY_METRICS:
        row = {"metric": metric}
        row.update({f"{int(n)} Sim": float(selected.loc[n, metric]) for n in selected.index})
        rows.append(row)
    return pd.DataFrame(rows)


def _plots(summary: pd.DataFrame, figures_dir: Path) -> None:
    import matplotlib.pyplot as plt
    figures_dir.mkdir(parents=True, exist_ok=True)
    for metric in SUMMARY_METRICS:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for mode, group in summary.groupby("mode", sort=False):
            ax.plot(group["simulations"], group[metric], marker="o", label=mode)
        ax.set(title=f"{metric} across simulation checkpoints",
               xlabel="Simulations per participant", ylabel=f"{metric} (lower is better)")
        ax.set_xticks(sorted(summary["simulations"].unique()))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / f"simulation_{metric}.png", dpi=180)
        plt.close(fig)


def run_repeated_simulation(
    data: pd.DataFrame,
    model_config: IGTModelConfig | None = None,
    simulation_config: RepeatedSimulationConfig | None = None,
) -> dict[str, pd.DataFrame]:
    model_config = model_config or IGTModelConfig()
    simulation_config = simulation_config or RepeatedSimulationConfig()
    model_config.validate()
    simulation_config.validate()
    validate_equal_trial_counts(data)

    groups = [(str(pid), g.sort_values("trial").reset_index(drop=True))
              for pid, g in data.groupby("participant", sort=False)]
    count = len(groups)
    expected = simulation_config.expected_participants
    if expected is not None and count != expected:
        raise ValueError(f"Expected {expected} participants, but the dataset contains {count}.")

    max_runs = max(simulation_config.checkpoints)
    participant_rows, mean_rows = [], []
    cache: dict[tuple[str, int], list[dict]] = {}

    # Explicit outer participant loop: 98 iterations on the supplied real dataset.
    for participant_index, (pid, participant_df) in enumerate(groups):
        for mode in simulation_config.modes:
            model_out = run_participant_model(participant_df, model_config, mode).sort_values("trial")
            probs = model_out[[f"p_pre_{d}" for d in DECKS]].to_numpy(float)
            # Reuse the same random stream for both modes (common random numbers).
            # This makes the before/after paired comparison less noisy while the
            # model probabilities are still allowed to differ.
            rng = np.random.default_rng(np.random.SeedSequence(
                [simulation_config.seed, participant_index]
            ))
            samples = draw_choice_sequences(probs, max_runs, rng)
            choices = participant_df["deck"].astype(str).tolist()
            faulty = int(model_out.loc[model_out["faulty_shard"], "shard"].nunique())
            for checkpoint in simulation_config.checkpoints:
                sim_mean = cumulative_choice_mean(samples, checkpoint)
                participant_rows.append({
                    "participant": pid, "mode": mode, "simulations": checkpoint,
                    "faulty_shards": faulty,
                    **_participant_metrics(choices, sim_mean, samples[:checkpoint]),
                })
                cache.setdefault((mode, checkpoint), []).append({
                    "trials": participant_df["trial"].to_numpy(int),
                    "choices": choices, "simulated_mean": sim_mean,
                    "sample_decks": [_to_decks(row) for row in samples[:checkpoint]],
                })

    participant_metrics = pd.DataFrame(participant_rows)
    summary_rows = []
    for mode in simulation_config.modes:
        for checkpoint in simulation_config.checkpoints:
            items = cache[(mode, checkpoint)]
            experimental_mean = np.mean([_one_hot_choices(x["choices"]) for x in items], axis=0)
            simulation_mean = np.mean([x["simulated_mean"] for x in items], axis=0)
            observed_tm, weights = _pooled_transition_matrix([x["choices"] for x in items])
            simulated_tm, _ = _pooled_transition_matrix([
                seq for x in items for seq in x["sample_decks"]
            ])
            pm = participant_metrics[(participant_metrics["mode"] == mode)
                                     & (participant_metrics["simulations"] == checkpoint)]
            summary_rows.append({
                "mode": mode, "simulations": checkpoint, "participants": count,
                "trials_per_participant": len(items[0]["trials"]),
                "msd": msd(experimental_mean, simulation_mean),
                "kl": kl_divergence(experimental_mean, simulation_mean),
                "mean_nll": float(pm["nll"].mean()),
                "mean_brier": float(pm["brier"].mean()),
                "transition_bhattacharyya": transition_bhattacharyya_distance(observed_tm, simulated_tm, weights),
                "transition_jsd": transition_js_divergence(observed_tm, simulated_tm, weights),
                "transition_hellinger": transition_hellinger_distance(observed_tm, simulated_tm, weights),
                "mean_faulty_shards": float(pm["faulty_shards"].mean()),
                "seed": simulation_config.seed,
            })
            for i, trial in enumerate(items[0]["trials"]):
                row = {"mode": mode, "simulations": checkpoint, "trial": int(trial)}
                row.update({f"experimental_mean_{d}": experimental_mean[i, j] for j, d in enumerate(DECKS)})
                row.update({f"simulation_mean_{d}": simulation_mean[i, j] for j, d in enumerate(DECKS)})
                mean_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    statistical = []
    if {"sharded", "unlearned"}.issubset(simulation_config.modes):
        for checkpoint in simulation_config.checkpoints:
            table = paired_comparison_table(
                participant_metrics[participant_metrics["simulations"] == checkpoint],
                list(PARTICIPANT_METRICS), "sharded", "unlearned"
            )
            table.insert(0, "simulations", checkpoint)
            statistical.append(table)

    result = {
        "summary": summary,
        "participant_metrics": participant_metrics,
        "trial_probability_means": pd.DataFrame(mean_rows),
        "statistical_tests": pd.concat(statistical, ignore_index=True) if statistical else pd.DataFrame(),
    }
    result.update({f"table_{mode}": _wide_table(summary, mode)
                   for mode in simulation_config.modes})
    return result


def run_repeated_simulation_from_csv(
    data_path: str | Path,
    out_dir: str | Path,
    model_config: IGTModelConfig | None = None,
    simulation_config: RepeatedSimulationConfig | None = None,
) -> dict[str, pd.DataFrame]:
    data = load_igt_csv(data_path)
    out_dir = Path(out_dir)
    tables_dir, figures_dir = out_dir / "simulation_tables", out_dir / "simulation_figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    results = run_repeated_simulation(data, model_config, simulation_config)
    results["summary"].to_csv(tables_dir / "simulation_metrics_long.csv", index=False)
    results["participant_metrics"].to_csv(tables_dir / "participant_simulation_metrics.csv", index=False)
    results["trial_probability_means"].to_csv(tables_dir / "experimental_vs_simulation_means.csv", index=False)
    if not results["statistical_tests"].empty:
        results["statistical_tests"].to_csv(tables_dir / "simulation_statistical_tests.csv", index=False)
    for key, table in results.items():
        if key.startswith("table_"):
            mode = key.removeprefix("table_")
            name = "before_unlearning_simulation_table.csv" if mode == "sharded" else f"{mode}_simulation_table.csv"
            table.to_csv(tables_dir / name, index=False)
    _plots(results["summary"], figures_dir)
    return results
