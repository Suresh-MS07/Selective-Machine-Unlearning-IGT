from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

from .data import DECKS, load_igt_csv, observed_trial_probabilities
from .model import IGTModelConfig, run_dataset_model
from .metrics import (
    aggregate_model_trial_probabilities,
    msd,
    kl_divergence,
    negative_log_likelihood,
    brier_score,
    transition_matrix,
    simulated_transition_matrix_from_probabilities,
    transition_bhattacharyya_distance,
    transition_js_divergence,
    transition_hellinger_distance,
)
from .statistics import paired_comparison_table


METRIC_COLUMNS = [
    "nll",
    "brier",
    "transition_bhattacharyya",
    "transition_jsd",
    "transition_hellinger",
]


def _matrix(df: pd.DataFrame) -> np.ndarray:
    return df[[f"p_{d}" for d in DECKS]].to_numpy(float)


def participant_metrics_for_model(
    original_df: pd.DataFrame,
    model_df: pd.DataFrame,
    mode: str,
    threshold: int,
) -> pd.DataFrame:
    rows = []
    for pid, obs in original_df.groupby("participant", sort=False):
        mod = model_df[model_df["participant"].astype(str) == str(pid)].sort_values("trial")
        obs = obs.sort_values("trial")

        choices = obs["deck"].tolist()
        pred = mod[[f"p_pre_{d}" for d in DECKS]].to_numpy(float)

        obs_tm, row_weights = transition_matrix(choices)
        sim_tm, _ = simulated_transition_matrix_from_probabilities(choices, pred)

        rows.append(
            {
                "participant": str(pid),
                "mode": mode,
                "threshold": threshold,
                "faulty_shards": int(mod["faulty_shard"].sum() / max(1, mod.groupby("shard").size().median()))
                    if "faulty_shard" in mod.columns else 0,
                "nll": negative_log_likelihood(choices, pred),
                "brier": brier_score(choices, pred),
                "transition_bhattacharyya": transition_bhattacharyya_distance(
                    obs_tm, sim_tm, row_weights
                ),
                "transition_jsd": transition_js_divergence(obs_tm, sim_tm, row_weights),
                "transition_hellinger": transition_hellinger_distance(
                    obs_tm, sim_tm, row_weights
                ),
            }
        )
    return pd.DataFrame(rows)


def run_single_configuration(
    data: pd.DataFrame,
    config: IGTModelConfig,
    modes=("baseline", "sharded", "unlearned"),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    observed = observed_trial_probabilities(data)
    obs_mat = _matrix(observed)

    summary_rows = []
    participant_tables = []
    model_outputs = {}

    for mode in modes:
        out = run_dataset_model(data, config=config, mode=mode)
        model_outputs[mode] = out

        sim = aggregate_model_trial_probabilities(out, use_pre=True)
        merged = observed.merge(sim, on="trial", suffixes=("_obs", "_sim"))
        p = merged[[f"p_{d}_obs" for d in DECKS]].to_numpy(float)
        q = merged[[f"p_{d}_sim" for d in DECKS]].to_numpy(float)

        pm = participant_metrics_for_model(
            data, out, mode=mode, threshold=config.repetition_threshold
        )
        participant_tables.append(pm)

        summary_rows.append(
            {
                "mode": mode,
                "threshold": config.repetition_threshold,
                "msd": msd(p, q),
                "kl": kl_divergence(p, q),
                "mean_nll": pm["nll"].mean(),
                "mean_brier": pm["brier"].mean(),
                "mean_transition_bhattacharyya": pm["transition_bhattacharyya"].mean(),
                "mean_transition_jsd": pm["transition_jsd"].mean(),
                "mean_transition_hellinger": pm["transition_hellinger"].mean(),
            }
        )

    return (
        pd.DataFrame(summary_rows),
        pd.concat(participant_tables, ignore_index=True),
        model_outputs,
    )


def threshold_sensitivity(
    data: pd.DataFrame,
    base_config: IGTModelConfig,
    thresholds: list[int],
) -> pd.DataFrame:
    rows = []
    for r in thresholds:
        config = replace(base_config, repetition_threshold=int(r))
        summary, participant, _ = run_single_configuration(
            data, config=config, modes=("unlearned",)
        )
        row = summary.iloc[0].to_dict()
        row["participants"] = data["participant"].nunique()
        row["mean_faulty_shards"] = participant["faulty_shards"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def run_full_experiment(
    data_path: str | Path,
    out_dir: str | Path,
    config: IGTModelConfig,
    thresholds: list[int],
) -> dict[str, pd.DataFrame]:
    data = load_igt_csv(data_path)
    out_dir = Path(out_dir)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary, participant, model_outputs = run_single_configuration(data, config)
    sensitivity = threshold_sensitivity(data, config, thresholds)
    stats = paired_comparison_table(participant, METRIC_COLUMNS)

    summary.to_csv(tables_dir / "summary_metrics.csv", index=False)
    participant.to_csv(tables_dir / "participant_metrics.csv", index=False)
    sensitivity.to_csv(tables_dir / "threshold_sensitivity.csv", index=False)
    stats.to_csv(tables_dir / "statistical_tests.csv", index=False)

    for mode, out in model_outputs.items():
        out.to_csv(tables_dir / f"trial_predictions_{mode}.csv", index=False)

    create_plots(summary, sensitivity, participant, figures_dir)

    return {
        "summary": summary,
        "participant": participant,
        "sensitivity": sensitivity,
        "statistics": stats,
    }


def create_plots(
    summary: pd.DataFrame,
    sensitivity: pd.DataFrame,
    participant: pd.DataFrame,
    figures_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    # One chart per figure: intentionally no subplots.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(summary["mode"], summary["msd"])
    ax.set_title("Aggregate MSD by Model")
    ax.set_ylabel("MSD (lower is better)")
    ax.set_xlabel("Model")
    fig.tight_layout()
    fig.savefig(figures_dir / "msd_by_model.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        sensitivity["threshold"],
        sensitivity["mean_transition_bhattacharyya"],
        marker="o",
    )
    ax.set_title("Threshold Sensitivity: Transition Bhattacharyya Distance")
    ax.set_ylabel("Distance (lower is better)")
    ax.set_xlabel("Repetition threshold r")
    fig.tight_layout()
    fig.savefig(figures_dir / "threshold_transition_bhattacharyya.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        sensitivity["threshold"],
        sensitivity["mean_nll"],
        marker="o",
    )
    ax.set_title("Threshold Sensitivity: Negative Log-Likelihood")
    ax.set_ylabel("NLL (lower is better)")
    ax.set_xlabel("Repetition threshold r")
    fig.tight_layout()
    fig.savefig(figures_dir / "threshold_nll.png", dpi=180)
    plt.close(fig)

    pivot = participant.pivot(index="participant", columns="mode", values="nll")
    if {"baseline", "unlearned"}.issubset(pivot.columns):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(pivot["baseline"], pivot["unlearned"])
        low = min(pivot["baseline"].min(), pivot["unlearned"].min())
        high = max(pivot["baseline"].max(), pivot["unlearned"].max())
        ax.plot([low, high], [low, high], linestyle="--")
        ax.set_title("Participant NLL: Baseline vs Unlearned")
        ax.set_xlabel("Baseline NLL")
        ax.set_ylabel("Unlearned NLL")
        fig.tight_layout()
        fig.savefig(figures_dir / "participant_nll_comparison.png", dpi=180)
        plt.close(fig)
