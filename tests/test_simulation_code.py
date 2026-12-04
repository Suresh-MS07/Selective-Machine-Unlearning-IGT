import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import pytest

from igt_unlearning.model import IGTModelConfig
from igt_unlearning.simulation_code import (
    RepeatedSimulationConfig, cumulative_choice_mean,
    draw_choice_sequences, run_repeated_simulation,
)


def _data():
    patterns = {
        "P01": ["A", "B", "C", "D", "A", "A", "A", "A", "A", "A"],
        "P02": ["D", "C", "B", "A", "D", "C", "B", "A", "D", "C"],
    }
    return pd.DataFrame([
        {"participant": pid, "trial": trial, "deck": deck, "win": 100.0, "loss": 0.0}
        for pid, choices in patterns.items()
        for trial, deck in enumerate(choices, start=1)
    ])


def test_draws_are_reproducible_and_means_are_probabilities():
    probs = np.tile([0.1, 0.2, 0.3, 0.4], (7, 1))
    a = draw_choice_sequences(probs, 20, np.random.default_rng(123))
    b = draw_choice_sequences(probs, 20, np.random.default_rng(123))
    assert np.array_equal(a, b)
    means = cumulative_choice_mean(a, 20)
    assert means.shape == (7, 4)
    assert np.allclose(means.sum(axis=1), 1.0)


def test_all_checkpoints_and_metric_tables_are_returned():
    result = run_repeated_simulation(
        _data(), IGTModelConfig(shard_size=5, repetition_threshold=5),
        RepeatedSimulationConfig(checkpoints=(2, 4), seed=7,
                                 modes=("sharded", "unlearned"), expected_participants=2),
    )
    summary = result["summary"]
    assert len(summary) == 4
    assert set(summary["simulations"]) == {2, 4}
    assert set(summary["mode"]) == {"sharded", "unlearned"}
    assert {"msd", "kl", "mean_nll", "mean_brier"}.issubset(summary.columns)
    assert len(result["participant_metrics"]) == 8
    assert list(result["table_sharded"].columns) == ["metric", "2 Sim", "4 Sim"]
    assert not result["statistical_tests"].empty


def test_expected_participant_count_is_validated():
    with pytest.raises(ValueError, match="Expected 98 participants"):
        run_repeated_simulation(
            _data(), simulation_config=RepeatedSimulationConfig(
                checkpoints=(2,), expected_participants=98
            )
        )
