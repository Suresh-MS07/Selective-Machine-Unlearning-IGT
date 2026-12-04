import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import numpy as np

from igt_unlearning.model import IGTModelConfig, run_participant_model


def test_unlearning_restores_state_after_faulty_shard():
    # First shard: varied choices. Second shard: five repeated A choices.
    df = pd.DataFrame(
        {
            "participant": ["P01"] * 10,
            "trial": list(range(1, 11)),
            "deck": ["A", "B", "C", "D", "C", "A", "A", "A", "A", "A"],
            "win": [100] * 10,
            "loss": [0] * 10,
        }
    )

    cfg = IGTModelConfig(
        phi=0.1,
        loss_aversion=0.0,
        utility_alpha=1.0,
        consistency_c=0.0,
        shard_size=5,
        repetition_threshold=5,
    )
    out = run_participant_model(df, cfg, mode="unlearned")
    assert out.loc[out["shard"] == 2, "faulty_shard"].all()
    probs = out[[f"p_{d}" for d in "ABCD"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0)
