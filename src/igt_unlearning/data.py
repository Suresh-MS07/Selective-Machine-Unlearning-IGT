from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DECKS = ("A", "B", "C", "D")
DECK_TO_IDX = {d: i for i, d in enumerate(DECKS)}


def normalize_deck(value) -> str:
    """Normalize A-D or 1-4 deck labels to A-D."""
    if pd.isna(value):
        raise ValueError("Missing deck value")
    s = str(value).strip().upper()
    mapping = {"1": "A", "2": "B", "3": "C", "4": "D"}
    s = mapping.get(s, s)
    if s not in DECKS:
        raise ValueError(f"Invalid deck label: {value!r}")
    return s


def load_igt_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)

    required = {"participant", "trial", "deck", "win", "loss"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    out["participant"] = out["participant"].astype(str)
    out["trial"] = pd.to_numeric(out["trial"], errors="raise").astype(int)
    out["deck"] = out["deck"].map(normalize_deck)
    out["win"] = pd.to_numeric(out["win"], errors="raise").astype(float)
    out["loss"] = pd.to_numeric(out["loss"], errors="raise").astype(float)

    if (out["trial"] < 1).any():
        raise ValueError("Trial numbers must start at 1 or above.")
    if (out[["win", "loss"]] < 0).any().any():
        raise ValueError("win and loss should be non-negative amounts.")

    out = out.sort_values(["participant", "trial"]).reset_index(drop=True)

    # Verify unique participant/trial rows.
    dup = out.duplicated(["participant", "trial"])
    if dup.any():
        bad = out.loc[dup, ["participant", "trial"]].head().to_dict("records")
        raise ValueError(f"Duplicate participant/trial rows found, e.g. {bad}")

    return out


def observed_trial_probabilities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Across-participant observed deck probabilities by trial.

    Returns columns:
      trial, p_A, p_B, p_C, p_D
    """
    temp = df[["trial", "deck"]].copy()
    one_hot = pd.get_dummies(temp["deck"]).reindex(columns=DECKS, fill_value=0)
    one_hot["trial"] = temp["trial"].to_numpy()
    probs = one_hot.groupby("trial", as_index=False)[list(DECKS)].mean()
    return probs.rename(columns={d: f"p_{d}" for d in DECKS})


def choices_by_participant(df: pd.DataFrame) -> dict[str, list[str]]:
    return {
        str(pid): g.sort_values("trial")["deck"].tolist()
        for pid, g in df.groupby("participant", sort=False)
    }


def validate_equal_trial_counts(df: pd.DataFrame) -> None:
    counts = df.groupby("participant")["trial"].count()
    if counts.nunique() != 1:
        raise ValueError(
            "Participants have unequal trial counts. "
            "For aggregate trial-wise metrics, align or preprocess the dataset first."
        )
