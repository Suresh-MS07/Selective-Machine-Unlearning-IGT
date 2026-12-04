from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

DECKS = np.array(["A", "B", "C", "D"])

# Simple payoff generator for an end-to-end demo.
# This is NOT the paper dataset and is NOT a canonical IGT payoff schedule.
PAYOFF = {
    "A": (100, [0, 0, 150, 0, 200]),
    "B": (100, [0, 0, 0, 0, 300]),
    "C": (50,  [0, 0, 50, 0, 25]),
    "D": (50,  [0, 0, 0, 0, 75]),
}


def main():
    rng = np.random.default_rng(42)
    rows = []
    n_participants = 20
    n_trials = 150

    for p in range(1, n_participants + 1):
        # Participant-specific preference.
        preference = rng.dirichlet([1.2, 1.0, 1.8, 2.0])
        choices = []

        for t in range(1, n_trials + 1):
            # Increase preference for advantageous C/D later in the task.
            progress = t / n_trials
            adaptive = preference.copy()
            adaptive[2:] *= 1 + 1.5 * progress
            adaptive[:2] *= 1 - 0.25 * progress
            adaptive = np.clip(adaptive, 0.01, None)
            adaptive /= adaptive.sum()

            # Inject occasional five-choice repetitive runs to exercise unlearning.
            if t % 37 in (0, 1, 2, 3, 4) and len(choices) > 0:
                deck = choices[-1]
            else:
                deck = rng.choice(DECKS, p=adaptive)

            choices.append(deck)
            win, losses = PAYOFF[deck]
            loss = float(rng.choice(losses))
            rows.append(
                {
                    "participant": f"P{p:02d}",
                    "trial": t,
                    "deck": deck,
                    "win": float(win),
                    "loss": loss,
                }
            )

    out = pd.DataFrame(rows)
    dest = ROOT / "data" / "sample" / "igt_synthetic.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"Wrote {len(out)} synthetic trial rows to {dest}")
    print("IMPORTANT: synthetic demo data; do not report as experimental evidence.")


if __name__ == "__main__":
    main()
