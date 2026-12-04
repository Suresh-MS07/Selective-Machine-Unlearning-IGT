# Mentor Simulation Requirement - Implementation Notes

## Implemented loop

For each participant in the real dataset used for local validation (N = 98;
the dataset and real-data outputs are not distributed with this repository):

1. Compute the participant's trial-wise RL choice probabilities for the
   sharded/before-unlearning and unlearned conditions.
2. Use a recorded random seed to draw 100 choice sequences.
3. At R = 20, 40, 60, 80 and 100, average the first R simulated sequences to
   obtain the participant's simulation mean for every trial and deck.
4. Compare the participant's experimental choices with the simulation mean.
5. Aggregate participant means to calculate the paper-style experimental mean,
   simulation mean, MSD and KL at each checkpoint.
6. Calculate NLL, Brier score and transition Bhattacharyya, Jensen-Shannon and
   Hellinger metrics at the same checkpoints.

The same seeded random stream is used for the two paired conditions of each
participant. This reduces Monte Carlo noise without forcing their results to be
equal, because the model probabilities remain condition-specific.

## Run the real experiment

```powershell
python scripts/run_simulation_code.py --data data/raw/igt_trials.csv --expected-participants 98 --checkpoints 20 40 60 80 100
```

The participant-count guard must pass before real results are reported. The
input must contain equal trial counts and the columns:

```text
participant,trial,deck,win,loss
```

## Primary report tables

- `before_unlearning_simulation_table.csv`
- `unlearned_simulation_table.csv`

Each has metric rows and `20 Sim`, `40 Sim`, `60 Sim`, `80 Sim`, `100 Sim`
columns. Supporting outputs retain participant-wise values, statistical tests,
trial-wise experimental/simulation means and comparison figures.

## Interpretation

Every reported metric is a distance/error/negative score, so lower values are
better. Improvement must be assessed separately for each metric and checkpoint.
Synthetic outputs validate the software only; conclusions require the real
98-participant dataset.
