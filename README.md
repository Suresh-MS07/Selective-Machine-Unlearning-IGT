# Machine Unlearning for Faulty Behaviour Patterns in the Iowa Gambling Task

A research-ready Python implementation for extending the sharded reinforcement-learning / selective-unlearning framework described in:

> D. K. Banjare, M. Atulkar, M. K. Ahirwal,  
> *Utilizing machine unlearning for faulty behavior patterns in human decision-making model: A sharded reinforcement learning approach*,  
> Engineering Applications of Artificial Intelligence, 2026.

## What this repository adds

The original framework evaluates model fit mainly with **Mean Squared Deviation (MSD)** and also reports **KL divergence**. This implementation keeps those metrics and adds evaluation designed to capture **sequential behaviour**, not only trial-wise marginal choice probabilities:

1. **Negative Log-Likelihood / Cross-Entropy (NLL)**  
   Measures how much probability the model assigns to the actual deck chosen on each trial.

2. **Transition-Matrix Bhattacharyya Distance (TMBD)**  
   Compares the observed and simulated deck-to-deck transition dynamics (A→B, B→C, etc.).  
   This directly tests whether the model reproduces sequential choice behaviour.

3. **Transition-Matrix Jensen-Shannon Divergence (TM-JSD)**  
   A symmetric, bounded alternative to KL for transition distributions.

4. **Transition-Matrix Hellinger Distance**  
   Stable even when some transitions have zero probability.

5. **Threshold Sensitivity Analysis**  
   Repeats selective unlearning for repetition thresholds such as r = 3, 4, 5, 6, 7.

6. **Participant-Level Statistical Evaluation**  
   Paired t-tests, Cohen's d for paired observations, mean differences and bootstrap 95% confidence intervals.

7. **External-Dataset Hook**  
   The same pipeline can be run on another IGT dataset without changing the model-evaluation code.

## Important research note

The included `data/sample/` file is **synthetic demo data** so that the repository runs immediately. It is **not** the 20-participant dataset used in the paper and must not be reported as experimental evidence.

Real participant data and generated results are not distributed in this repository. The `data/raw/` and `results/` directories are excluded from Git to avoid publishing participant-level data or results derived from it. For an experiment, use data you are authorized to process and place it locally at `data/raw/igt_trials.csv`, using this schema:

```text
participant,trial,deck,win,loss
P01,1,A,100,0
P01,2,C,50,0
...
```

- `participant`: participant identifier
- `trial`: trial number, starting at 1
- `deck`: A, B, C, or D (1–4 is also accepted)
- `win`: non-negative reward
- `loss`: non-negative penalty amount

## Paper-aligned defaults

The default configuration follows the experimental settings reported in the paper:

- 150 trials per participant
- 30 shards
- 5 trials per shard
- learning/decay parameter `phi = 0.1`
- loss-aversion parameter `lambda = 0.0`
- consistency parameter `c = 0.0`
- faulty repetition threshold `r = 5`

All parameters are configurable from the command line.

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate demo data

```bash
python scripts/generate_sample_data.py
```

### 4. Run the full experiment

```bash
python scripts/run_experiment.py --data data/sample/igt_synthetic.csv
```

Outputs are saved in:

- `results/tables/summary_metrics.csv`
- `results/tables/participant_metrics.csv`
- `results/tables/threshold_sensitivity.csv`
- `results/tables/statistical_tests.csv`
- `results/figures/`

## Run on real data

```bash
python scripts/run_experiment.py --data data/raw/igt_trials.csv
```

## Mentor-requested repeated simulation code

The participant-wise repeated simulation is kept separate in
`src/igt_unlearning/simulation_code.py` and is run through
`scripts/run_simulation_code.py`.

The real 98-participant dataset used during local validation is not included. To run this analysis on a 98-participant dataset you are authorized to use, save it locally as `data/raw/igt_trials.csv` and run:

```bash
python scripts/run_simulation_code.py \
  --data data/raw/igt_trials.csv \
  --expected-participants 98 \
  --checkpoints 20 40 60 80 100
```

Windows PowerShell (one line):

```powershell
python scripts/run_simulation_code.py --data data/raw/igt_trials.csv --expected-participants 98 --checkpoints 20 40 60 80 100
```

The code performs one outer loop over every participant (98 iterations for the
real dataset). For each participant and model condition, it draws 100 seeded
choice simulations. The first 20, 40, 60, 80 and 100 simulations form
cumulative means, so all checkpoints are reproducible and directly comparable.
The default comparison is sharded/before-unlearning versus unlearned.

Generated tables:

- `results/simulation_tables/before_unlearning_simulation_table.csv`
- `results/simulation_tables/unlearned_simulation_table.csv`
- `results/simulation_tables/simulation_metrics_long.csv`
- `results/simulation_tables/participant_simulation_metrics.csv`
- `results/simulation_tables/experimental_vs_simulation_means.csv`
- `results/simulation_tables/simulation_statistical_tests.csv`

Both mentor-format tables contain 20/40/60/80/100 simulation columns and rows
for MSD, KL, NLL, Brier score, transition Bhattacharyya distance, transition
Jensen-Shannon divergence and transition Hellinger distance. Seven comparison
figures are saved under `results/simulation_figures/`.

The `--expected-participants 98` guard stops execution if the real CSV is
incomplete. Omit that option only for synthetic/demo data.

## Threshold sensitivity

```bash
python scripts/run_experiment.py \
  --data data/raw/igt_trials.csv \
  --thresholds 3 4 5 6 7
```

## External validation

Use the exact same pipeline:

```bash
python scripts/run_external_validation.py \
  --primary data/raw/igt_trials.csv \
  --external data/raw/external_igt_trials.csv
```

This intentionally does **not** tune parameters on the external dataset.

## Core evaluation idea

Let the observed trial-wise deck-choice distribution be \(P_t\) and the model distribution be \(Q_t\).

### MSD

\[
MSD = \frac{1}{4n}\sum_{t=1}^{n}\sum_{j=1}^{4}(P_{t,j}-Q_{t,j})^2
\]

### KL divergence

\[
KL = \frac{1}{n}\sum_t\sum_j P_{t,j}\log\frac{P_{t,j}}{Q_{t,j}}
\]

### Negative log-likelihood

For an observed participant choice \(d_t\):

\[
NLL = -\frac{1}{n}\sum_t \log Q_t(d_t)
\]

### Transition-matrix Bhattacharyya distance

For each previous deck \(a\), let \(P(\cdot|a)\) and \(Q(\cdot|a)\) be observed and model transition distributions.

\[
BC_a = \sum_b \sqrt{P(b|a)Q(b|a)}
\]

\[
D_{B,a} = -\log(BC_a)
\]

The repository reports a row-frequency-weighted mean across starting decks.

This evaluates **choice dynamics**, which MSD alone cannot distinguish when two models have similar marginal deck frequencies but different sequential behaviour.

## Suggested experimental design for the paper extension

A strong extension should report:

- Baseline vs sharded vs selective-unlearning models
- MSD + KL as compatibility metrics
- NLL as trial-wise predictive metric
- TMBD / TM-JSD / Hellinger as sequence metrics
- repetition-threshold sensitivity
- participant-level paired analysis
- effect sizes and confidence intervals
- external validation if an independent dataset is available

Do **not** claim publication, improved accuracy, or statistical significance until the real data have been run and the results verified.

## Tests

```bash
pytest -q
```

## Repository structure

```text
machine-unlearning-igt-research/
├── src/igt_unlearning/
│   ├── data.py
│   ├── model.py
│   ├── metrics.py
│   ├── statistics.py
│   ├── simulation_code.py
│   └── experiment.py
├── scripts/
│   ├── generate_sample_data.py
│   ├── run_experiment.py
│   ├── run_simulation_code.py
│   └── run_external_validation.py
├── data/
│   ├── raw/
│   └── sample/
├── results/
│   ├── figures/
│   └── tables/
├── tests/
├── requirements.txt
└── README.md
```

## Academic integrity

This code is an experimental implementation inspired by the cited framework. Any manuscript should clearly distinguish:

- reproduction of the existing method,
- new evaluation metrics,
- new experiments,
- new empirical findings.

Please verify formulas, dataset preprocessing and experimental assumptions with the project mentor before manuscript submission.
