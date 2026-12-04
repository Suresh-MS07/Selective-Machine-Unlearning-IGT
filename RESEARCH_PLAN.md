# Proposed Publication Extension

## Working research question

Does selective machine unlearning improve not only marginal deck-choice fit, but also the **sequential transition dynamics** and trial-level predictive calibration of an Iowa Gambling Task decision model?

## Primary hypothesis

Compared with baseline/sharded learning, selective unlearning will reduce:

- NLL
- transition-matrix Bhattacharyya distance
- transition Jensen-Shannon divergence
- transition Hellinger distance

while retaining competitive MSD and KL.

## Why transition metrics matter

MSD compares the four deck-choice probabilities at each trial. Two models may obtain similar marginal probabilities while generating very different sequences. Example:

- Model X: A → A → A → A → B
- Model Y: A → B → A → B → A

Their overall A/B proportions can be similar even though their dynamics are different.

The transition matrix explicitly evaluates:

\[
P(D_t=b \mid D_{t-1}=a)
\]

for all 16 A/B/C/D transitions.

## Experiments

### E1 — Reproduction-style evaluation

Run the model using the paper-aligned defaults and report:

- MSD
- KL
- NLL
- Brier score
- TMBD
- TM-JSD
- TM-Hellinger

The mentor-requested implementation evaluates all metrics at cumulative
simulation checkpoints R = {20, 40, 60, 80, 100}. It loops over every valid
participant (N = 98 in the locally used real dataset, which is not distributed
with this repository), calculates experimental and
simulation mean choice probabilities, and reports separate before-unlearning
and unlearned tables. Both model conditions use the same seeded random stream
per participant to reduce Monte Carlo noise in paired comparisons.

### E2 — Repetition-threshold sensitivity

Evaluate r ∈ {3,4,5,6,7}.

Do not select the best r only because it wins on the same dataset. Report all results and, if tuning is needed, use a train/validation design.

### E3 — Participant-level robustness

For each metric:

- baseline vs unlearned paired difference
- paired t-test
- Cohen's dz
- bootstrap 95% CI

If normality assumptions are questionable, add a Wilcoxon signed-rank test in the manuscript analysis.

### E4 — External validation

Apply fixed settings to an independent IGT dataset. Avoid re-tuning parameters to make the external result look better.

### E5 — Ablation

Compare:

1. baseline
2. sharding only
3. selective unlearning only / closest feasible variant
4. sharding + selective unlearning

This helps show where any improvement comes from.

## Paper contribution framing

A defensible contribution is not “we replaced MSD with another metric.”

A stronger framing is:

> We introduce a sequence-aware evaluation framework for selective machine unlearning in human decision modelling, combining trial-level predictive scoring, transition-dynamics similarity, threshold robustness and participant-level statistical validation.

## Before submission

- Verify the exact original implementation and data preprocessing with the mentor.
- Confirm whether loss-aversion lambda = 0 is intentional in the reported experiment.
- Verify the exact timing of probability evaluation (before or after observing each trial).
- Use the original raw participant data, not the synthetic demo.
- Record random seeds and software versions.
- Add confidence intervals and effect sizes.
- Do not claim significance when p >= the prespecified alpha level.
