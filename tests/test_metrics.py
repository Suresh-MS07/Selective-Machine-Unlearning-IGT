import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from igt_unlearning.metrics import (
    msd,
    kl_divergence,
    transition_matrix,
    transition_bhattacharyya_distance,
    transition_hellinger_distance,
    transition_js_divergence,
)


def test_identical_probabilities_have_zero_msd_and_kl():
    p = np.array([[0.25, 0.25, 0.25, 0.25], [0.1, 0.2, 0.3, 0.4]])
    assert msd(p, p) == 0.0
    assert abs(kl_divergence(p, p)) < 1e-10


def test_identical_transition_matrices_have_zero_distance():
    tm, w = transition_matrix(["A", "B", "C", "D", "A", "B"])
    assert abs(transition_bhattacharyya_distance(tm, tm, w)) < 1e-10
    assert abs(transition_hellinger_distance(tm, tm, w)) < 1e-10
    assert abs(transition_js_divergence(tm, tm, w)) < 1e-10
