"""Fixed labels and logits for full-word scoring."""
import math

import numpy as np
from cipher_lab_plugins.direct_block.present64_frontier import metrics


def test_score_denominator_and_zero_threshold() -> None:
    labels = np.zeros((2, 64), dtype=np.uint8)
    labels[1] = 1
    scores = metrics.score(np.zeros((2, 64), dtype=np.float32), labels)
    assert scores['total_bits'] == 128 and scores['correct_bits'] == 64
    assert scores['per_bit_correct'] == [1] * 64
    assert scores['accuracy'] == .5 and scores['bce'] == math.log(2)
    assert scores['ci_lo'] == 0 and scores['ci_hi'] == 1


def test_baseline_ties_and_interval_predicate() -> None:
    train = np.zeros((2, 64), dtype=np.uint8)
    train[1] = 1
    score = metrics.constant_score(train, train[:1])
    assert score['accuracy'] == 1 and score['bce'] == math.log(2)
    a: dict[str, object] = {'ci_lo': .49, 'ci_hi': .51}
    b: dict[str, object] = {'ci_lo': .48999, 'ci_hi': .51}
    c: dict[str, object] = {'ci_lo': .52, 'ci_hi': .59}
    assert metrics.near_random([a, a])
    assert not metrics.near_random([a, b]) and not metrics.near_random([a])
    assert metrics.positive([c, c]) and not metrics.positive([a, c])
