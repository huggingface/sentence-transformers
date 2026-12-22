from __future__ import annotations

from itertools import permutations
from math import log2

import numpy as np
import pytest
from sklearn.metrics import ndcg_score

from sentence_transformers.util.metrics import _binary_ndcg, _recall, _reciprocal_rank


@pytest.mark.parametrize("as_array", [False, True])
@pytest.mark.parametrize(
    ("labels", "scores", "k", "expected"),
    [
        pytest.param(
            [1] + [0] * 9, [1.0] * 10, 10, sum(1 / rank for rank in range(1, 11)) / 10, id="tie-ends-at-cutoff"
        ),
        pytest.param([1, 0, 0, 0, 0], [1.0] * 5, 1, 1 / 5, id="top-one"),
        pytest.param([0, 1, 0, 1], [1.0] * 4, 10, 13 / 18, id="interleaved-positives"),
        pytest.param([0, 1, 0, 1], [1.0] * 4, 1, 1 / 2, id="cutoff-inside-tie"),
        pytest.param([1, 1, 0], [1.0, 1.0, 0.0], 10, 1.0, id="only-positives-tied"),
        pytest.param([1, 1, 1, 0, 0, 0, 0], [0, 1, 1, 2, 1, 1, 0], 2, 1 / 4, id="mixed-scores-cutoff"),
        pytest.param([1, 0, 0, 0], [1.0, 2.0, 2.0, 1.0], 2, 0.0, id="tie-below-cutoff"),
        pytest.param([0, 1, 0], [0.9, 0.8, 0.7], 10, 1 / 2, id="distinct-scores"),
        pytest.param([0, 1, 0], [0.9, 0.8, 0.7], 1, 0.0, id="distinct-scores-cutoff"),
        pytest.param([1, 1, 0], [0.0, 2.0, 1.0], 10, 1.0, id="best-positive-not-first"),
        pytest.param([0, 0], [1.0, 1.0], 10, 0.0, id="no-positives"),
        pytest.param([1, 1], [1.0, 1.0], 10, 1.0, id="all-positives"),
    ],
)
def test_reciprocal_rank(as_array, labels, scores, k, expected):
    if as_array:
        labels, scores = np.asarray(labels), np.asarray(scores)
    assert _reciprocal_rank(labels, scores, k=k) == pytest.approx(expected)


@pytest.mark.parametrize("scores", [[np.nan, 0.5], [0.5, np.nan]])
def test_reciprocal_rank_rejects_nan_scores(scores):
    with pytest.raises(ValueError, match="NaN"):
        _reciprocal_rank([1, 0], scores, k=1)


@pytest.mark.parametrize("k", [1, 2, 10])
@pytest.mark.parametrize(
    ("labels", "scores"),
    [([0, 1, 0], [0.9, 0.8, 0.7]), ([0, 1, 0, 1], [0.9, 0.8, 0.8, 0.7]), ([0, 1, 0, 1], [1.0] * 4)],
)
def test_binary_ndcg_matches_sklearn(labels, scores, k):
    expected = ndcg_score([labels], [scores], k=k)
    assert _binary_ndcg(np.asarray(labels), np.asarray(scores), k=k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("labels", "scores", "k", "num_positives", "expected"),
    [
        pytest.param([], [], 10, 2, 0.0, id="empty"),
        pytest.param([0, 0], [1.0, 0.0], 10, 2, 0.0, id="no-retrieved-positives"),
        pytest.param([1], [1.0], 10, None, 1.0, id="single-document"),
        pytest.param([1], [1.0], 10, 2, 1 / (1 + 1 / log2(3)), id="missing-positive"),
        pytest.param([1, 0], [0.0, 0.0], 1, 2, 0.5, id="missing-positive-with-ties"),
        pytest.param([1, 1], [1.0, 0.0], 10, 1, 1.0, id="underreported-positives"),
        pytest.param([1], [1.0], 0, 2, 0.0, id="zero-cutoff-single-document"),
        pytest.param([1, 0], [0.0, 0.0], 0, None, 0.0, id="zero-cutoff-ties"),
    ],
)
def test_binary_ndcg(labels, scores, k, num_positives, expected):
    assert _binary_ndcg(labels, scores, k=k, num_positives=num_positives) == pytest.approx(expected)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 10])
@pytest.mark.parametrize(
    ("labels", "scores"),
    [([0, 1, 0, 1], [0.9, 0.8, 0.7, 0.6]), ([1, 0, 1, 0], [0.9, 0.8, 0.8, 0.8]), ([0, 1, 0, 1], [1.0] * 4)],
)
def test_recall_averages_over_tied_orderings(labels, scores, k):
    orderings = [
        order for order in permutations(range(4)) if sorted(scores, reverse=True) == [scores[i] for i in order]
    ]
    expected = np.mean([sum(labels[i] for i in order[:k]) / 2 for order in orderings])
    assert _recall(labels, scores, k=k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("labels", "scores", "k", "num_positives", "expected"),
    [
        pytest.param([], [], 10, 2, 0.0, id="empty"),
        pytest.param([0, 0], [1.0, 0.0], 10, 2, 0.0, id="no-retrieved-positives"),
        pytest.param([1, 0], [1.0, 0.0], 10, 4, 0.25, id="missing-positives"),
        pytest.param([1, 1], [1.0, 0.0], 10, 1, 1.0, id="underreported-positives"),
        pytest.param([1], [1.0], 0, 1, 0.0, id="zero-cutoff"),
    ],
)
def test_recall(labels, scores, k, num_positives, expected):
    assert _recall(labels, scores, k=k, num_positives=num_positives) == pytest.approx(expected)
