from __future__ import annotations

from math import log2

import numpy as np
import pytest
from sklearn.metrics import dcg_score, ndcg_score

from sentence_transformers.util.metrics import _binary_ndcg, _reciprocal_rank, _tie_averaged_dcg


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


@pytest.mark.parametrize("score_dtype", [np.float16, np.float32, np.float64, np.int64])
@pytest.mark.parametrize("as_list", [False, True])
def test_tie_averaged_dcg_matches_sklearn_exactly(score_dtype, as_list):
    rng = np.random.default_rng(0)
    for _ in range(200):
        num_docs = int(rng.integers(2, 40))
        labels = (rng.random(num_docs) < 0.2).astype(int)
        # Rounded scores produce plenty of ties, including ties that straddle the cutoff
        scores = np.round(rng.normal(size=num_docs) * 3).astype(score_dtype)
        k = int(rng.integers(1, num_docs + 5))
        expected = dcg_score([labels], [scores], k=k)
        if as_list:
            actual = _tie_averaged_dcg(labels.tolist(), scores.tolist(), k)
        else:
            actual = _tie_averaged_dcg(labels, scores, k)
        assert actual == expected


@pytest.mark.parametrize("label_dtype", [bool, np.int32, np.uint8, np.float32, np.float64])
def test_tie_averaged_dcg_unsigned_and_extremal_scores(label_dtype):
    labels = np.array([1, 0, 1, 0, 0], dtype=label_dtype)
    uint8_scores = np.array([0, 2, 1, 2, 0], dtype=np.uint8)
    int64_min_scores = np.array([np.iinfo(np.int64).min, 0, np.iinfo(np.int64).min, 5, 5], dtype=np.int64)
    for k in (1, 3, 5, 10):
        assert _tie_averaged_dcg(labels, uint8_scores, k) == dcg_score([labels], [uint8_scores.astype(np.int64)], k=k)
        assert _tie_averaged_dcg(labels, int64_min_scores, k) == dcg_score(
            [labels], [int64_min_scores.astype(np.float64)], k=k
        )


def test_tie_averaged_dcg_graded_labels_match_sklearn():
    labels = np.array([3.0, 0.0, 2.0, 2.0, 1.0, 0.0])
    scores = np.array([0.5, 0.5, 0.2, 0.9, 0.2, 0.9])
    for k in (1, 3, 6, 10):
        assert _tie_averaged_dcg(labels, scores, k) == dcg_score([labels], [scores], k=k)


@pytest.mark.parametrize("bad_score", [np.nan, np.inf, -np.inf])
def test_tie_averaged_dcg_keeps_sklearn_score_validation(bad_score):
    with pytest.raises(ValueError):
        _tie_averaged_dcg([1, 0, 1], [0.5, bad_score, 0.1], 3)
    with pytest.raises(ValueError):
        _binary_ndcg([1, 0, 1], [0.5, bad_score, 0.1], k=3)


@pytest.mark.parametrize("bad_labels", [[1.0, np.nan, 0.0], [1.0, np.inf, 0.0]])
def test_tie_averaged_dcg_keeps_sklearn_label_validation(bad_labels):
    with pytest.raises(ValueError):
        _tie_averaged_dcg(bad_labels, [0.5, 0.4, 0.1], 3)


def test_tie_averaged_dcg_keeps_sklearn_shape_and_k_fallbacks():
    with pytest.raises(ValueError):
        _tie_averaged_dcg([1, 0, 1], [0.5, 0.1], 3)
    with pytest.raises(ValueError):
        _tie_averaged_dcg([1], [0.5], 1)
    with pytest.raises(ValueError):
        _tie_averaged_dcg([1, 0, 1], [0.5, 0.2, 0.8], 0)
    assert _tie_averaged_dcg([1, 0, 1], [0.5, 0.2, 0.8], None) == dcg_score([[1, 0, 1]], [[0.5, 0.2, 0.8]], k=None)
