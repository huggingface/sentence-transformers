from __future__ import annotations

import numpy as np
from sklearn.metrics import dcg_score


def _reciprocal_rank(y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray, k: int) -> float:
    """Compute reciprocal rank at k for one query, averaged over all orderings of tied scores.

    Args:
        y_true: Binary relevance labels for the documents.
        y_score: Predicted scores for the documents. Higher scores rank first.
        k: Only consider the top k documents.

    Returns:
        The expected reciprocal rank, or 0.0 if there are no relevant documents in the top k.
    """
    scores = np.asarray(y_score)
    positive_scores = scores[np.asarray(y_true, dtype=bool)]
    if positive_scores.size == 0:
        return 0.0
    if np.isnan(scores).any():
        raise ValueError("Cannot compute reciprocal rank with NaN scores.")

    best_positive_score = positive_scores.max()
    first_rank = 1 + np.count_nonzero(scores > best_positive_score)
    tied_positives = np.count_nonzero(positive_scores == best_positive_score)
    tied_count = np.count_nonzero(scores == best_positive_score)

    rr_score = 0.0
    no_positive_yet = 1.0
    for offset in range(min(tied_count - tied_positives + 1, k - first_rank + 1)):
        positive_probability = tied_positives / (tied_count - offset)
        rr_score += no_positive_yet * positive_probability / (first_rank + offset)
        no_positive_yet *= 1 - positive_probability
    return rr_score


def _tie_averaged_dcg(y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray, k: int) -> float:
    """Compute DCG at k for one query, averaging over tied scores.

    Returns the same value as :func:`sklearn.metrics.dcg_score` called on a single query (except that unsigned
    integer and ``int64`` minimum scores are ranked directly rather than via negation, avoiding sklearn's
    negation wraparound/overflow), without per-call input validation. Inputs that this shortcut does not cover
    fall back to sklearn unchanged.
    """
    gains = np.asarray(y_true)
    scores = np.asarray(y_score)
    if (
        gains.ndim != 1
        or scores.ndim != 1
        or len(gains) != len(scores)
        or len(gains) < 2
        or gains.dtype.kind not in "biuf"
        or scores.dtype.kind not in "iuf"
        or not isinstance(k, (int, np.integer))
        or isinstance(k, bool)
        or k < 1
        or not np.isfinite(scores).all()
        or (gains.dtype.kind == "f" and not np.isfinite(gains).all())
    ):
        return dcg_score([y_true], [y_score], k=k)

    discount = 1 / (np.log(np.arange(len(gains)) + 2) / np.log(2))
    discount[k:] = 0
    discount_cumsum = np.cumsum(discount)

    # Every group of tied scores gets the mean gain of its members, spread over the ranks that the group occupies.
    _, group_ids, group_sizes = np.unique(scores, return_inverse=True, return_counts=True)
    group_gains = (np.bincount(group_ids, weights=gains) / group_sizes)[::-1]
    group_ends = np.cumsum(group_sizes[::-1]) - 1
    group_discounts = np.diff(discount_cumsum[group_ends], prepend=0.0)
    return float((group_gains * group_discounts).sum())


def _binary_ndcg(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    k: int,
    num_positives: int | None = None,
) -> float:
    """Compute NDCG at k for one query with binary relevance, averaging over tied scores.

    Like :func:`sklearn.metrics.ndcg_score` for binary relevance, but ``num_positives`` can account for
    relevant documents that were not retrieved. These contribute to the ideal DCG without needing
    entries in ``y_true`` or ``y_score``.

    Args:
        y_true: Binary relevance labels for the retrieved documents.
        y_score: Predicted scores for the retrieved documents. Higher scores rank first.
        k: Only consider the top k documents.
        num_positives: Total number of known relevant documents, including those not retrieved.
            Defaults to the number of positives in y_true.

    Returns:
        NDCG at k, or 0.0 if no relevant documents are retrieved or k is 0.
    """
    num_retrieved_positives = sum(y_true)
    if num_retrieved_positives == 0 or k == 0:
        return 0.0
    num_positives = max(num_positives or 0, num_retrieved_positives)
    dcg = _tie_averaged_dcg(y_true, y_score, k) if len(y_true) > 1 else y_true[0]
    ideal_dcg = np.sum(1 / np.log2(np.arange(2, min(num_positives, k) + 2)))
    return dcg / ideal_dcg
