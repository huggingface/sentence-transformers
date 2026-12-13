"""Tests for CrossEncoderRerankingEvaluator batched prediction."""

from __future__ import annotations

from math import log2
from unittest.mock import Mock

import numpy as np
import pytest

from sentence_transformers import CrossEncoder
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator


@pytest.mark.parametrize("always_rerank_positives", [True, False])
@pytest.mark.parametrize("at_k", [1, 2, 10])
def test_mrr_ties(always_rerank_positives: bool, at_k: int) -> None:
    model = Mock()
    model.predict.return_value = np.ones(3)
    evaluator = CrossEncoderRerankingEvaluator(
        [{"query": "q", "positive": ["b"], "documents": ["a", "b", "c"]}],
        always_rerank_positives=always_rerank_positives,
        at_k=at_k,
        write_csv=False,
    )
    results = evaluator(model)

    assert results[f"mrr@{at_k}"] == pytest.approx(sum(1 / rank for rank in range(1, min(at_k, 3) + 1)) / 3)
    assert results[f"base_mrr@{at_k}"] == (1 / 2 if at_k >= 2 else 0.0)


@pytest.mark.parametrize("samples_type", [list, np.asarray], ids=["list", "numpy"])
def test_negative_format(reranker_bert_tiny_model: CrossEncoder, monkeypatch, samples_type) -> None:
    """Basic test with 'negative' format produces valid metrics."""
    samples = [
        {
            "query": "What is Python?",
            "positive": ["Python is a programming language"],
            "negative": ["Java is a language", "C++ is fast"],
        },
        {
            "query": "What is the sun?",
            "positive": ["The sun is a star"],
            "negative": ["The moon orbits earth", "Mars is red"],
        },
        {"query": "What is water?", "positive": ["Water is H2O"], "negative": ["Salt is NaCl", "Gold is Au"]},
    ]
    store_metrics = Mock()
    monkeypatch.setattr(reranker_bert_tiny_model.model_card_data, "set_evaluation_metrics", store_metrics)
    evaluator = CrossEncoderRerankingEvaluator(samples_type(samples), name="neg-test")
    results = evaluator(reranker_bert_tiny_model)

    store_metrics.assert_called_once_with(evaluator, results, -1, -1)
    assert "neg-test_map" in results
    assert f"neg-test_mrr@{evaluator.at_k}" in results
    assert f"neg-test_ndcg@{evaluator.at_k}" in results
    for value in results.values():
        assert 0.0 <= value <= 1.0


def test_documents_format(reranker_bert_tiny_model: CrossEncoder, monkeypatch) -> None:
    """Test with 'documents' format produces both base and reranked metrics."""
    samples = [
        {
            "query": "What is Python?",
            "positive": ["Python is a programming language"],
            "documents": ["Java is a language", "Python is a programming language", "C++ is fast"],
        },
        {
            "query": "What is the sun?",
            "positive": ["The sun is a star"],
            "documents": ["The moon orbits earth", "The sun is a star", "Mars is red"],
        },
    ]
    store_metrics = Mock()
    monkeypatch.setattr(reranker_bert_tiny_model.model_card_data, "set_evaluation_metrics", store_metrics)
    evaluator = CrossEncoderRerankingEvaluator(samples, name="doc-test")
    results = evaluator(reranker_bert_tiny_model)

    expected_card_metrics = {}
    for metric in ("map", f"mrr@{evaluator.at_k}", f"ndcg@{evaluator.at_k}"):
        value = results[f"doc-test_{metric}"]
        improvement = value - results[f"doc-test_base_{metric}"]
        expected_card_metrics[f"doc-test_{metric}"] = f"{value:.4f} ({improvement:+.4f})"
    store_metrics.assert_called_once_with(evaluator, expected_card_metrics, -1, -1)
    # Should have both base and reranked metrics
    assert "doc-test_map" in results
    assert "doc-test_base_map" in results
    assert f"doc-test_ndcg@{evaluator.at_k}" in results
    assert f"doc-test_base_ndcg@{evaluator.at_k}" in results


def test_no_relevant_docs_in_documents(reranker_bert_tiny_model: CrossEncoder) -> None:
    """Edge case: positive not in documents list."""
    samples = [
        {"query": "empty", "positive": ["x"], "documents": ["a", "b", "c"]},
    ]
    evaluator = CrossEncoderRerankingEvaluator(samples, name="edge-test")
    results = evaluator(reranker_bert_tiny_model)

    assert f"edge-test_ndcg@{evaluator.at_k}" in results


def test_single_sample(reranker_bert_tiny_model: CrossEncoder) -> None:
    """Single sample still works."""
    samples = [
        {"query": "test", "positive": ["yes"], "negative": ["no"]},
    ]
    evaluator = CrossEncoderRerankingEvaluator(samples, name="single")
    results = evaluator(reranker_bert_tiny_model)

    assert f"single_ndcg@{evaluator.at_k}" in results


def test_string_positive(reranker_bert_tiny_model: CrossEncoder) -> None:
    """Positive as a string (not list) is handled correctly."""
    samples = [
        {"query": "test", "positive": "yes", "negative": ["no", "nope"]},
    ]
    evaluator = CrossEncoderRerankingEvaluator(samples, name="str-pos")
    results = evaluator(reranker_bert_tiny_model)

    assert f"str-pos_ndcg@{evaluator.at_k}" in results


def test_string_negative_matches_list() -> None:
    """A (query, positive, negative) triplet row with string documents scores like the same documents in lists."""
    model = Mock()
    model.predict.return_value = np.array([0.2, 0.9])
    triplet = [{"query": "q", "positive": "yes", "negative": "no"}]
    as_lists = [{"query": "q", "positive": ["yes"], "negative": ["no"]}]

    results = CrossEncoderRerankingEvaluator(triplet, write_csv=False)(model)
    assert model.predict.call_args.args[0] == [["q", "yes"], ["q", "no"]]

    assert results == CrossEncoderRerankingEvaluator(as_lists, write_csv=False)(model)
    assert results["map"] == pytest.approx(0.5)


def test_validation_errors() -> None:
    """Invalid samples raise clear errors."""
    with pytest.raises(ValueError, match="query"):
        CrossEncoderRerankingEvaluator([{"positive": ["a"], "negative": ["b"]}])(None)

    with pytest.raises(ValueError, match="positive"):
        CrossEncoderRerankingEvaluator([{"query": "q", "negative": ["b"]}])(None)

    with pytest.raises(ValueError, match="exactly one"):
        CrossEncoderRerankingEvaluator([{"query": "q", "positive": ["a"]}])(None)

    with pytest.raises(ValueError, match="exactly one"):
        CrossEncoderRerankingEvaluator([{"query": "q", "positive": ["a"], "negative": ["b"], "documents": ["c"]}])(
            None
        )


def test_empty_documents() -> None:
    samples = [
        {"query": "empty", "positive": ["missing"], "documents": []},
        {"query": "found", "positive": ["positive"], "documents": ["positive", "negative"]},
    ]
    model = Mock()
    model.predict.return_value = [1.0, 0.0]

    results = CrossEncoderRerankingEvaluator(samples, always_rerank_positives=False)(model)

    assert results == {
        "map": 0.5,
        "mrr@10": 0.5,
        "ndcg@10": 0.5,
        "base_map": 0.5,
        "base_mrr@10": 0.5,
        "base_ndcg@10": 0.5,
    }
    model.predict.assert_called_once()
    assert model.predict.call_args.args[0] == [["found", "positive"], ["found", "negative"]]


@pytest.mark.parametrize("always_rerank_positives", [False, True])
@pytest.mark.parametrize("at_k", [1, 10])
def test_missing_positives(always_rerank_positives: bool, at_k: int) -> None:
    samples = [{"query": "q", "positive": ["p1", "p2"], "documents": ["n1", "p1", "n2", "n3"]}]
    model = Mock()
    model.predict.return_value = np.array(
        [2.0, 1.0, 0.0, -1.0, -2.0] if always_rerank_positives else [0.0, 1.0, -1.0, -2.0]
    )

    results = CrossEncoderRerankingEvaluator(samples, always_rerank_positives=always_rerank_positives, at_k=at_k)(
        model
    )

    ideal_dcg = 1 + 1 / log2(3) if at_k > 1 else 1
    assert results == pytest.approx(
        {
            "map": 1.0 if always_rerank_positives else 0.5,
            f"mrr@{at_k}": 1.0,
            f"ndcg@{at_k}": 1.0 if always_rerank_positives else 1 / ideal_dcg,
            "base_map": 0.25,
            f"base_mrr@{at_k}": 0.5 if at_k > 1 else 0.0,
            f"base_ndcg@{at_k}": 1 / log2(3) / ideal_dcg if at_k > 1 else 0.0,
        }
    )
    expected_docs = ["p1", "p2", "n1", "n2", "n3"] if always_rerank_positives else samples[0]["documents"]
    model.predict.assert_called_once()
    assert model.predict.call_args.args[0] == [["q", doc] for doc in expected_docs]


@pytest.mark.parametrize("num_positives", [1, 3])
@pytest.mark.parametrize("documents", [["p1"], ["p1", "n1", "n2"]])
def test_unchanged_ranking(num_positives: int, documents: list[str]) -> None:
    positives = [f"p{i}" for i in range(1, num_positives + 1)]
    samples = [{"query": "q", "positive": positives, "documents": documents}]
    model = Mock()
    model.predict.return_value = np.array([3.0, 2.0, 1.0][: len(documents)])

    results = CrossEncoderRerankingEvaluator(samples, always_rerank_positives=False)(model)

    expected = {
        "map": 1.0 / num_positives,
        "mrr@10": 1.0,
        "ndcg@10": 1.0 if num_positives == 1 else 1 / (1 + 1 / log2(3) + 0.5),
    }
    assert results == pytest.approx({**expected, **{f"base_{key}": value for key, value in expected.items()}})


def test_missing_positives_with_tied_scores() -> None:
    samples = [{"query": "q", "positive": ["p1", "p2"], "documents": ["p1", "n1"]}]
    model = Mock()
    model.predict.return_value = np.array([0.0, 0.0])

    results = CrossEncoderRerankingEvaluator(samples, always_rerank_positives=False, at_k=1)(model)

    assert results["map"] == pytest.approx(0.25)
    assert results["mrr@1"] == pytest.approx(0.5)
    assert results["ndcg@1"] == pytest.approx(0.5)


@pytest.mark.parametrize("documents", [["p1"], ["n1", "p1"]])
def test_zero_cutoff(documents: list[str]) -> None:
    samples = [{"query": "q", "positive": ["p1", "p2"], "documents": documents}]
    model = Mock()
    model.predict.return_value = np.arange(len(documents), 0, -1)

    results = CrossEncoderRerankingEvaluator(samples, always_rerank_positives=False, at_k=0)(model)

    for prefix in ("", "base_"):
        assert results[f"{prefix}map"] == pytest.approx(1 / (2 * len(documents)))
        assert results[f"{prefix}mrr@0"] == 0.0
        assert results[f"{prefix}ndcg@0"] == 0.0


@pytest.mark.parametrize("unranked_first", [False, True])
def test_model_card_delta_mixed_formats(unranked_first: bool) -> None:
    # The base_* metrics only cover samples with "documents", so the model card delta must compare
    # against the reranked scores of those same samples, not against samples without a first-stage ranking.
    ranked = {"query": "q1", "positive": ["r1"], "documents": ["r1", "n1"]}
    unranked = {"query": "q2", "positive": ["r2"], "negative": ["n2"]}
    samples = [unranked, ranked] if unranked_first else [ranked, unranked]
    scores = {"r1": 2.0, "n1": 1.0, "r2": 1.0, "n2": 2.0}
    model = Mock()
    model.predict.side_effect = lambda pairs, **kwargs: np.array([scores[doc] for _, doc in pairs])

    results = CrossEncoderRerankingEvaluator(samples, at_k=1, always_rerank_positives=False)(model)

    assert results["mrr@1"] == pytest.approx(0.5)
    assert results["base_mrr@1"] == pytest.approx(1.0)
    model_card_metrics = model.model_card_data.set_evaluation_metrics.call_args.args[1]
    # The ranked query's order is unchanged by reranking, so the delta must be zero rather than -0.5
    assert model_card_metrics["mrr@1"] == "0.5000 (+0.0000)"
    assert model_card_metrics["ndcg@1"] == "0.5000 (+0.0000)"
    # MAP still credits the unranked query (positive at rank 2), but it has no baseline, so it is excluded from the delta
    assert model_card_metrics["map"] == "0.7500 (+0.0000)"


@pytest.mark.parametrize("unranked_first", [False, True])
def test_config_dict_mixed_formats(unranked_first: bool) -> None:
    """always_rerank_positives must be kept in the config whichever sample comes first."""
    ranked = {"query": "q1", "positive": ["r1"], "documents": []}
    unranked = {"query": "q2", "positive": ["r2"], "negative": ["n2"]}
    samples = [unranked, ranked] if unranked_first else [ranked, unranked]
    evaluator = CrossEncoderRerankingEvaluator(samples, at_k=1, always_rerank_positives=False)
    assert evaluator.get_config_dict() == {"at_k": 1, "always_rerank_positives": False}
