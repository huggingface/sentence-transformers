from __future__ import annotations

import importlib.util
import logging
import math
import os
import random
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch import Tensor

from sentence_transformers import CrossEncoder
from sentence_transformers.sentence_transformer.model import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import StaticEmbedding
from sentence_transformers.util import cos_sim, mine_hard_negatives, pairwise_cos_sim

pytest.importorskip("datasets", exc_type=ModuleNotFoundError)

from datasets import Dataset

# Test data
QUERIES = [
    "What is the capital of France?",
    "Who wrote the novel 1984?",
    "What is the largest planet in our solar system?",
    "Who painted the Mona Lisa?",
    "What is the speed of light?",
    "What is the chemical symbol for gold?",
    "Who developed the theory of relativity?",
    "What is the tallest mountain in the world?",
]

PASSAGES = [
    "Paris is the capital of France and one of the most populated cities in Europe.",
    "George Orwell wrote the dystopian novel Nineteen Eighty-Four (1984), which was published in 1949.",
    "Jupiter is the largest planet in our solar system and the fifth planet from the sun.",
    "Leonardo da Vinci painted the Mona Lisa between 1503 and 1519.",
    "The speed of light in vacuum is approximately 299,792,458 meters per second.",
    "The chemical symbol for gold is Au, derived from the Latin word 'Aurum'.",
    "Albert Einstein developed the theory of relativity, which revolutionized our understanding of space, time, and gravity.",
    "Mount Everest is the tallest mountain in the world, with a peak that reaches 8,848 meters (29,029 feet) above sea level.",
    # The following passages can be seen as non-matching negatives
    "Madrid is the capital of Spain and its largest city.",
    "J.K. Rowling wrote the Harry Potter series of fantasy novels.",
    "Saturn is the sixth planet from the Sun and the second-largest in the Solar System.",
    "Vincent van Gogh is famous for his post-impressionist paintings like 'Starry Night'.",
    "Sound travels at approximately 343 meters per second in air at standard temperature and pressure.",
    "The chemical symbol for silver is Ag, derived from the Latin word 'Argentum'.",
    "Isaac Newton formulated the laws of motion and universal gravitation.",
    "K2, also known as Mount Godwin-Austen, is the second-highest mountain in the world.",
]


@pytest.fixture(scope="session")
def queries():
    """Return a list of sample queries."""
    return QUERIES.copy()


@pytest.fixture(scope="session")
def passages():
    """Return a list of sample passages."""
    return PASSAGES.copy()


@pytest.fixture(scope="session")
def dataset(queries, passages):
    """Return a sample dataset with matching queries and passages."""
    return Dataset.from_dict(
        {
            "query": queries,
            "passage": passages[: len(queries)],
        }
    )


@pytest.fixture(scope="session")
def multiple_positive_queries_dataset(queries, passages):
    """Return a sample dataset with multiple matching passages for each query."""
    return Dataset.from_dict(
        {
            "query": queries + queries,
            "passage": [f"Copy {idx}, {passage}" for idx in range(2) for passage in passages[: len(queries)]],
        }
    )


@pytest.fixture(scope="session")
def multiple_positive_passages_dataset(queries, passages):
    """Return a sample dataset with multiple matching passages for each query."""
    return Dataset.from_dict(
        {
            "query": [f"Copy {idx}, {query}" for idx in range(2) for query in queries],
            "passage": passages[: len(queries)] + passages[: len(queries)],
        }
    )


@pytest.fixture(scope="session")
def multiple_positive_dataset(queries, passages):
    """Return a sample dataset with multiple matching passages for each query."""
    return Dataset.from_dict(
        {
            "query": queries + queries,
            "passage": passages[: len(queries)] + passages[: len(queries)],
        }
    )


def test_basic_functionality(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test the basic functionality with default parameters."""
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(dataset=dataset, model=model, verbose=False)

    # Check that the output has expected columns
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names

    # Should have same number of rows as input (or more if multiple negatives)
    assert len(result) >= len(dataset)


def test_column_names(
    queries: list[str], passages: list[str], static_retrieval_mrl_en_v1_model: SentenceTransformer
) -> None:
    """Test specifying custom column names."""
    model = static_retrieval_mrl_en_v1_model
    renamed_dataset = Dataset.from_dict({"question": queries, "answer": passages[: len(queries)]})

    result = mine_hard_negatives(
        dataset=renamed_dataset,
        model=model,
        anchor_column_name="question",
        positive_column_name="answer",
        verbose=False,
    )

    # Check that the output has expected columns
    assert "question" in result.column_names
    assert "answer" in result.column_names
    assert "negative" in result.column_names


def test_fully_custom_column_names(
    queries: list[str], passages: list[str], static_retrieval_mrl_en_v1_model: SentenceTransformer
):
    """Test dataset with completely different column names."""
    model = static_retrieval_mrl_en_v1_model
    # Create dataset with completely custom column names
    custom_dataset = Dataset.from_dict({"user_question": queries, "system_response": passages[: len(queries)]})

    # Test with custom column names
    result = mine_hard_negatives(
        dataset=custom_dataset,
        model=model,
        anchor_column_name="user_question",
        positive_column_name="system_response",
        verbose=False,
    )

    # Should preserve custom column names in output
    assert "user_question" in result.column_names
    assert "system_response" in result.column_names
    assert "negative" in result.column_names

    # Test output_format with custom column names
    result_ntuple = mine_hard_negatives(
        dataset=custom_dataset,
        model=model,
        anchor_column_name="user_question",
        positive_column_name="system_response",
        num_negatives=2,
        output_format="n-tuple",
        verbose=False,
    )

    # Should preserve custom column names with n-tuple format
    assert "user_question" in result_ntuple.column_names
    assert "system_response" in result_ntuple.column_names
    assert "negative_1" in result_ntuple.column_names
    assert "negative_2" in result_ntuple.column_names


@pytest.mark.parametrize("as_dataset_column", [False, True], ids=["list", "dataset_column"])
def test_separate_corpus(
    dataset: Dataset,
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    passages: list[str],
    as_dataset_column: bool,
) -> None:
    """Test using a separate corpus for negative mining."""
    model = static_retrieval_mrl_en_v1_model
    extra_passages = passages[len(dataset) :]
    corpus = Dataset.from_dict({"passages": extra_passages})["passages"] if as_dataset_column else extra_passages
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        corpus=corpus,
        verbose=False,
    )

    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names

    negatives = result["negative"]
    assert any(neg in extra_passages for neg in negatives), "No negatives found in the separate corpus."


def test_cross_encoder(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, reranker_bert_tiny_model: CrossEncoder
) -> None:
    """Test using a cross-encoder for rescoring."""
    model = static_retrieval_mrl_en_v1_model
    cross_encoder = reranker_bert_tiny_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        cross_encoder=cross_encoder,
        max_score=0.8,
        verbose=False,
    )

    # Should still have the basic expected structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names


def test_cross_encoder_detailed(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, reranker_bert_tiny_model: CrossEncoder
) -> None:
    """Test using a cross-encoder with different parameters."""
    model = static_retrieval_mrl_en_v1_model
    cross_encoder = reranker_bert_tiny_model
    # Test with cross-encoder and various filtering parameters
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        cross_encoder=cross_encoder,
        range_min=1,
        max_score=0.7,
        min_score=0.2,
        num_negatives=2,
        output_format="n-tuple",
        verbose=False,
    )

    # Should have the expected structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative_1" in result.column_names
    assert "negative_2" in result.column_names


def test_cross_encoder_with_multiple_positives_non_faiss(
    multiple_positive_dataset: Dataset,
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    reranker_bert_tiny_model: CrossEncoder,
) -> None:
    model = static_retrieval_mrl_en_v1_model
    cross_encoder = reranker_bert_tiny_model

    result = mine_hard_negatives(
        dataset=multiple_positive_dataset,
        model=model,
        cross_encoder=cross_encoder,
        max_score=0.9,
        num_negatives=2,
        verbose=False,
    )

    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names
    assert len(result) > 0


def test_cross_encoder_rescores_with_only_min_score(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, reranker_bert_tiny_model: CrossEncoder
) -> None:
    """min_score is a score filter too, so it must filter on the CrossEncoder scores rather than the bi-encoder ones."""
    cross_encoder = reranker_bert_tiny_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=static_retrieval_mrl_en_v1_model,
        cross_encoder=cross_encoder,
        min_score=-1e9,  # Keeps every candidate, so only the source of the scores is under test
        output_format="triplet",
        output_scores=True,
        verbose=False,
    )
    assert result

    reported = [row["scores"] for row in result]
    expected_positive = cross_encoder.predict(list(zip(result["query"], result["passage"])))
    expected_negative = cross_encoder.predict(list(zip(result["query"], result["negative"])))
    assert [pos for pos, _ in reported] == pytest.approx(expected_positive.tolist(), rel=1e-4, abs=1e-4)
    assert [neg for _, neg in reported] == pytest.approx(expected_negative.tolist(), rel=1e-4, abs=1e-4)


def test_min_score_preserves_random_candidate_pool(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = []
    for min_score in (None, -1.0):
        monkeypatch.setattr(random, "sample", random.Random(0).sample)
        results.append(
            mine_hard_negatives(
                dataset=dataset,
                model=static_retrieval_mrl_en_v1_model,
                min_score=min_score,
                sampling_strategy="random",
                verbose=False,
            )
        )

    assert results[0].to_dict() == results[1].to_dict()


def test_range_parameters(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test range_min and range_max parameters."""
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        range_min=1,  # Skip the first (closest) match
        range_max=4,  # Only consider top 4 matches
        verbose=False,
    )

    # Output should still have the expected structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names


def test_score_filters(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test max_score and min_score parameters."""
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        max_score=0.8,  # Only consider candidates with score <= 0.8
        min_score=0.1,  # Only consider candidates with score >= 0.1
        verbose=False,
    )

    # Output should still have the expected structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names


def test_margin_parameters(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test absolute_margin and relative_margin parameters."""
    model = static_retrieval_mrl_en_v1_model
    # Test absolute_margin
    result_abs = mine_hard_negatives(
        dataset=dataset,
        model=model,
        absolute_margin=0.1,  # Negative must be at least 0.1 less similar than positive
        verbose=False,
    )

    # Test relative_margin
    result_rel = mine_hard_negatives(
        dataset=dataset,
        model=model,
        relative_margin=0.05,  # Negative must be at most 95% as similar as positive
        verbose=False,
    )

    # Both should have expected structure
    assert "negative" in result_abs.column_names
    assert "negative" in result_rel.column_names


def test_num_negatives(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test num_negatives parameter."""
    model = static_retrieval_mrl_en_v1_model
    num_neg = 2
    result = mine_hard_negatives(
        dataset=dataset, model=model, num_negatives=num_neg, output_format="n-tuple", verbose=False
    )

    # Should have negative_1 and negative_2 columns
    for i in range(1, num_neg + 1):
        assert f"negative_{i}" in result.column_names

    # Should not have negative_3 column
    assert f"negative_{num_neg + 1}" not in result.column_names


def test_sampling_strategies(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test different sampling strategies."""
    model = static_retrieval_mrl_en_v1_model
    # Test 'top' strategy
    result_top = mine_hard_negatives(dataset=dataset, model=model, sampling_strategy="top", verbose=False)

    # Test 'random' strategy
    result_random = mine_hard_negatives(dataset=dataset, model=model, sampling_strategy="random", verbose=False)

    # Both should have expected structure
    assert "negative" in result_top.column_names
    assert "negative" in result_random.column_names


def test_prompts(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test query_prompt and corpus_prompt parameters."""
    model = static_retrieval_mrl_en_v1_model
    query_prompt = "query: "
    corpus_prompt = "passage: "

    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        query_prompt=query_prompt,
        corpus_prompt=corpus_prompt,
        verbose=False,
    )

    # Should still have the expected structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names


def test_include_positives(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test include_positives parameter."""
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset, model=model, include_positives=True, output_format="triplet", verbose=False
    )

    # Should use n-tuple format (as enforced by include_positives=True)
    assert "negative_1" in result.column_names


@pytest.mark.parametrize("include_positives", [False, True])
@pytest.mark.parametrize(
    "mining_kwargs",
    [
        {},
        {"range_min": 1},
        {"range_max": 5},
        {"max_score": 0.8},
        {"min_score": 0.5},
        {"absolute_margin": 0.1},
        {"relative_margin": 0.05},
        {"margin": 0.1},
        {"sampling_strategy": "random"},
    ],
)
def test_include_positives_warning(
    dataset: Dataset,
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    caplog: pytest.LogCaptureFixture,
    include_positives: bool,
    mining_kwargs: dict[str, float | int | str],
) -> None:
    with caplog.at_level(logging.WARNING, logger="sentence_transformers.util.hard_negatives"):
        mine_hard_negatives(
            dataset=dataset,
            model=static_retrieval_mrl_en_v1_model,
            include_positives=include_positives,
            output_format="n-tuple",
            verbose=False,
            **mining_kwargs,
        )

    assert ("may still discard the positive values" in caplog.text) == (include_positives and bool(mining_kwargs))


def test_include_positives_with_labeled_formats(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer
) -> None:
    """Test include_positives with labeled pair and list formats."""
    model = static_retrieval_mrl_en_v1_model
    # Test with labeled-pair format
    result_pair = mine_hard_negatives(
        dataset=dataset,
        model=model,
        include_positives=True,
        output_format="labeled-pair",
        verbose=False,
    )

    # Should have expected structure
    assert "query" in result_pair.column_names
    assert "passage" in result_pair.column_names
    assert "negative_1" in result_pair.column_names
    assert "negative_3" in result_pair.column_names

    # First label in each row should be 1 (positive)
    for positive, negative_1 in zip(result_pair["passage"], result_pair["negative_1"]):
        assert positive == negative_1

    # Test with labeled-list format
    result_list = mine_hard_negatives(
        dataset=dataset,
        model=model,
        include_positives=True,
        output_format="labeled-list",
        verbose=False,
    )

    # Should have expected structure
    assert "query" in result_list.column_names
    assert "passage" in result_list.column_names
    assert "negative_1" in result_list.column_names
    assert "negative_3" in result_list.column_names

    # First label in each row should be 1 (positive)
    # Note that this isn't necessarily the case, sometimes there's predicted negatives with higher
    # similarity scores than the positive, but our documents are quite distinct here
    for positive, negative_1 in zip(result_list["passage"], result_list["negative_1"]):
        assert positive == negative_1


def test_output_formats(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test all output_format options."""
    model = static_retrieval_mrl_en_v1_model

    # Test triplet format without scores (default)
    result_triplet = mine_hard_negatives(dataset=dataset, model=model, output_format="triplet", verbose=False)
    assert "query" in result_triplet.column_names
    assert "passage" in result_triplet.column_names
    assert "negative" in result_triplet.column_names
    # No score-related columns by default
    assert "positive_score" not in result_triplet.column_names
    assert "negative_score" not in result_triplet.column_names
    assert "scores" not in result_triplet.column_names
    assert len(result_triplet.column_names) == 3

    # Test triplet format with scores
    result_triplet_scores = mine_hard_negatives(
        dataset=dataset, model=model, output_format="triplet", output_scores=True, verbose=False
    )
    assert "query" in result_triplet_scores.column_names
    assert "passage" in result_triplet_scores.column_names
    assert "negative" in result_triplet_scores.column_names
    # Scores are exposed via a single `scores` column as [pos, neg]
    assert "positive_score" not in result_triplet_scores.column_names
    assert "negative_score" not in result_triplet_scores.column_names
    assert "scores" in result_triplet_scores.column_names
    assert len(result_triplet_scores.column_names) == 4

    # Verify scores are lists of numeric values [positive_score, negative_score]
    if len(result_triplet_scores) > 0:
        for score_list in result_triplet_scores["scores"]:
            assert isinstance(score_list, list)
            assert len(score_list) == 2
            assert all(isinstance(score, (int, float)) for score in score_list)

    # Test n-tuple format without scores (default)
    result_ntuple = mine_hard_negatives(
        dataset=dataset, model=model, num_negatives=2, output_format="n-tuple", verbose=False
    )
    assert "query" in result_ntuple.column_names
    assert "passage" in result_ntuple.column_names
    assert "negative_1" in result_ntuple.column_names
    assert "negative_2" in result_ntuple.column_names
    assert "score" not in result_ntuple.column_names
    assert "scores" not in result_ntuple.column_names

    # Test n-tuple format with scores
    result_ntuple_scores = mine_hard_negatives(
        dataset=dataset, model=model, num_negatives=2, output_format="n-tuple", output_scores=True, verbose=False
    )
    assert "query" in result_ntuple_scores.column_names
    assert "passage" in result_ntuple_scores.column_names
    assert "negative_1" in result_ntuple_scores.column_names
    assert "negative_2" in result_ntuple_scores.column_names
    # Unified `scores` column: [pos_score, neg1_score, neg2_score]
    assert "score" not in result_ntuple_scores.column_names
    assert "scores" in result_ntuple_scores.column_names

    # Verify scores are lists of expected length (1 positive + num_negatives)
    if len(result_ntuple_scores) > 0:
        for score_list in result_ntuple_scores["scores"]:
            assert isinstance(score_list, list)
            assert len(score_list) == 3
            assert all(isinstance(score, (int, float)) for score in score_list)

    # Test n-tuple-scores format
    result_scores = mine_hard_negatives(
        dataset=dataset, model=model, num_negatives=2, output_format="n-tuple-scores", verbose=False
    )
    assert "query" in result_scores.column_names
    assert "passage" in result_scores.column_names
    assert "negative_1" in result_scores.column_names
    assert "negative_2" in result_scores.column_names
    # Deprecated alias should behave like n-tuple + output_scores
    assert "score" not in result_scores.column_names
    assert "scores" in result_scores.column_names

    # Verify scores are lists of expected length (1 positive + num_negatives)
    assert all(len(score) == 3 for score in result_scores["scores"])

    # Test labeled-pair format without scores (default)
    result_pair = mine_hard_negatives(dataset=dataset, model=model, output_format="labeled-pair", verbose=False)
    assert "query" in result_pair.column_names
    assert "passage" in result_pair.column_names
    assert "label" in result_pair.column_names
    assert "score" not in result_pair.column_names
    assert len(result_pair.column_names) == 3

    # Test labeled-pair format with scores
    result_pair_scores = mine_hard_negatives(
        dataset=dataset, model=model, output_format="labeled-pair", output_scores=True, verbose=False
    )
    assert "query" in result_pair_scores.column_names
    assert "passage" in result_pair_scores.column_names
    # When output_scores=True we expose scores and drop labels
    assert "label" not in result_pair_scores.column_names
    assert "score" in result_pair_scores.column_names
    assert len(result_pair_scores.column_names) == 3

    # Verify labels are 0 or 1
    labels = set(result_pair["label"])
    assert labels == {0, 1}

    # Verify scores are numeric values
    if len(result_pair_scores) > 0:
        assert all(isinstance(score, (int, float)) for score in result_pair_scores["score"])

    # Test labeled-list format without scores (default)
    result_list = mine_hard_negatives(dataset=dataset, model=model, output_format="labeled-list", verbose=False)
    assert "query" in result_list.column_names
    assert "passage" in result_list.column_names
    assert "labels" in result_list.column_names
    assert "scores" not in result_list.column_names
    assert len(result_list.column_names) == 3

    # Test labeled-list format with scores
    result_list_scores = mine_hard_negatives(
        dataset=dataset, model=model, output_format="labeled-list", output_scores=True, verbose=False
    )
    assert "query" in result_list_scores.column_names
    assert "passage" in result_list_scores.column_names
    # With scores we replace labels by scores
    assert "labels" not in result_list_scores.column_names
    assert "scores" in result_list_scores.column_names
    assert len(result_list_scores.column_names) == 3

    # Verify each item in 'passage' is a list
    assert all(isinstance(p, list) for p in result_list["passage"])

    # Verify each item in 'labels' is a list with first element 1 (positive) and others 0 (negative)
    for label_list in result_list["labels"]:
        assert isinstance(label_list, list)
        assert label_list[0] == 1
        assert all(label == 0 for label in label_list[1:])

    # Verify each item in 'scores' is a list with numeric values
    if len(result_list_scores) > 0:
        for score_list in result_list_scores["scores"]:
            assert isinstance(score_list, list)
            assert all(isinstance(score, (int, float)) for score in score_list)


def _compute_similarity(model: SentenceTransformer, query: str, passage: str) -> float:
    """Compute similarity between a single query and passage using the model.

    This helper mirrors the internal scoring logic in `mine_hard_negatives` by
    encoding the query and passage with the dedicated query/document encoders
    and then using `similarity_pairwise`.
    """

    query_emb = model.encode_query([query], normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
    passage_emb = model.encode_document(
        [passage], normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False
    )
    return model.similarity_pairwise(query_emb, passage_emb).item()


@pytest.mark.parametrize(
    "test_dataset",
    [
        "dataset",
        "multiple_positive_dataset",
        "multiple_positive_queries_dataset",
        "multiple_positive_passages_dataset",
    ],
)
def test_triplet_output_scores_match_similarity(
    request: pytest.FixtureRequest, static_retrieval_mrl_en_v1_model: SentenceTransformer, test_dataset: str
) -> None:
    """Verify that triplet scores match recomputed query-positive/negative similarity.

    We validate both the simple dataset and the multiple-positive dataset to
    ensure that score indexing remains correct when queries have more than
    one positive passage.
    """

    dataset = request.getfixturevalue(test_dataset)
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        output_format="triplet",
        output_scores=True,
        num_negatives=2,
        verbose=False,
    )
    assert result

    for row in result:
        pos_score_reported, neg_score_reported = row["scores"]

        pos_score_actual = _compute_similarity(model, row["query"], row["passage"])
        neg_score_actual = _compute_similarity(model, row["query"], row["negative"])

        assert pos_score_reported == pytest.approx(pos_score_actual, rel=1e-5, abs=1e-5)
        assert neg_score_reported == pytest.approx(neg_score_actual, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize(
    "test_dataset",
    [
        "dataset",
        "multiple_positive_dataset",
        "multiple_positive_queries_dataset",
        "multiple_positive_passages_dataset",
    ],
)
def test_n_tuple_output_scores_match_similarity(
    request: pytest.FixtureRequest, static_retrieval_mrl_en_v1_model: SentenceTransformer, test_dataset: str
) -> None:
    """Verify that n-tuple scores match recomputed query-positive/negatives similarity.

    Runs over both the single- and multiple-positive datasets.
    """

    dataset = request.getfixturevalue(test_dataset)
    model = static_retrieval_mrl_en_v1_model
    num_negatives = 2
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        num_negatives=num_negatives,
        output_format="n-tuple",
        output_scores=True,
        verbose=False,
    )
    assert result

    for row in result:
        scores = row["scores"]
        assert len(scores) == 1 + num_negatives

        # Positive
        pos_score_reported = scores[0]
        pos_score_actual = _compute_similarity(model, row["query"], row["passage"])
        assert pos_score_reported == pytest.approx(pos_score_actual, rel=1e-5, abs=1e-5)

        # Negatives
        for i in range(num_negatives):
            neg_col = f"negative_{i + 1}"
            neg_score_reported = scores[i + 1]
            neg_score_actual = _compute_similarity(model, row["query"], row[neg_col])
            assert neg_score_reported == pytest.approx(neg_score_actual, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize(
    "test_dataset",
    [
        "dataset",
        "multiple_positive_dataset",
        "multiple_positive_queries_dataset",
        "multiple_positive_passages_dataset",
    ],
)
def test_n_tuple_scores_alias_output_scores_match_similarity(
    request: pytest.FixtureRequest, static_retrieval_mrl_en_v1_model: SentenceTransformer, test_dataset: str
) -> None:
    """Verify that n-tuple-scores (deprecated alias) exposes correct similarity scores.

    Runs over both the single- and multiple-positive datasets.
    """

    dataset = request.getfixturevalue(test_dataset)
    model = static_retrieval_mrl_en_v1_model
    num_negatives = 2
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        num_negatives=num_negatives,
        output_format="n-tuple-scores",
        verbose=False,
    )
    assert result

    for row in result:
        scores = row["scores"]
        assert len(scores) == 1 + num_negatives

        pos_score_reported = scores[0]
        pos_score_actual = _compute_similarity(model, row["query"], row["passage"])
        assert pos_score_reported == pytest.approx(pos_score_actual, rel=1e-5, abs=1e-5)

        for i in range(num_negatives):
            neg_col = f"negative_{i + 1}"
            neg_score_reported = scores[i + 1]
            neg_score_actual = _compute_similarity(model, row["query"], row[neg_col])
            assert neg_score_reported == pytest.approx(neg_score_actual, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize(
    "test_dataset",
    [
        "dataset",
        "multiple_positive_dataset",
        "multiple_positive_queries_dataset",
        "multiple_positive_passages_dataset",
    ],
)
def test_labeled_pair_output_scores_match_similarity(
    request: pytest.FixtureRequest, static_retrieval_mrl_en_v1_model: SentenceTransformer, test_dataset: str
) -> None:
    """Verify that labeled-pair scores match recomputed query-passage similarity.

    Runs over both the single- and multiple-positive datasets.
    """

    dataset = request.getfixturevalue(test_dataset)
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        output_format="labeled-pair",
        output_scores=True,
        verbose=False,
    )
    assert result

    for row in result:
        score_reported = row["score"]
        score_actual = _compute_similarity(model, row["query"], row["passage"])
        assert score_reported == pytest.approx(score_actual, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize(
    "test_dataset",
    [
        "dataset",
        "multiple_positive_dataset",
        "multiple_positive_queries_dataset",
        "multiple_positive_passages_dataset",
    ],
)
def test_labeled_list_output_scores_match_similarity(
    request: pytest.FixtureRequest, static_retrieval_mrl_en_v1_model: SentenceTransformer, test_dataset: str
) -> None:
    """Verify that labeled-list scores match recomputed query-passage similarity for all items.

    Runs over both the single- and multiple-positive datasets.
    """

    dataset = request.getfixturevalue(test_dataset)
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        output_format="labeled-list",
        output_scores=True,
        verbose=False,
    )
    assert result

    for row in result:
        query = row["query"]
        passages = row["passage"]
        scores = row["scores"]

        assert len(passages) == len(scores)

        for passage, score_reported in zip(passages, scores):
            score_actual = _compute_similarity(model, query, passage)
            assert score_reported == pytest.approx(score_actual, rel=1e-5, abs=1e-5)


def test_batch_size(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test batch_size parameter."""
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        batch_size=2,  # Small batch size for testing
        verbose=False,
    )

    # Should still produce expected output
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names


@pytest.mark.skipif(importlib.util.find_spec("faiss") is None, reason="faiss not installed")
def test_faiss(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test use_faiss parameter."""
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        use_faiss=True,
        faiss_batch_size=2,  # Small batch size for testing
        verbose=False,
    )

    # Should still produce expected output
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names

    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        use_faiss=True,
        faiss_batch_size=2,  # Small batch size for testing
        verbose=False,
    )

    # Should still produce expected output
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names


@pytest.mark.parametrize("similarity_fn_name", ["euclidean", "manhattan"])
def test_faiss_rejects_distance_metrics(dataset: Dataset, similarity_fn_name: str) -> None:
    model = SimpleNamespace(similarity_fn_name=similarity_fn_name)
    with pytest.raises(ValueError, match=f"use_faiss=False.*{similarity_fn_name}"):
        mine_hard_negatives(dataset, model, use_faiss=True)


@pytest.mark.parametrize(
    ("similarity_fn_name", "use_faiss", "expected_negative", "expected_scores"),
    [
        ("cosine", False, "aligned", [1.0, 1.0]),
        ("cosine", True, "aligned", [1.0, 1.0]),
        ("dot", False, "near", [20.0, 12.0]),
        ("dot", True, "near", [20.0, 12.0]),
        ("euclidean", False, "near", [-1.0, -math.sqrt(2)]),
        ("manhattan", False, "near", [-1.0, -2.0]),
    ],
)
def test_mining_respects_similarity_fn(
    similarity_fn_name: str, use_faiss: bool, expected_negative: str, expected_scores: list[float]
) -> None:
    if use_faiss:
        pytest.importorskip("faiss")
    tokenizer = Tokenizer(WordLevel({"query": 0, "positive": 1, "aligned": 2, "near": 3}))
    weights = torch.tensor([[4.0, 0.0], [5.0, 0.0], [1.0, 0.0], [3.0, 1.0]])
    model = SentenceTransformer(
        modules=[StaticEmbedding(tokenizer, embedding_weights=weights)],
        similarity_fn_name=similarity_fn_name,
        device="cpu",
    )
    result = mine_hard_negatives(
        dataset=Dataset.from_dict({"query": ["query"], "positive": ["positive"]}),
        model=model,
        corpus=["aligned", "near"],
        num_negatives=1,
        output_scores=True,
        use_faiss=use_faiss,
        verbose=False,
    )
    assert result[0]["negative"] == expected_negative
    assert result[0]["scores"] == pytest.approx(expected_scores)


def test_non_faiss_batched_search_matches_single_batch(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that batching the non-FAISS similarity search splits the queries and does not change the mined negatives."""
    model = static_retrieval_mrl_en_v1_model
    model.similarity_fn_name  # noqa: B018 (trigger lazy init of _similarity)
    original_similarity = model._similarity
    chunk_sizes = []

    def similarity_spy(embeddings1, embeddings2):
        chunk_sizes.append(len(embeddings1))
        return original_similarity(embeddings1, embeddings2)

    monkeypatch.setattr(model, "_similarity", similarity_spy)

    # faiss_batch_size=3 splits the 8 queries into uneven batches (3, 3, 2), 100 is a single batch
    results = []
    for faiss_batch_size, expected_chunk_sizes in ((3, [3, 3, 2]), (100, [8])):
        chunk_sizes.clear()
        results.append(
            mine_hard_negatives(
                dataset=dataset,
                model=model,
                num_negatives=2,
                range_max=3,
                output_format="n-tuple",
                output_scores=True,
                faiss_batch_size=faiss_batch_size,
                verbose=False,
            )
        )
        assert chunk_sizes == expected_chunk_sizes
    batched, single = results

    assert batched.column_names == single.column_names
    for column in batched.column_names:
        if column == "scores":
            for batched_scores, single_scores in zip(batched[column], single[column]):
                assert batched_scores == pytest.approx(single_scores, rel=1e-6, abs=1e-7)
        else:
            assert batched[column] == single[column]


def test_cache(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, tmp_path: Path) -> None:
    """Test cache_folder parameter."""
    model = static_retrieval_mrl_en_v1_model
    cache_dir = os.path.join(tmp_path, "embeddings_cache")

    # First run should create cache
    result1 = mine_hard_negatives(dataset=dataset, model=model, cache_folder=cache_dir, verbose=False)

    # Check that cache files were created
    cache_files = os.listdir(cache_dir)
    assert len(cache_files) > 0
    assert any("query_embeddings" in f for f in cache_files)
    assert any("corpus_embeddings" in f for f in cache_files)

    # Second run should use cache
    result2 = mine_hard_negatives(dataset=dataset, model=model, cache_folder=cache_dir, verbose=False)

    # Results should be the same
    assert len(result1) == len(result2)


def test_cache_respects_prompt(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, tmp_path: Path
) -> None:
    """The cache key must incorporate the prompt arguments, so a different `query_prompt`
    produces its own cache file rather than silently reusing embeddings computed with a different prompt."""
    model = static_retrieval_mrl_en_v1_model
    cache_dir = os.path.join(tmp_path, "embeddings_cache")

    mine_hard_negatives(
        dataset=dataset,
        model=model,
        cache_folder=cache_dir,
        query_prompt="Represent this question for retrieval: ",
        verbose=False,
    )
    query_files_a = {f for f in os.listdir(cache_dir) if f.startswith("query_embeddings")}

    mine_hard_negatives(
        dataset=dataset,
        model=model,
        cache_folder=cache_dir,
        query_prompt="Represent this statement for retrieval: ",
        verbose=False,
    )
    query_files_b = {f for f in os.listdir(cache_dir) if f.startswith("query_embeddings")}

    # A second, distinct query_prompt must add a new cache file, not reuse the first prompt's.
    assert query_files_a != query_files_b
    assert query_files_a.issubset(query_files_b)


def test_multiple_positives_per_query(
    queries: list[str],
    passages: list[str],
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    capsys: pytest.CaptureFixture,
):
    """Test dataset with multiple positives per query."""
    model = static_retrieval_mrl_en_v1_model
    # Create dataset with duplicate queries
    queries_dup = queries[:3] + queries[:2]
    passages_dup = passages[:3] + passages[5:7]  # Different positives for repeated queries

    dataset_dup = Dataset.from_dict({"query": queries_dup, "passage": passages_dup})

    result = mine_hard_negatives(dataset=dataset_dup, model=model, range_max=3, verbose=False)
    assert capsys.readouterr().out == ""

    # Should still have expected structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names

    # Should handle the duplicates correctly
    assert len(result) >= len(dataset_dup)


@pytest.mark.parametrize("dataset_format", ["numpy", "pandas", "torch"])
def test_formatted_dataset(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, dataset_format: str
) -> None:
    model = static_retrieval_mrl_en_v1_model
    expected = mine_hard_negatives(dataset, model, output_scores=True, verbose=False)
    result = mine_hard_negatives(dataset.with_format(dataset_format), model, output_scores=True, verbose=False)
    assert result.to_dict() == expected.to_dict()


def test_custom_dataset_transform(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    rng = random.Random(42)

    def augment(batch):
        return {name: [text + rng.choice([" short", " long"]) for text in texts] for name, texts in batch.items()}

    transformed = dataset.with_transform(augment)
    materialized = Dataset.from_dict({name: list(transformed[name][:]) for name in dataset.column_names})
    model = static_retrieval_mrl_en_v1_model
    expected = mine_hard_negatives(materialized, model, output_scores=True, verbose=False)
    rng.seed(42)
    result = mine_hard_negatives(transformed, model, output_scores=True, verbose=False)
    assert result.to_dict() == expected.to_dict()


@pytest.mark.parametrize("output_format", ["triplet", "n-tuple"])
@pytest.mark.parametrize("output_scores", [False, True])
@pytest.mark.parametrize("num_negatives", [3, 4])
def test_uneven_positives_match_expected_rows(
    queries: list[str],
    passages: list[str],
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    output_format: str,
    output_scores: bool,
    num_negatives: int,
) -> None:
    model = static_retrieval_mrl_en_v1_model
    queries_dup = queries[:3] + queries[:2] + queries[:1] + queries[:1]
    passages_dup = passages[:6] + passages[:1]
    dataset_dup = Dataset.from_dict({"query": queries_dup, "passage": passages_dup})

    result = mine_hard_negatives(
        dataset=dataset_dup,
        model=model,
        num_negatives=num_negatives,
        range_max=num_negatives,
        output_format=output_format,
        output_scores=output_scores,
        verbose=False,
    )

    query_embeddings = model.encode_query(queries[:3], normalize_embeddings=True)
    passage_embeddings = model.encode_document(passages[:6], normalize_embeddings=True)
    similarities = model.similarity(query_embeddings, passage_embeddings).tolist()
    positives_per_query = defaultdict(list)
    for query, positive in dict.fromkeys(zip(queries_dup, passages_dup)):
        positives_per_query[query].append(positive)

    expected = []
    for query, scores in zip(queries[:3], similarities):
        scores = dict(zip(passages[:6], scores))
        negatives = sorted(
            (passage for passage in scores if passage not in positives_per_query[query]),
            key=scores.get,
            reverse=True,
        )[:num_negatives]
        for positive in positives_per_query[query]:
            row = {"query": query, "passage": positive}
            if output_format == "triplet":
                expected.extend(
                    {**row, "negative": negative, "scores": [scores[positive], scores[negative]]}
                    for negative in negatives
                )
            elif len(negatives) == num_negatives:
                expected.append(
                    {
                        **row,
                        **{f"negative_{i}": negative for i, negative in enumerate(negatives, start=1)},
                        "scores": [scores[positive]] + [scores[negative] for negative in negatives],
                    }
                )

    assert len(result) == len(expected)
    for row, expected_row in zip(result, expected):
        expected_scores = expected_row.pop("scores")
        if output_scores:
            assert row.pop("scores") == pytest.approx(expected_scores, abs=1e-5)
        assert row == expected_row


@pytest.mark.skipif(importlib.util.find_spec("faiss") is None, reason="faiss not installed")
def test_faiss_multiple_positives_matches_non_faiss(
    queries: list[str], passages: list[str], static_retrieval_mrl_en_v1_model: SentenceTransformer
) -> None:
    """FAISS and non-FAISS paths must mine the same number of negatives when queries have multiple positives.

    Regression test for the FAISS branch requesting only ``range_max + 1`` candidates from
    ``index.search`` instead of ``range_max + max_positives`` (as the non-FAISS ``torch.topk`` sibling
    does). With 2+ positives per query the FAISS path retrieved too few candidates and could mine fewer
    negatives than the non-FAISS path for the same input. This crosses ``use_faiss=True`` with the
    multi-positive case, which neither ``test_faiss`` nor ``test_multiple_positives_per_query`` covered.
    """
    model = static_retrieval_mrl_en_v1_model
    # Duplicate queries with different positives -> repeated queries have multiple positives (max_positives == 2).
    queries_dup = queries[:3] + queries[:2]
    passages_dup = passages[:3] + passages[5:7]
    dataset_dup = Dataset.from_dict({"query": queries_dup, "passage": passages_dup})

    # num_negatives must reach into the tail of the candidate pool (num_negatives == range_max), otherwise the
    # missing candidates are never selected and the assertion below passes even without the fix.
    kwargs = dict(dataset=dataset_dup, model=model, num_negatives=3, range_max=3, faiss_batch_size=2, verbose=False)
    faiss_result = mine_hard_negatives(use_faiss=True, **kwargs)
    non_faiss_result = mine_hard_negatives(use_faiss=False, **kwargs)

    # The invariant the fix restores: both paths mine the same number of negatives for the same input
    # (default "triplet" output_format yields one negative per row, so len == number of mined negatives).
    assert len(faiss_result) == len(non_faiss_result)


@pytest.mark.skipif(importlib.util.find_spec("faiss") is None, reason="faiss not installed")
@pytest.mark.parametrize("range_max", [3, 10])
def test_faiss_corpus_smaller_than_k(
    queries: list[str], passages: list[str], static_retrieval_mrl_en_v1_model: SentenceTransformer, range_max: int
) -> None:
    """Candidates must never include a query's own positives when ``k`` exceeds the corpus size.

    FAISS pads short result sets with index -1 and score -3.4e38. The score survives the -inf filters and
    the index resolves to the last corpus entry, so the final document could be mined as a negative for
    every query, including for the query it is a positive of.
    """
    model = static_retrieval_mrl_en_v1_model
    corpus = passages[:4]
    # The first query has two positives (max_positives == 2), so k = range_max + 2 overruns the 4 document corpus.
    queries_dup = queries[:3] + queries[:1]
    passages_dup = [passages[0], passages[1], passages[2], passages[3]]
    dataset_dup = Dataset.from_dict({"query": queries_dup, "passage": passages_dup})

    result = mine_hard_negatives(
        dataset=dataset_dup,
        model=model,
        corpus=corpus,
        num_negatives=3,
        range_max=range_max,
        use_faiss=True,
        faiss_batch_size=2,
        verbose=False,
    )

    positives_per_query = defaultdict(set)
    for query, positive in zip(dataset_dup["query"], dataset_dup["passage"]):
        positives_per_query[query].add(positive)

    for row in result:
        assert row["negative"] != row["passage"]
        assert row["negative"] not in positives_per_query[row["query"]]


@pytest.mark.skipif(importlib.util.find_spec("faiss") is None, reason="faiss not installed")
def test_faiss_corpus_smaller_than_k_with_cross_encoder(
    queries: list[str],
    passages: list[str],
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    reranker_bert_tiny_model: CrossEncoder,
) -> None:
    """The FAISS -1 padding must stay disqualified after the CrossEncoder rescoring.

    A negative ``absolute_margin`` keeps the margin filter from incidentally removing padded slots.
    """
    model = static_retrieval_mrl_en_v1_model
    corpus = passages[:4]
    # The first query has two positives (max_positives == 2), so k = 3 + 2 overruns the 4 document corpus.
    queries_dup = queries[:3] + queries[:1]
    passages_dup = [passages[0], passages[1], passages[2], passages[3]]
    dataset_dup = Dataset.from_dict({"query": queries_dup, "passage": passages_dup})

    result = mine_hard_negatives(
        dataset=dataset_dup,
        model=model,
        corpus=corpus,
        cross_encoder=reranker_bert_tiny_model,
        num_negatives=3,
        range_max=3,
        absolute_margin=-10.0,
        use_faiss=True,
        faiss_batch_size=2,
        verbose=False,
    )

    positives_per_query = defaultdict(set)
    for query, positive in zip(dataset_dup["query"], dataset_dup["passage"]):
        positives_per_query[query].add(positive)

    for row in result:
        assert row["negative"] != row["passage"]
        assert row["negative"] not in positives_per_query[row["query"]]


def test_deprecated_parameters(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test deprecated parameters: as_triplets and margin."""
    model = static_retrieval_mrl_en_v1_model
    # Test as_triplets=True
    result_triplet = mine_hard_negatives(dataset=dataset, model=model, range_max=3, as_triplets=True, verbose=False)
    assert "negative" in result_triplet.column_names
    assert len(result_triplet.column_names) == 3

    # Test as_triplets=False
    result_ntuple = mine_hard_negatives(
        dataset=dataset, model=model, as_triplets=False, range_max=3, num_negatives=2, verbose=False
    )
    assert "negative_1" in result_ntuple.column_names
    assert "negative_2" in result_ntuple.column_names

    # Test margin
    result_margin = mine_hard_negatives(dataset=dataset, model=model, range_max=3, margin=0.1, verbose=False)
    assert "query" in result_margin.column_names
    assert "passage" in result_margin.column_names
    assert "negative" in result_margin.column_names


def test_margin_with_default_range_max(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer
) -> None:
    """Test the deprecated margin parameter with the auto-derived range_max, which exceeds the
    corpus size and relies on the candidate set being capped at the corpus size."""
    model = static_retrieval_mrl_en_v1_model
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        margin=0.2,  # Use deprecated margin parameter
        verbose=False,
    )

    # Should still produce valid output
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names

    # Confirm we have results
    assert len(result) > 0


def test_multi_process(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, reranker_bert_tiny_model: CrossEncoder
) -> None:
    """Test use_multi_process parameter if multiple CPUs available."""
    model = static_retrieval_mrl_en_v1_model
    cross_encoder = reranker_bert_tiny_model
    # Skip on CI environments where multi-processing might be restricted
    if os.environ.get("CI"):
        pytest.skip("Skipping multi-process test in CI environment")

    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        cross_encoder=cross_encoder,
        num_negatives=2,
        relative_margin=0.1,
        use_multi_process=True,
        verbose=False,
    )

    # Should still produce expected output
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names


@pytest.mark.parametrize("failure", ["encode_document", "encode_query", "candidates", "positives", None])
def test_multi_process_pool_cleanup(failure: str | None) -> None:
    dataset = Dataset.from_dict({"query": ["q"], "passage": ["p"]})
    model = Mock(spec=SentenceTransformer, device=torch.device("cpu"))
    model.encode_document.return_value = torch.eye(2).numpy()
    model.encode_query.return_value = torch.tensor([[1.0, 0.0]]).numpy()
    model.similarity.side_effect = cos_sim
    model.similarity_pairwise.side_effect = pairwise_cos_sim
    cross_encoder = Mock(spec=CrossEncoder)
    cross_encoder.predict.side_effect = [torch.tensor([0.9, 0.1]), torch.tensor([0.9])]
    error = RuntimeError("simulated inference failure")
    if failure in ("encode_document", "encode_query"):
        getattr(model, failure).side_effect = error
    elif failure == "candidates":
        cross_encoder.predict.side_effect = error
    elif failure == "positives":
        cross_encoder.predict.side_effect = [torch.tensor([0.9, 0.1]), error]

    kwargs = dict(
        dataset=dataset,
        model=model,
        corpus=["p", "n"],
        cross_encoder=cross_encoder,
        max_score=0.8,
        range_max=1,
        num_negatives=1,
        use_multi_process=["cpu"],
        verbose=False,
    )
    if failure is None:
        result = mine_hard_negatives(**kwargs)
        assert result.to_dict() == {"query": ["q"], "passage": ["p"], "negative": ["n"]}
    else:
        with pytest.raises(RuntimeError) as exc_info:
            mine_hard_negatives(**kwargs)
        assert exc_info.value is error

    model.start_multi_process_pool.assert_called_once_with(target_devices=["cpu"])
    model.stop_multi_process_pool.assert_called_once_with(model.start_multi_process_pool.return_value)
    if failure in ("encode_document", "encode_query"):
        cross_encoder.start_multi_process_pool.assert_not_called()
        cross_encoder.stop_multi_process_pool.assert_not_called()
    else:
        cross_encoder.start_multi_process_pool.assert_called_once_with(target_devices=["cpu"])
        cross_encoder.stop_multi_process_pool.assert_called_once_with(
            cross_encoder.start_multi_process_pool.return_value
        )


def test_empty_dataset(static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test behavior with an empty dataset."""
    model = static_retrieval_mrl_en_v1_model
    empty_dataset = Dataset.from_dict({"query": [], "passage": []})

    with pytest.raises(ValueError):
        mine_hard_negatives(dataset=empty_dataset, model=model, verbose=False)


@pytest.mark.parametrize("argument", ["anchor_column_name", "positive_column_name"])
def test_unknown_column_name_raises(dataset: Dataset, argument: str) -> None:
    with pytest.raises(ValueError, match=f"{argument}='question' is not a column in the dataset"):
        mine_hard_negatives(
            dataset=dataset,
            model=SimpleNamespace(),
            verbose=False,
            **{argument: "question"},
        )


def test_invalid_sampling_strategy_raises(dataset: Dataset) -> None:
    with pytest.raises(ValueError, match="Invalid sampling_strategy: Top"):
        mine_hard_negatives(
            dataset=dataset,
            model=SimpleNamespace(),
            sampling_strategy="Top",
            verbose=False,
        )


@pytest.mark.parametrize("sampling_strategy", ["top", "random"])
def test_num_negatives_exceeds_range_window(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, sampling_strategy: str
) -> None:
    """Requesting more negatives than the range window holds must explain itself, not fail on a tensor shape.

    Both strategies reach the same invalid window by a different route: "top" slices the candidate matrix to
    range_max - range_min columns while the anchor index matrix keeps num_negatives columns, and "random" clamps
    its number of options to num_negatives and then samples past the width of that same matrix.
    """
    with pytest.raises(ValueError, match="Cannot mine 10 negatives per query: only 3 candidates remain"):
        mine_hard_negatives(
            dataset=dataset,
            model=static_retrieval_mrl_en_v1_model,
            num_negatives=10,
            range_min=0,
            range_max=3,
            sampling_strategy=sampling_strategy,
            verbose=False,
        )


@pytest.mark.parametrize("num_negatives", [0, -1, -5])
def test_num_negatives_must_be_positive(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, num_negatives: int
) -> None:
    """range_max is derived from num_negatives, so a non-positive value must be named rather than mined around.

    Without the check, 0 quietly returns the dataset with no negative columns at all, and a negative value
    derives a range_max at or below range_min, reporting a range problem the caller never configured.
    """
    with pytest.raises(ValueError, match=f"num_negatives must be at least 1, got num_negatives={num_negatives}"):
        mine_hard_negatives(
            dataset=dataset,
            model=static_retrieval_mrl_en_v1_model,
            num_negatives=num_negatives,
            verbose=False,
        )


def test_num_negatives_exceeds_range_window_capped_by_faiss(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FAISS GPU cap can shrink an auto-derived range_max below num_negatives, so the error mentions the cap."""
    faiss = pytest.importorskip("faiss")
    monkeypatch.setattr(faiss, "get_num_gpus", lambda: 1)

    with pytest.raises(ValueError, match="range_max was capped to 2046 because FAISS on GPU"):
        mine_hard_negatives(
            dataset=dataset,
            model=static_retrieval_mrl_en_v1_model,
            num_negatives=10,
            range_min=2040,
            use_faiss=True,
            verbose=False,
        )


def test_use_faiss_on_cpu_is_not_capped(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FAISS on CPU has no 2048-document limit, so the same arguments must mine instead of raising."""
    faiss = pytest.importorskip("faiss")
    monkeypatch.setattr(faiss, "get_num_gpus", lambda: 0)
    monkeypatch.delattr(faiss, "GpuMultipleClonerOptions", raising=False)

    result = mine_hard_negatives(
        dataset=dataset,
        model=static_retrieval_mrl_en_v1_model,
        num_negatives=10,
        range_min=2040,
        use_faiss=True,
        verbose=False,
    )

    assert len(result) == 0


@pytest.mark.parametrize("sampling_strategy", ["top", "random"])
def test_num_negatives_matching_range_window_is_allowed(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, sampling_strategy: str
) -> None:
    """A window exactly the size of num_negatives is still satisfiable, under either strategy, and must not raise."""
    result = mine_hard_negatives(
        dataset=dataset,
        model=static_retrieval_mrl_en_v1_model,
        num_negatives=3,
        range_min=0,
        range_max=3,
        sampling_strategy=sampling_strategy,
        output_format="n-tuple",
        verbose=False,
    )

    assert len(result.column_names) == 2 + 3
    assert len(result) == len(dataset)


def test_range_min_must_be_non_negative(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer
) -> None:
    """A negative range_min would silently slice the candidate window from the wrong end."""
    with pytest.raises(ValueError, match="range_min must be non-negative"):
        mine_hard_negatives(
            dataset=dataset,
            model=static_retrieval_mrl_en_v1_model,
            range_min=-5,
            range_max=8,
            verbose=False,
        )


@pytest.mark.parametrize(("range_min", "range_max"), [(3, 3), (5, 3)])
def test_range_min_must_be_below_range_max(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, range_min: int, range_max: int
) -> None:
    """A range_min at or above range_max leaves no candidate window at all."""
    with pytest.raises(ValueError, match="range_min must be smaller than range_max"):
        mine_hard_negatives(
            dataset=dataset,
            model=static_retrieval_mrl_en_v1_model,
            range_min=range_min,
            range_max=range_max,
            verbose=False,
        )


def test_range_min_above_faiss_capped_range_max(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FAISS GPU cap can push an auto-derived range_max below range_min, so the error mentions the cap."""
    faiss = pytest.importorskip("faiss")
    monkeypatch.setattr(faiss, "get_num_gpus", lambda: 1)

    with pytest.raises(ValueError, match="range_min must be smaller than range_max.*range_max was capped to 2046"):
        mine_hard_negatives(
            dataset=dataset,
            model=static_retrieval_mrl_en_v1_model,
            range_min=2050,
            use_faiss=True,
            verbose=False,
        )


def test_larger_dataset_with_combinations(
    queries: list[str], passages: list[str], static_retrieval_mrl_en_v1_model: SentenceTransformer
) -> None:
    """Test with a larger dataset and challenging parameter combinations."""
    model = static_retrieval_mrl_en_v1_model
    # Create a larger dataset with 32 entries
    queries_large = [
        f"{query} {i}"  # Create unique queries by appending an index
        for i in range(4)
        for query in queries
    ]
    passages_large = passages[: len(queries)] * 4  # Match the first passages to each query

    larger_dataset = Dataset.from_dict({"query": queries_large, "passage": passages_large})

    # Test a combination of parameters
    result = mine_hard_negatives(
        dataset=larger_dataset,
        model=model,
        range_min=1,
        range_max=15,
        max_score=0.9,
        min_score=0.1,
        absolute_margin=0.05,
        num_negatives=2,
        output_format="n-tuple",
        batch_size=4,
        verbose=False,
    )

    # Should have the expected structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative_1" in result.column_names
    assert "negative_2" in result.column_names

    # Should not have more negatives than specified
    assert "negative_3" not in result.column_names


def test_prompt_combinations(dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """Test various prompt configurations."""
    model = static_retrieval_mrl_en_v1_model
    # Test with prompt_names instead of raw prompts
    model_with_prompts = deepcopy(model)
    model_with_prompts.prompts = {"query_prompt": "Query: ", "passage_prompt": "Passage: "}

    result_prompt_names = mine_hard_negatives(
        dataset=dataset,
        model=model_with_prompts,
        query_prompt_name="query_prompt",
        corpus_prompt_name="passage_prompt",
        verbose=False,
    )

    # Should have expected structure
    assert "query" in result_prompt_names.column_names
    assert "passage" in result_prompt_names.column_names
    assert "negative" in result_prompt_names.column_names

    # Test with mixed prompts - raw prompt overriding prompt_name
    result_mixed = mine_hard_negatives(
        dataset=dataset,
        model=model_with_prompts,
        query_prompt_name="query_prompt",  # This should be ignored since query_prompt is provided
        query_prompt="Direct query: ",  # This should be used
        corpus_prompt_name="passage_prompt",
        verbose=False,
    )

    # Should still have expected structure
    assert "query" in result_mixed.column_names
    assert "passage" in result_mixed.column_names
    assert "negative" in result_mixed.column_names
    assert "negative_1" not in result_mixed.column_names  # Ensure negative_1 is not present
    assert "negative_2" not in result_mixed.column_names  # Ensure negative_2 is not present


def test_n_tuple_scores_format_details(
    dataset: Dataset, static_retrieval_mrl_en_v1_model: SentenceTransformer
) -> None:
    """Test details of n-tuple-scores output format."""
    model = static_retrieval_mrl_en_v1_model
    num_neg = 2
    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        num_negatives=num_neg,
        output_format="n-tuple-scores",
        verbose=False,
    )

    # Check column structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative_1" in result.column_names
    assert "negative_2" in result.column_names
    # Deprecated alias should behave like n-tuple + output_scores
    assert "score" not in result.column_names
    assert "scores" in result.column_names

    # Check score structure - should be a list with 1 + num_negatives elements (positive + negatives)
    for score_list in result["scores"]:
        # Should be a list
        assert isinstance(score_list, list)

        # Should have exactly 1 + num_negatives elements
        assert len(score_list) == 1 + num_neg

        # First score (for positive) should be higher than all negative scores
        pos_score = score_list[0]
        for neg_score in score_list[1:]:
            assert pos_score >= neg_score


def test_tiny_corpus(
    queries: list[str], passages: list[str], static_retrieval_mrl_en_v1_model: SentenceTransformer
) -> None:
    """Test with a very small corpus to test edge case handling."""
    model = static_retrieval_mrl_en_v1_model
    # Create a dataset with just 2 pairs
    tiny_dataset = Dataset.from_dict({"query": queries[:2], "passage": passages[:2]})

    # Test with minimal corpus
    result = mine_hard_negatives(
        dataset=tiny_dataset,
        model=model,
        num_negatives=1,  # Request only 1 negative
        range_max=1,  # Very restrictive range_max
        verbose=False,
    )

    # Should still produce a valid dataset with expected structure
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names

    # Some rows might be missing if constraints couldn't be satisfied
    assert isinstance(result, Dataset)
    assert len(result) >= 1


def test_verbose_mode(
    dataset: Dataset,
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    capsys: pytest.CaptureFixture,
) -> None:
    """Test that verbose=True prints statistics."""
    model = static_retrieval_mrl_en_v1_model

    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        range_max=3,  # Small range to keep test fast
        verbose=True,  # Enable verbose output
    )
    output = capsys.readouterr().out
    assert all(label in output for label in ("25%", "50%", "75%"))

    # Verify we still get valid results
    assert "query" in result.column_names
    assert "passage" in result.column_names
    assert "negative" in result.column_names
    assert len(result) > 0


def test_mine_hard_negatives_with_prompt(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """
    Tests that mine_hard_negatives runs with and without a prompt.
    """
    model = stsb_bert_tiny_model
    # 1. Create a test dataset
    data = {
        "anchor": [
            "What is the capital of France?",
            "How does photosynthesis work?",
            "Who wrote 'Hamlet'?",
            "What is the boiling point of water?",
            "Describe the theory of relativity.",
        ],
        "positive": [
            "Paris is the capital of France.",
            "Photosynthesis is the process used by plants to convert light energy into chemical energy.",
            "William Shakespeare wrote 'Hamlet'.",
            "Water boils at 100 degrees Celsius.",
            "Relativity theory describes gravity as a property of spacetime.",
        ],
        "negative_pool": [
            "Berlin is the capital of Germany.",
            "Cellular respiration releases energy.",
            "Christopher Marlowe wrote 'Doctor Faustus'.",
            "Ethanol boils at 78 degrees Celsius.",
            "Quantum mechanics describes the smallest scales of energy.",
        ],
    }

    dataset = Dataset.from_dict(data)
    corpus = data["positive"] + data["negative_pool"]  # Corpus includes positives and other docs

    query_prompt = "query: "
    num_negatives = 1

    # Set up monkeypatching to verify prompt usage
    original_preprocess = model.preprocess
    preprocess_calls = []

    def mock_preprocess(texts, **kwargs) -> dict[str, Tensor]:
        preprocess_calls.append(kwargs)
        return original_preprocess(texts, **kwargs)

    # 2. Run without prompt - check that no prompt is added
    model.preprocess = mock_preprocess
    preprocess_calls.clear()

    result_no_prompt = mine_hard_negatives(
        dataset=dataset,
        model=model,
        anchor_column_name="anchor",
        positive_column_name="positive",
        corpus=corpus,
        num_negatives=num_negatives,
        batch_size=4,
        verbose=False,
        output_format="triplet",
    )

    # Verify that preprocess was called without prompts for queries and corpus
    for kwargs in preprocess_calls:
        assert kwargs == {"task": "query", "prompt": ""} or kwargs == {"task": "document", "prompt": ""}

    # Assert basic success criteria
    assert isinstance(result_no_prompt, Dataset)
    assert "negative" in result_no_prompt.column_names
    assert len(result_no_prompt) > 0  # Check that some negatives were found

    # 3. Run with prompt - check that prompt is actually added
    preprocess_calls.clear()

    result_with_prompt = mine_hard_negatives(
        dataset=dataset,
        model=model,
        anchor_column_name="anchor",
        positive_column_name="positive",
        corpus=corpus,
        num_negatives=num_negatives,
        batch_size=4,
        verbose=False,
        query_prompt=query_prompt,
        output_format="triplet",
    )

    # Verify that tokenize was called with prompts, and the corpus without prompts
    for kwargs in preprocess_calls:
        assert kwargs == {"task": "query", "prompt": query_prompt} or kwargs == {"task": "document", "prompt": ""}

    # Assert basic success criteria
    assert isinstance(result_with_prompt, Dataset)
    assert "negative" in result_with_prompt.column_names
    assert len(result_with_prompt) > 0

    # Restore original preprocess function
    model.preprocess = original_preprocess


@pytest.mark.parametrize("output_format", ["triplet", "labeled-pair", "n-tuple", "n-tuple-scores", "labeled-list"])
@pytest.mark.parametrize(
    "test_dataset",
    [
        "dataset",
        "multiple_positive_dataset",
        "multiple_positive_queries_dataset",
        "multiple_positive_passages_dataset",
    ],
)
def test_multiple_positives(
    request: pytest.FixtureRequest,
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    output_format: str,
    test_dataset: str,
):
    model = static_retrieval_mrl_en_v1_model
    # Get the actual dataset from the fixture using the parameter name
    dataset = request.getfixturevalue(test_dataset)
    unique_dataset_length = len(set([tuple(sample.values()) for sample in dataset]))

    num_negatives = 3
    result = mine_hard_negatives(
        dataset=dataset, model=model, num_negatives=num_negatives, output_format=output_format, verbose=False
    )

    # Ensure all rows in result are unique
    unique_result_length = len(set([str(sample) for sample in result]))
    assert unique_result_length == len(result)

    # Should have the expected number of rows, accounting for the dataset type
    if output_format == "triplet":
        assert len(result) == unique_dataset_length * num_negatives
    elif output_format == "labeled-pair":
        # For the "labeled-pair" output format:
        # - For each unique (query, positive) pair in the dataset, we create one labeled pair with label 1 (positive).
        # - For each unique query, we mine `num_negatives` negatives, each paired with the query and labeled 0 (negative).
        # Therefore, the total number of result rows is:
        #   (number of unique pairs) + (number of unique queries) * num_negatives
        #   == unique_dataset_length + len(set(dataset["query"])) * num_negatives
        assert len(result) == unique_dataset_length + len(set(dataset["query"])) * num_negatives
    elif output_format in ("n-tuple", "n-tuple-scores", "labeled-list"):
        assert len(result) == unique_dataset_length


@pytest.mark.parametrize("output_format", ["triplet", "labeled-pair", "n-tuple", "n-tuple-scores", "labeled-list"])
@pytest.mark.parametrize(
    "test_dataset",
    [
        "dataset",
        "multiple_positive_dataset",
        "multiple_positive_queries_dataset",
        "multiple_positive_passages_dataset",
    ],
)
def test_missing_negatives(
    capsys: pytest.CaptureFixture,
    request: pytest.FixtureRequest,
    static_retrieval_mrl_en_v1_model: SentenceTransformer,
    output_format: str,
    test_dataset: str,
):
    model = static_retrieval_mrl_en_v1_model
    # Get the actual dataset from the fixture using the parameter name
    dataset = request.getfixturevalue(test_dataset)
    unique_dataset_length = len(set([tuple(sample.values()) for sample in dataset]))

    num_negatives = 3
    expected_max_count = len(
        mine_hard_negatives(
            dataset,
            model=model,
            output_format=output_format,
            num_negatives=num_negatives,
            verbose=True,
        )
    )
    if output_format == "triplet":
        assert expected_max_count == unique_dataset_length * num_negatives
    elif output_format == "labeled-pair":
        assert expected_max_count == unique_dataset_length + len(set(dataset["query"])) * num_negatives
    elif output_format in ("n-tuple", "n-tuple-scores", "labeled-list"):
        assert expected_max_count == unique_dataset_length

    capsys.readouterr()  # Clear any previous output
    result = mine_hard_negatives(
        dataset,
        model=model,
        max_score=0,
        range_max=4,
        output_format=output_format,
        num_negatives=num_negatives,
        verbose=True,
    )
    assert len(result) < expected_max_count
    captured = capsys.readouterr()
    assert "Could not find enough negatives" in captured.out


class ControlledNegativeScoreModel:
    """Deterministic model whose anchor-positive score is negative, with a candidate negative
    that is *more* similar to the anchor than the positive (see #3819)."""

    device = torch.device("cpu")
    similarity_fn_name = "dot"
    model_card_data = SimpleNamespace(base_model="controlled-negative-score-model")

    def __init__(self) -> None:
        self.embeddings = {
            "q": torch.tensor([1.0, 0.0]),
            "p": torch.tensor([-0.50, math.sqrt(1 - 0.50**2)]),
            "n_more_similar": torch.tensor([-0.49, math.sqrt(1 - 0.49**2)]),
            "n_far": torch.tensor([-0.80, math.sqrt(1 - 0.80**2)]),
        }

    def encode_query(self, texts, **kwargs):
        return torch.stack([self.embeddings[text] for text in texts]).numpy()

    def encode_document(self, texts, **kwargs):
        return torch.stack([self.embeddings[text] for text in texts]).numpy()

    def get_embedding_dimension(self):
        return 2

    def similarity(self, queries, corpus):
        return torch.as_tensor(queries, dtype=torch.float32) @ torch.as_tensor(corpus, dtype=torch.float32).T

    def similarity_pairwise(self, queries, positives):
        return (torch.as_tensor(queries, dtype=torch.float32) * torch.as_tensor(positives, dtype=torch.float32)).sum(
            dim=1
        )


@pytest.mark.parametrize("margin", ["absolute_margin", "relative_margin"])
def test_min_score_after_margin_removes_all_candidates(margin: str) -> None:
    corpus = [f"n{i}" for i in range(20)]
    model = ControlledNegativeScoreModel()
    model.embeddings = {
        "q": torch.tensor([1.0, 0.0]),
        "p": torch.tensor([0.8, 0.6]),
        **{text: torch.tensor([0.9, math.sqrt(1 - 0.9**2)]) for text in corpus},
    }
    result = mine_hard_negatives(
        dataset=Dataset.from_dict({"query": ["q"], "positive": ["p"]}),
        model=model,
        corpus=corpus,
        num_negatives=1,
        min_score=0.3,
        verbose=False,
        **{margin: 0.1},
    )
    assert result.to_dict() == {"query": [], "positive": [], "negative": []}


def test_min_score_counts_only_remaining_candidates(capsys: pytest.CaptureFixture) -> None:
    model = ControlledNegativeScoreModel()
    model.embeddings = {
        text: torch.tensor([score, math.sqrt(1 - score**2)])
        for text, score in [("q", 1.0), ("p", 0.9), ("close", 0.85), ("keep", 0.6), ("low", 0.2)]
    }
    result = mine_hard_negatives(
        dataset=Dataset.from_dict({"query": ["q"], "positive": ["p"]}),
        model=model,
        corpus=["close", "keep", "low"],
        range_max=3,
        num_negatives=1,
        absolute_margin=0.1,
        min_score=0.3,
    )
    assert result["negative"] == ["keep"]
    output = capsys.readouterr().out
    assert any("Skipped 1 potential negatives" in line and "min_score" in line for line in output.splitlines())


def test_relative_margin_with_negative_positive_score() -> None:
    """`relative_margin` must not keep a negative that is more similar to the anchor than the
    positive pair when the positive-pair score is negative (#3819)."""
    dataset = Dataset.from_dict({"query": ["q"], "positive": ["p"]})
    result = mine_hard_negatives(
        dataset=dataset,
        model=ControlledNegativeScoreModel(),
        anchor_column_name="query",
        positive_column_name="positive",
        corpus=["p", "n_more_similar", "n_far"],
        range_max=2,
        relative_margin=0.05,
        num_negatives=1,
        output_scores=True,
        verbose=False,
    )
    row = result[0]
    positive_score, negative_score = row["scores"]
    assert row["negative"] == "n_far"
    assert negative_score < positive_score


def test_range_max_larger_than_corpus_does_not_crash() -> None:
    """Requesting more candidates than the corpus holds must not crash the default (non-FAISS)
    path. `torch.topk` cannot return more columns than the corpus size, so the candidate set is
    capped at the corpus size and padded up, mirroring the FAISS branch."""
    dataset = Dataset.from_dict({"query": ["q"], "positive": ["p"]})
    # The corpus has only 3 unique entries, yet range_max + max_positives (11) asks for far more.
    result = mine_hard_negatives(
        dataset=dataset,
        model=ControlledNegativeScoreModel(),
        anchor_column_name="query",
        positive_column_name="positive",
        corpus=["p", "n_more_similar", "n_far"],
        range_max=10,
        num_negatives=1,
        use_faiss=False,
        output_scores=True,
        verbose=False,
    )
    assert len(result) == 1
    row = result[0]
    # The top real negative must be returned, with the positive excluded and no padding leaking through.
    assert row["negative"] == "n_more_similar"
    positive_score, negative_score = row["scores"]
    assert positive_score == pytest.approx(-0.50)
    assert negative_score == pytest.approx(-0.49)


def test_missing_negatives_message_names_range_max(capsys: pytest.CaptureFixture) -> None:
    """With only range_max to suggest, the "Could not find enough negatives" message must still
    name it instead of printing an empty parameter list."""
    dataset = Dataset.from_dict({"query": ["q"], "positive": ["p"]})
    mine_hard_negatives(
        dataset=dataset,
        model=ControlledNegativeScoreModel(),
        anchor_column_name="query",
        positive_column_name="positive",
        corpus=["p", "n_more_similar", "n_far"],
        num_negatives=5,
        verbose=True,
    )
    captured = capsys.readouterr()
    assert "Consider adjusting the range_max parameter if" in captured.out


def test_one_column_dataset_raises_value_error(queries) -> None:
    dataset = Dataset.from_dict({"anchor": queries[:3]})

    with pytest.raises(ValueError, match="Dataset must contain at least two columns"):
        mine_hard_negatives(dataset=dataset, model=SimpleNamespace(), verbose=False)


@pytest.mark.parametrize("explicit_columns", [False, True], ids=["default", "explicit"])
def test_mining_converts_only_pair_columns(monkeypatch: pytest.MonkeyPatch, explicit_columns: bool) -> None:
    pairs = {"query": ["q", "q"], "positive": ["p", "n_more_similar"]}
    extra = {"metadata": [{"tokens": [1, 2]}, {"tokens": [3]}]}
    columns = {**extra, **pairs} if explicit_columns else {**pairs, **extra}
    dataset = Dataset.from_dict(columns).select([1, 0])
    kwargs = {"anchor_column_name": "query", "positive_column_name": "positive"} if explicit_columns else {}

    to_pandas = Dataset.to_pandas

    def to_pair_dataframe(self, *args, **kwargs):
        assert set(self.column_names) == {"query", "positive"}
        return to_pandas(self, *args, **kwargs)

    monkeypatch.setattr(Dataset, "to_pandas", to_pair_dataframe)
    result = mine_hard_negatives(
        dataset=dataset,
        model=ControlledNegativeScoreModel(),
        corpus=["p", "n_more_similar", "n_far"],
        num_negatives=1,
        verbose=False,
        **kwargs,
    )

    assert result.to_dict() == {
        "query": ["q", "q"],
        "positive": ["n_more_similar", "p"],
        "negative": ["n_far", "n_far"],
    }


@pytest.mark.parametrize(
    ("positives", "include_positives", "expected_negatives"),
    [
        (["p", "q"], False, ["n_more_similar", "n_more_similar"]),
        (["p", "q"], True, ["n_more_similar", "n_more_similar"]),
        (["q", "p"], True, ["q", "p"]),
    ],
)
def test_anchor_is_not_mined_as_its_own_negative(
    positives: list[str], include_positives: bool, expected_negatives: list[str]
) -> None:
    dataset = Dataset.from_dict({"query": ["q", "p"], "positive": positives})

    result = mine_hard_negatives(
        dataset=dataset,
        model=ControlledNegativeScoreModel(),
        corpus=["n_more_similar", "n_far"],
        num_negatives=1,
        include_positives=include_positives,
        output_format="n-tuple",
        verbose=False,
    )

    assert result["negative_1"] == expected_negatives


@pytest.mark.parametrize("use_faiss", [False, True])
@pytest.mark.parametrize("output_format", ["triplet", "n-tuple"])
@pytest.mark.parametrize("sampling_strategy", ["top", "random"])
def test_anchor_exclusion_preserves_candidate_window(
    use_faiss: bool, output_format: str, sampling_strategy: str
) -> None:
    if use_faiss:
        pytest.importorskip("faiss")
    model = ControlledNegativeScoreModel()
    model.embeddings = {
        text: torch.tensor([score, math.sqrt(1 - score**2)])
        for text, score in [("q", 1.0), ("p", 0.99), ("n1", 0.9), ("n2", 0.8), ("n3", 0.7)]
    }
    dataset = Dataset.from_dict({"query": ["q"], "positive": ["p"]})

    result = mine_hard_negatives(
        dataset=dataset,
        model=model,
        corpus=["q", "n1", "n2", "n3"],
        range_max=3,
        num_negatives=3,
        use_faiss=use_faiss,
        output_format=output_format,
        sampling_strategy=sampling_strategy,
        verbose=False,
    )

    if output_format == "triplet":
        assert result.to_dict() == {"query": ["q"] * 3, "positive": ["p"] * 3, "negative": ["n1", "n2", "n3"]}
    else:
        assert result.to_dict() == {
            "query": ["q"],
            "positive": ["p"],
            "negative_1": ["n1"],
            "negative_2": ["n2"],
            "negative_3": ["n3"],
        }


def test_cross_encoder_preserves_scores_under_autocast() -> None:
    """Both candidates round to 0.5 in bfloat16, but only one passes the reranker's threshold."""
    teacher_scores = {"p": 0.9, "n_more_similar": 0.4992, "n_far": 0.4998}

    def predict(pairs, **kwargs):
        return torch.tensor([teacher_scores[doc] for _, doc in pairs], dtype=torch.float32)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = mine_hard_negatives(
            dataset=Dataset.from_dict({"query": ["q"], "positive": ["p"]}),
            model=ControlledNegativeScoreModel(),
            cross_encoder=SimpleNamespace(predict=predict),
            corpus=["n_more_similar", "n_far"],
            num_negatives=2,
            min_score=0.4995,
            output_scores=True,
            verbose=False,
        )

    assert result["negative"] == ["n_far"]
    assert result[0]["scores"] == pytest.approx([0.9, 0.4998])


@pytest.mark.parametrize("use_faiss", [False, True])
def test_cross_encoder_batches_candidates_across_queries(use_faiss: bool) -> None:
    if use_faiss:
        pytest.importorskip("faiss")
    model = ControlledNegativeScoreModel()
    queries = [str(i) for i in range(1400)]
    model.embeddings.update(dict.fromkeys(queries, model.embeddings["q"]))
    candidate_queries_per_call = []

    def predict(pairs, *, batch_size, **kwargs):
        assert batch_size == 8
        assert len(pairs) == len(set(pairs))
        candidate_queries_per_call.append(len({query for query, doc in pairs if doc != "p"}))
        return torch.tensor([float(query) if doc == "n_far" else -1.0 for query, doc in pairs])

    result = mine_hard_negatives(
        dataset=Dataset.from_dict({"query": queries, "positive": ["p"] * len(queries)}),
        model=model,
        cross_encoder=SimpleNamespace(predict=predict),
        corpus=["p", "n_more_similar", "n_far"],
        range_max=2,
        num_negatives=1,
        use_faiss=use_faiss,
        batch_size=8,
        output_scores=True,
        verbose=False,
    )

    assert 1 < max(candidate_queries_per_call) < len(queries)
    assert result["negative"] == ["n_far"] * len(queries)
    assert result["scores"] == [[-1.0, float(query)] for query in queries]


@pytest.mark.parametrize("output_scores", [False, True])
@pytest.mark.parametrize("output_format", ["triplet", "n-tuple", "labeled-pair", "labeled-list"])
def test_cross_encoder_rescores_without_score_filters(output_scores: bool, output_format: str) -> None:
    """A supplied reranker controls candidate ordering and scores even without score filters."""
    teacher_scores = {"p": 0.9, "n_more_similar": 0.1, "n_far": 0.8}
    cross_encoder = Mock()
    cross_encoder.predict.side_effect = lambda pairs, **kwargs: torch.tensor(
        [teacher_scores[document] for _, document in pairs]
    )
    result = mine_hard_negatives(
        dataset=Dataset.from_dict({"query": ["q"], "positive": ["p"]}),
        model=ControlledNegativeScoreModel(),
        cross_encoder=cross_encoder,
        corpus=["p", "n_more_similar", "n_far"],
        range_max=2,
        num_negatives=1,
        output_format=output_format,
        output_scores=output_scores,
        verbose=False,
    )
    if output_format == "triplet":
        assert result[0]["negative"] == "n_far"
    elif output_format == "n-tuple":
        assert result[0]["negative_1"] == "n_far"
    elif output_format == "labeled-pair":
        assert result["positive"] == ["p", "n_far"]
    else:
        assert result[0]["positive"] == ["p", "n_far"]
    if output_scores:
        if output_format == "labeled-pair":
            assert result["score"] == pytest.approx([0.9, 0.8])
        else:
            assert result[0]["scores"] == pytest.approx([0.9, 0.8])


@pytest.mark.parametrize("corpus_type", ["list", "tuple", "generator", "dataset_column"])
def test_corpus_input_types(corpus_type: str, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus_texts = ["p", "n_more_similar", "n_far"]
    dataset = Dataset.from_dict({"query": ["q"], "positive": ["p"]})
    if corpus_type == "tuple":
        corpus = tuple(corpus_texts)
    elif corpus_type == "generator":
        corpus = (text for text in corpus_texts)
    elif corpus_type == "dataset_column":
        corpus = Dataset.from_dict({"text": corpus_texts})["text"]
        if not isinstance(corpus, list):
            monkeypatch.setattr(type(corpus), "__iter__", Mock(side_effect=AssertionError("iterated row by row")))
    else:
        corpus = corpus_texts
    result = mine_hard_negatives(
        dataset=dataset,
        model=ControlledNegativeScoreModel(),
        corpus=corpus,
        range_max=2,
        num_negatives=1,
        verbose=False,
    )
    assert result.to_dict() == {"query": ["q"], "positive": ["p"], "negative": ["n_more_similar"]}


@pytest.mark.parametrize(
    ("filter_kwargs", "expected_negative"),
    [
        ({"max_score": 0.8}, "n1"),
        ({"absolute_margin": 0.1}, "n2"),
        ({"relative_margin": 0.2}, "n2"),
        ({"max_score": 0.8, "min_score": 0.3}, "n1"),
    ],
)
def test_range_min_counts_ranks_before_score_filters(filter_kwargs: dict[str, float], expected_negative: str) -> None:
    """`range_min` must skip top candidates in the retrieved list rather than counting after score filters (#4755)."""
    model = ControlledNegativeScoreModel()
    model.embeddings = {
        text: torch.tensor([score, math.sqrt(1 - score**2)])
        for text, score in [("q", 1.0), ("p", 0.65), ("n0", 0.90), ("n1", 0.60), ("n2", 0.40), ("n3", 0.10)]
    }
    result = mine_hard_negatives(
        dataset=Dataset.from_dict({"query": ["q"], "positive": ["p"]}),
        model=model,
        corpus=["p", "n0", "n1", "n2", "n3"],
        range_min=1,
        range_max=4,
        num_negatives=1,
        verbose=False,
        **filter_kwargs,
    )
    assert result["negative"] == [expected_negative]


def test_range_min_random_sampling_with_max_score() -> None:
    """`range_min` must not shrink the random sampling pool by skipping candidates already removed by `max_score`."""
    model = ControlledNegativeScoreModel()
    model.embeddings = {
        text: torch.tensor([score, math.sqrt(1 - score**2)])
        for text, score in [("q", 1.0), ("p", 0.95), ("n0", 0.90), ("n1", 0.60), ("n2", 0.40), ("n3", 0.10)]
    }
    result = mine_hard_negatives(
        dataset=Dataset.from_dict({"query": ["q"], "positive": ["p"]}),
        model=model,
        corpus=["p", "n0", "n1", "n2", "n3"],
        range_min=1,
        range_max=3,
        max_score=0.8,
        num_negatives=2,
        sampling_strategy="random",
        verbose=False,
    )
    assert result["negative"] == ["n1", "n2"]


def test_range_min_with_cross_encoder_and_max_score() -> None:
    """When rescoring with a CrossEncoder, `range_min` must skip the top reranked candidate before `max_score`."""
    model = ControlledNegativeScoreModel()
    model.embeddings = {
        text: torch.tensor([score, math.sqrt(1 - score**2)])
        for text, score in [("q", 1.0), ("p", 0.95), ("n0", 0.90), ("n1", 0.60), ("n2", 0.40)]
    }
    teacher_scores = {"p": 0.95, "n0": 0.40, "n1": 0.90, "n2": 0.70}
    cross_encoder = Mock()
    cross_encoder.predict.side_effect = lambda pairs, **kwargs: torch.tensor(
        [teacher_scores[document] for _, document in pairs]
    )
    result = mine_hard_negatives(
        dataset=Dataset.from_dict({"query": ["q"], "positive": ["p"]}),
        model=model,
        cross_encoder=cross_encoder,
        corpus=["p", "n0", "n1", "n2"],
        range_min=1,
        range_max=3,
        max_score=0.8,
        num_negatives=1,
        verbose=False,
    )
    assert result["negative"] == ["n2"]
