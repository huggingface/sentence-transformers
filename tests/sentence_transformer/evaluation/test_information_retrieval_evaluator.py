from __future__ import annotations

from math import log2
from pathlib import Path

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
from sentence_transformers.sentence_transformer.modules import BoW
from sentence_transformers.util import cos_sim


@pytest.fixture
def mock_model():
    def mock_encode(sentences: str | list[str], **kwargs) -> torch.Tensor:
        """
        We simply one-hot encode the sentences. If a sentence contains a keyword, the corresponding one-hot
        encoding is added to the sentence embedding.
        """
        one_hot_encodings = {
            "pokemon": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]),
            "car": torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]),
            "vehicle": torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]),
            "fruit": torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]),
            "vegetable": torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]),
        }
        if isinstance(sentences, str):
            sentences = [sentences]
        embeddings = []
        for sentence in sentences:
            encoding = torch.zeros(5)
            for keyword, one_hot in one_hot_encodings.items():
                if keyword in sentence:
                    encoding += one_hot
            embeddings.append(encoding)
        return torch.stack(embeddings)

    class _MockModelCardData:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    class _MockModel:
        similarity_fn_name = "cosine"
        model_card_data = _MockModelCardData()

        def similarity(self, a, b):
            return cos_sim(a, b)

        def encode(self, sentences, **kwargs):
            return mock_encode(sentences, **kwargs)

        def encode_query(self, sentences, **kwargs):
            return mock_encode(sentences, **kwargs)

        def encode_document(self, sentences, **kwargs):
            return mock_encode(sentences, **kwargs)

    return _MockModel()


@pytest.fixture
def test_data():
    queries = {
        "0": "What is a pokemon?",
        "1": "What is a vegetable?",
        "2": "What is a fruit?",
        "3": "What is a vehicle?",
        "4": "What is a car?",
    }
    corpus = {
        "0": "A pokemon is a fictional creature",
        "1": "A vegetable is a plant",
        "2": "A fruit is a plant",
        "3": "A vehicle is a machine",
        "4": "A car is a vehicle",
    }
    relevant_docs = {"0": {"0"}, "1": {"1"}, "2": {"2"}, "3": {"3", "4"}, "4": {"4"}}
    return queries, corpus, relevant_docs


def test_simple(test_data, stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path):
    queries, corpus, relevant_docs = test_data
    model = stsb_bert_tiny_model

    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="test",
        accuracy_at_k=[1, 3],
        precision_recall_at_k=[1, 3],
        mrr_at_k=[3],
        ndcg_at_k=[3],
        map_at_k=[5],
    )
    results = ir_evaluator(model, output_path=str(tmp_path))
    expected_keys = [
        "test_cosine_accuracy@1",
        "test_cosine_accuracy@3",
        "test_cosine_precision@1",
        "test_cosine_precision@3",
        "test_cosine_recall@1",
        "test_cosine_recall@3",
        "test_cosine_ndcg@3",
        "test_cosine_mrr@3",
        "test_cosine_map@5",
    ]
    assert set(results.keys()) == set(expected_keys)


def test_reused_evaluator_follows_the_model_similarity(
    test_data, stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path
):
    """Without explicit score_functions the scoring is resolved per call, so a reused evaluator
    labels every model with its own similarity rather than with the first one's."""
    queries, corpus, relevant_docs = test_data
    model = stsb_bert_tiny_model

    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries, corpus=corpus, relevant_docs=relevant_docs, name="test"
    )
    ir_evaluator(model, output_path=str(tmp_path))
    header_count = len(ir_evaluator.csv_headers)

    original = model.similarity_fn_name
    model.similarity_fn_name = "dot"
    try:
        results = ir_evaluator(model, output_path=str(tmp_path / "dot"))
    finally:
        model.similarity_fn_name = original

    assert ir_evaluator.score_function_names == ["dot"]
    assert ir_evaluator.primary_metric == "test_dot_ndcg@10"
    assert {key.split("_")[1] for key in results} == {"dot"}
    assert len(ir_evaluator.csv_headers) == header_count


def test_explicit_score_functions_survive_reuse(test_data, stsb_bert_tiny_model: SentenceTransformer):
    """Explicit score_functions are evaluator configuration, so a model carrying a different
    similarity does not replace them."""
    queries, corpus, relevant_docs = test_data
    model = stsb_bert_tiny_model
    score_functions = {"custom": cos_sim}

    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="test",
        score_functions=score_functions,
        write_csv=False,
    )
    ir_evaluator(model)

    original = model.similarity_fn_name
    model.similarity_fn_name = "dot"
    try:
        results = ir_evaluator(model)
    finally:
        model.similarity_fn_name = original

    assert ir_evaluator.score_functions is score_functions
    assert ir_evaluator.score_function_names == ["custom"]
    assert ir_evaluator.primary_metric == "test_custom_ndcg@10"
    assert {key.split("_")[1] for key in results} == {"custom"}


def test_main_score_function_is_evaluated(test_data, stsb_bert_tiny_model: SentenceTransformer):
    queries, corpus, relevant_docs = test_data
    model = stsb_bert_tiny_model
    assert model.similarity_fn_name == "cosine"

    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="test",
        main_score_function="dot",
        write_csv=False,
    )
    results = ir_evaluator(model)

    assert ir_evaluator.score_function_names == ["dot"]
    assert ir_evaluator.primary_metric == "test_dot_ndcg@10"
    assert isinstance(results[ir_evaluator.primary_metric], float)


def test_metrics_are_independent_of_corpus_chunk_size(stsb_bert_tiny_model: SentenceTransformer):
    """Duplicate documents produce exact score ties: breaking them by corpus_id keeps every metric
    identical across corpus_chunk_size values."""
    queries = {"q0": "What is the capital of France?", "q1": "Who painted the Mona Lisa?"}
    corpus = {f"d{idx:02d}": "Paris is the capital of France." for idx in range(20)}
    relevant_docs = {"q0": {"d00", "d15"}, "q1": {"d07"}}

    results_per_chunk_size = {}
    # Every effective chunk length (4, 8, 20, 20) is a multiple of batch_size 4, so every encode
    # batch holds 4 identical texts and the duplicates tie bit-exactly in every chunking (larger
    # batches vary in the last ulp).
    for corpus_chunk_size in [4, 8, 20, 50]:
        ir_evaluator = InformationRetrievalEvaluator(
            queries=queries,
            corpus=corpus,
            relevant_docs=relevant_docs,
            name="chunked",
            corpus_chunk_size=corpus_chunk_size,
            batch_size=4,
            accuracy_at_k=[1, 5],
            precision_recall_at_k=[1, 5],
            mrr_at_k=[10],
            ndcg_at_k=[10],
            map_at_k=[10],
            write_csv=False,
        )
        results_per_chunk_size[corpus_chunk_size] = ir_evaluator(stsb_bert_tiny_model)

    baseline = results_per_chunk_size[50]
    for chunk_size, results in results_per_chunk_size.items():
        assert results == baseline, f"corpus_chunk_size={chunk_size} changed the metrics"
    # All 20 documents tie, so ranks follow ascending corpus_id: only q0 has its d00 at rank 1.
    assert baseline["chunked_cosine_accuracy@1"] == 0.5


def test_metrics(test_data, mock_model, tmp_path: Path):
    queries, corpus, relevant_docs = test_data

    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="test",
        accuracy_at_k=[1, 3],
        precision_recall_at_k=[1, 3],
        mrr_at_k=[3],
        ndcg_at_k=[3],
        map_at_k=[5],
    )
    results = ir_evaluator(mock_model, output_path=str(tmp_path))
    # We expect test_cosine_precision@3 to be 0.4, since 6 out of 15 (5 queries * 3) are True Positives
    # We expect test_cosine_recall@1 to be 0.9: the average of 4 times a recall of 1 and once a recall of 0.5
    expected_results = {
        "test_cosine_accuracy@1": 1.0,
        "test_cosine_accuracy@3": 1.0,
        "test_cosine_precision@1": 1.0,
        "test_cosine_precision@3": 0.4,
        "test_cosine_recall@1": 0.9,
        "test_cosine_recall@3": 1.0,
        "test_cosine_ndcg@3": 1.0,
        "test_cosine_mrr@3": 1.0,
        "test_cosine_map@5": 1.0,
    }

    for key, expected_value in expected_results.items():
        assert results[key] == pytest.approx(expected_value, abs=1e-9)


@pytest.mark.parametrize(
    ("queries", "corpus", "relevant_docs"),
    [
        ({"q0": "What is a query?"}, {"d0": "This is a document."}, {}),
        ({"q0": "What is a query?"}, {"d0": "This is a document."}, {"q0": set()}),
        ({"q0": "What is a query?"}, {"d0": "This is a document."}, {"q1": {"d0"}}),
        ({}, {}, {}),
    ],
)
def test_information_retrieval_rejects_zero_usable_queries(queries, corpus, relevant_docs) -> None:
    with pytest.raises(ValueError, match="needs at least one query with at least one relevant document"):
        InformationRetrievalEvaluator(queries=queries, corpus=corpus, relevant_docs=relevant_docs)


@pytest.fixture
def bow_model() -> SentenceTransformer:
    return SentenceTransformer(
        modules=[BoW(["lithium", "battery", "recycling", "safety"])], similarity_fn_name="dot", device="cpu"
    )


@pytest.mark.parametrize("corpus_chunk_size", [1, 4])
def test_graded_ndcg_counts_unretrieved_judgments(bow_model: SentenceTransformer, corpus_chunk_size: int) -> None:
    # In dot-product order: an explicitly irrelevant result, a partial answer, an unjudged
    # result, and the most relevant answer. Only the first three are retrieved.
    evaluator = InformationRetrievalEvaluator(
        queries={"q": "lithium battery recycling"},
        corpus={
            "warranty": "lithium battery recycling warranty",
            "schedule": "battery recycling schedule",
            "charging": "battery charging guide",
            "instructions": "take used cells to a collection point",
        },
        relevant_docs={"q": {"warranty": 0, "schedule": 1.5, "instructions": 3}},
        corpus_chunk_size=corpus_chunk_size,
        accuracy_at_k=[1, 3],
        precision_recall_at_k=[1, 3],
        mrr_at_k=[3],
        ndcg_at_k=[1, 3],
        map_at_k=[3],
    )
    scores = evaluator(bow_model)

    second_rank_gain = 1.5 / log2(3)
    assert scores == pytest.approx(
        {
            "dot_accuracy@1": 0,
            "dot_accuracy@3": 1,
            "dot_precision@1": 0,
            "dot_precision@3": 1 / 3,
            "dot_recall@1": 0,
            "dot_recall@3": 1 / 2,
            "dot_mrr@3": 1 / 2,
            "dot_ndcg@1": 0,
            "dot_ndcg@3": second_rank_gain / (3 + second_rank_gain),
            "dot_map@3": 1 / 4,
        }
    )


@pytest.mark.parametrize("scale", [1, 5.5e307], ids=["ordinary", "large-finite-gains"])
def test_graded_order_distinguishes_two_positive_results(bow_model: SentenceTransformer, scale: float) -> None:
    def evaluate(query: str) -> dict[str, float]:
        evaluator = InformationRetrievalEvaluator(
            queries={"q": query},
            corpus={"guide": "lithium battery recycling", "notice": "lithium battery safety"},
            relevant_docs={"q": {"guide": 3 * scale, "notice": scale}},
            ndcg_at_k=[1, 2],
        )
        return evaluator(bow_model)

    best_first = evaluate("battery recycling")
    best_second = evaluate("battery safety")

    assert best_first["dot_ndcg@1"] == best_first["dot_ndcg@2"] == 1.0
    assert best_second["dot_ndcg@1"] == pytest.approx(1 / 3)
    assert best_second["dot_ndcg@2"] == pytest.approx((1 + 3 / log2(3)) / (3 + 1 / log2(3)))
    for metric in best_first:
        if "ndcg" not in metric:
            assert best_first[metric] == best_second[metric]


def test_graded_binary_gains_match_sets_in_mixed_queries(bow_model: SentenceTransformer) -> None:
    queries = {"recycle": "battery recycling", "hazards": "battery safety", "unjudged": "lithium"}
    corpus = {"guide": "battery recycling", "notice": "battery safety"}
    binary = {"recycle": {"guide"}, "hazards": {"notice"}}
    mixed = {"recycle": {"guide": 1, "notice": 0}, "hazards": {"notice"}, "unjudged": {"guide": 0}}

    baseline = InformationRetrievalEvaluator(queries, corpus, binary)(bow_model)
    assert InformationRetrievalEvaluator(queries, corpus, mixed)(bow_model) == baseline


@pytest.mark.parametrize("judgments", [{}, {"guide": 0}])
def test_graded_queries_require_some_positive_gain(judgments: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="needs at least one query with at least one relevant document"):
        InformationRetrievalEvaluator(
            queries={"q": "battery safety"},
            corpus={"guide": "battery transport guide"},
            relevant_docs={"q": judgments},
        )


@pytest.mark.parametrize("score", [-1, float("nan"), float("inf"), "2"], ids=["negative", "nan", "inf", "string"])
def test_graded_invalid_score_identifies_the_judgment(score: float | str) -> None:
    with pytest.raises(ValueError, match="finite, non-negative") as exc:
        InformationRetrievalEvaluator(
            queries={"disposal": "how do I recycle a battery"},
            corpus={"guide": "recycling instructions"},
            relevant_docs={"disposal": {"guide": score}},
        )
    assert "disposal" in str(exc.value)
    assert "guide" in str(exc.value)
