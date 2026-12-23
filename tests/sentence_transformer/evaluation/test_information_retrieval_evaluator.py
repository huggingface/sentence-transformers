from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.base.evaluation import SequentialEvaluator
from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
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


def test_map_at_k_divides_by_all_relevant_docs():
    """MAP@k must divide by all known relevant docs, not min(k, #relevant).

    With 200 relevant docs and a perfect ranking at k=100, only the first 100
    relevant docs are inside the cutoff, so MAP@100 must be 0.5 — the same
    value Recall@100 reports — not a perfect 1.0.
    """
    queries = {"q0": "query"}
    corpus = {f"d{i}": f"doc {i}" for i in range(250)}
    relevant_docs = {"q0": {f"d{i}" for i in range(200)}}
    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="test",
        accuracy_at_k=[100],
        precision_recall_at_k=[100],
        mrr_at_k=[100],
        ndcg_at_k=[100],
        map_at_k=[100],
        write_csv=False,
    )
    ranking = [{"corpus_id": f"d{i}", "score": 1.0 - i * 0.001} for i in range(250)]
    metrics = ir_evaluator.compute_metrics([ranking])
    assert metrics["map@k"][100] == pytest.approx(0.5, abs=1e-9)
    assert metrics["recall@k"][100] == pytest.approx(0.5, abs=1e-9)


def test_map_at_k_with_fewer_relevant_docs_than_k():
    """When #relevant < k, a perfect ranking still scores MAP@k = 1.0."""
    queries = {"q0": "query"}
    corpus = {f"d{i}": f"doc {i}" for i in range(10)}
    relevant_docs = {"q0": {"d0", "d1", "d2"}}
    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="test",
        accuracy_at_k=[10],
        precision_recall_at_k=[10],
        mrr_at_k=[10],
        ndcg_at_k=[10],
        map_at_k=[10],
        write_csv=False,
    )
    ranking = [{"corpus_id": f"d{i}", "score": 1.0 - i * 0.001} for i in range(10)]
    metrics = ir_evaluator.compute_metrics([ranking])
    assert metrics["map@k"][10] == pytest.approx(1.0, abs=1e-9)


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


def test_evaluator_name_matches_score_function(test_data, mock_model):
    retrieval = InformationRetrievalEvaluator(*test_data, name="cosine")
    evaluator = SequentialEvaluator([retrieval])

    for epoch in range(2):
        results = evaluator(mock_model, epoch=epoch)
        assert retrieval.primary_metric == "cosine_cosine_ndcg@10"
        assert results["sequential_score"] == results[retrieval.primary_metric]


def test_ndcg_with_different_numbers_of_relevant_documents(mock_model):
    evaluator = InformationRetrievalEvaluator(
        queries={"q1": "car", "q2": "car", "q3": "car"},
        corpus={"a": "car", "b": "car vehicle", "c": "fruit"},
        relevant_docs={"q1": {"b"}, "q2": {"a", "b", "c"}, "q3": {"c"}},
        ndcg_at_k=[2, 1],
    )
    scores = evaluator(mock_model)

    assert scores["cosine_ndcg@1"] == pytest.approx(1 / 3)
    assert scores["cosine_ndcg@2"] == pytest.approx((1 / math.log2(3) + 1) / 3)


def test_repeated_cutoffs_preserve_scores_and_headers(test_data, mock_model):
    baseline = InformationRetrievalEvaluator(*test_data, accuracy_at_k=[3, 1], mrr_at_k=[1])
    repeated = InformationRetrievalEvaluator(*test_data, accuracy_at_k=[3, 1, 3], mrr_at_k=[1, 1])

    assert repeated(mock_model) == baseline(mock_model)
    assert repeated.accuracy_at_k == [3, 1]
    assert repeated.csv_headers == baseline.csv_headers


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


def test_export_predictions_with_in_memory_media(mock_model, tmp_path: Path):
    image = torch.zeros(3, 16, 16)
    queries = {
        "text": "car",
        "image": image,
        "mixed": {"text": "car", "image": image},
        "path": {"text": "car", "image": "car.png"},
    }
    mock_model.encode_query = lambda inputs, **kwargs: mock_model.encode(["car"] * len(inputs))
    evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus={"d0": "fruit", "d1": "car"},
        relevant_docs={query_id: {"d1"} for query_id in queries},
        write_predictions=True,
        write_csv=False,
    )
    assert evaluator(mock_model, output_path=str(tmp_path)) == evaluator(mock_model)

    with (tmp_path / "Information-Retrieval_evaluation_predictions_cosine.jsonl").open() as predictions:
        rows = {row["query_id"]: row for row in map(json.loads, predictions)}
    assert rows["text"]["query"] == "car"
    assert rows["image"]["query"] is None
    assert rows["mixed"]["query"] is None
    assert rows["path"]["query"] == queries["path"]
    assert all(row["results"][0]["corpus_id"] == "d1" for row in rows.values())
    assert queries["mixed"]["image"] is image


@pytest.mark.parametrize("corpus_chunk_size", [1, 2, 3, 4, 6])
def test_ranking_follows_score_then_corpus_id(mock_model, tmp_path: Path, corpus_chunk_size: int):
    corpus = {"d5": "car vehicle", "d3": "car", "d1": "car", "d0": "pokemon", "d4": "fruit vegetable", "d2": "fruit"}
    queries = {"q0": "car", "q1": "pokemon", "q2": "fruit", "q3": "car vehicle"}
    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs={"q0": {"d1"}, "q1": {"d0"}, "q2": {"d2"}, "q3": {"d5"}},
        corpus_chunk_size=corpus_chunk_size,
        accuracy_at_k=[2],
        precision_recall_at_k=[2],
        mrr_at_k=[2],
        ndcg_at_k=[2],
        map_at_k=[2],
        write_csv=False,
        write_predictions=True,
    )
    ir_evaluator(mock_model, output_path=str(tmp_path))

    with (tmp_path / "Information-Retrieval_evaluation_predictions_cosine.jsonl").open() as predictions:
        rankings = {
            row["query_id"]: [hit["corpus_id"] for hit in row["results"]] for row in map(json.loads, predictions)
        }
    assert rankings == {"q0": ["d1", "d3"], "q1": ["d0", "d1"], "q2": ["d2", "d4"], "q3": ["d5", "d1"]}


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
