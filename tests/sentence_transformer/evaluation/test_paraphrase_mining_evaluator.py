"""
Tests the correct computation of evaluation scores from BinaryClassificationEvaluator
"""

from __future__ import annotations

import json
from collections import defaultdict
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import ParaphraseMiningEvaluator
from sentence_transformers.sentence_transformer.modules import BoW


def test_ParaphraseMiningEvaluator(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    """Tests that the ParaphraseMiningEvaluator can be loaded"""
    model = stsb_bert_tiny_model
    sentences = {
        0: "Hello World",
        1: "Hello World!",
        2: "The cat is on the table",
        3: "On the table the cat is",
    }
    data_eval = ParaphraseMiningEvaluator(sentences, [(0, 1), (2, 3)])
    metrics = data_eval(model, output_path=str(tmp_path))
    assert metrics[data_eval.primary_metric] > 0.99


@pytest.mark.parametrize("add_transitive_closure", [False, True])
def test_get_config_dict_reports_add_transitive_closure_flag(add_transitive_closure: bool) -> None:
    """get_config_dict must report the ``add_transitive_closure`` init flag, not the static method
    of the same name, so that the config can be serialized into the model card."""
    sentences = {
        0: "Hello World",
        1: "Hello World!",
        2: "The cat is on the table",
    }
    data_eval = ParaphraseMiningEvaluator(sentences, [(0, 1), (1, 2)], add_transitive_closure=add_transitive_closure)
    config = data_eval.get_config_dict()
    assert config["add_transitive_closure"] is add_transitive_closure
    # The model card renders this config with json.dumps, so it must be JSON-serializable
    json.dumps(config)


def test_add_transitive_closure_flag_still_expands_duplicates() -> None:
    """Passing ``add_transitive_closure=True`` must still apply the transitive closure to the duplicates."""
    sentences = {
        0: "Hello World",
        1: "Hello World!",
        2: "The cat is on the table",
    }
    without_closure = ParaphraseMiningEvaluator(sentences, [(0, 1), (1, 2)])
    with_closure = ParaphraseMiningEvaluator(sentences, [(0, 1), (1, 2)], add_transitive_closure=True)
    assert without_closure.total_num_duplicates == 2
    # (0, 1), (1, 2) and the transitively closed (0, 2)
    assert with_closure.total_num_duplicates == 3


@pytest.mark.parametrize("non_duplicate_id", ["a", "c"])
def test_add_transitive_closure_ignores_non_duplicate_pairs(non_duplicate_id: str) -> None:
    sentences = {
        "a": "Hello World",
        "b": "Hello World!",
        "c": "Hello, World!",
        "d": "The cat is on the table",
    }
    duplicates = defaultdict(lambda: defaultdict(bool))
    duplicates["a"]["b"] = duplicates["b"]["a"] = True
    duplicates["b"]["c"] = duplicates["c"]["b"] = True
    duplicates[non_duplicate_id]["d"] = duplicates["d"][non_duplicate_id] = False
    evaluator = ParaphraseMiningEvaluator(sentences, duplicates_dict=duplicates, add_transitive_closure=True)
    assert evaluator.total_num_duplicates == 3
    assert evaluator.duplicates["a"]["c"]
    assert evaluator.duplicates["c"]["a"]
    for id in ("a", "b", "c"):
        assert not evaluator.duplicates[id]["d"]
        assert not evaluator.duplicates["d"][id]


@pytest.mark.parametrize("duplicate_pair", [("a", "b"), ("a", "c"), ("b", "c")])
def test_tied_scores_have_attainable_metrics(duplicate_pair: tuple[str, str]) -> None:
    model = SentenceTransformer(modules=[BoW(["same"])], device="cpu")
    evaluator = ParaphraseMiningEvaluator(
        {"a": "same", "b": "same", "c": "same"}, duplicates_list=[duplicate_pair], write_csv=False
    )
    metrics = evaluator(model)
    assert metrics["average_precision"] == pytest.approx(average_precision_score([1, 0, 0], [1, 1, 1]))
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == pytest.approx(0.5)


@pytest.mark.parametrize("corpus_chunk_size", [1, 2, 4])
def test_tied_top_k_across_chunks(corpus_chunk_size: int, inference_device: str) -> None:
    model = SentenceTransformer(modules=[BoW(["red", "car", "apple", "automobile", "blue"])], device=inference_device)
    texts = {"a": "red car", "b": "red apple", "c": "red automobile", "d": "blue automobile"}
    evaluator = ParaphraseMiningEvaluator(
        texts, [("a", "c")], top_k=1, query_chunk_size=2, corpus_chunk_size=corpus_chunk_size, write_csv=False
    )

    # Each sentence picks its earliest equally similar neighbour. The pairs are ab, ac and cd.
    metrics = evaluator(model)
    assert metrics["recall"] == 1.0
    assert metrics["average_precision"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(0.5)


def test_evaluation_does_not_store_unlabeled_pairs() -> None:
    model = SentenceTransformer(modules=[BoW(["red", "blue"])], device="cpu")
    texts = {"a": "red", "b": "red", "c": "blue"}
    labels = {"a": {"b": True}, "b": {"a": True}}
    evaluator = ParaphraseMiningEvaluator(texts, duplicates_dict=labels, write_csv=False)

    assert evaluator(model)["average_precision"] == 1.0
    assert evaluator.duplicates == labels


def test_mixed_score_groups_match_threshold_metrics() -> None:
    model = SentenceTransformer(modules=[BoW(["red", "blue"])], device="cpu")
    texts = {"a": "red", "b": "red", "c": "red blue", "d": "blue"}
    duplicates = [("a", "b"), ("a", "c"), ("b", "c")]
    evaluator = ParaphraseMiningEvaluator(texts, duplicates_list=duplicates, write_csv=False)
    metrics = evaluator(model)
    embeddings = model.encode(list(texts.values()), normalize_embeddings=True)
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    keys = list(texts)
    labels = np.array([(keys[i], keys[j]) in duplicates for i, j in pairs])
    scores = np.array([embeddings[i] @ embeddings[j] for i, j in pairs])
    assert metrics["average_precision"] == pytest.approx(average_precision_score(labels, scores))
    assert metrics["f1"] == pytest.approx(max(f1_score(labels, scores >= threshold) for threshold in scores))
    assert metrics["f1"] == pytest.approx(f1_score(labels, scores >= metrics["threshold"]))


@pytest.mark.parametrize("similarity_fn_name", ["cosine", "dot", "euclidean", "manhattan"])
def test_ParaphraseMiningEvaluator_uses_model_similarity(similarity_fn_name: str) -> None:
    """Candidate pairs are scored with the model's similarity function, not always cosine."""
    model = SentenceTransformer(
        modules=[BoW(["red", "blue", "green"])], similarity_fn_name=similarity_fn_name, device="cpu"
    )
    texts = {"a": "red", "b": "red red red blue", "c": "blue green", "d": "green", "e": "red blue green"}
    duplicates = [("a", "b"), ("c", "d")]
    evaluator = ParaphraseMiningEvaluator(texts, duplicates_list=duplicates, write_csv=False)
    metrics = evaluator(model)

    embeddings = model.encode(list(texts.values()), convert_to_tensor=True)
    scores_matrix = model.similarity(embeddings, embeddings)
    keys = list(texts)
    pairs = [(i, j) for i in range(len(keys)) for j in range(i + 1, len(keys))]
    labels = np.array([(keys[i], keys[j]) in duplicates for i, j in pairs])
    scores = np.array([scores_matrix[i, j].item() for i, j in pairs])
    assert metrics["average_precision"] == pytest.approx(average_precision_score(labels, scores))


@pytest.mark.parametrize("add_transitive_closure", [False, True])
def test_duplicates_dict_accepts_plain_dict(add_transitive_closure: bool) -> None:
    model = SentenceTransformer(modules=[BoW(["red", "blue"])], device="cpu")
    texts = {"a": "red", "b": "red", "c": "blue", "d": "red blue"}
    duplicates = {"a": {"a": True, "b": True, "d": False}, "b": {"a": True}}
    evaluator = ParaphraseMiningEvaluator(
        texts,
        duplicates_list=[("b", "c")],
        duplicates_dict=duplicates,
        add_transitive_closure=add_transitive_closure,
        write_csv=False,
    )
    assert evaluator.total_num_duplicates == (3 if add_transitive_closure else 2)

    metrics = evaluator(model)
    expected = ParaphraseMiningEvaluator(
        texts,
        duplicates_list=[("a", "b"), ("b", "c")],
        add_transitive_closure=add_transitive_closure,
        write_csv=False,
    )(model)
    assert metrics == pytest.approx(expected)
    assert duplicates == {"a": {"a": True, "b": True, "d": False}, "b": {"a": True}}


def test_model_can_be_pickled_for_workers_after_paraphrase_evaluation() -> None:
    model = SentenceTransformer(modules=[BoW(["red", "blue"])], device="cpu")
    evaluator = ParaphraseMiningEvaluator({"a": "red", "b": "red", "c": "blue"}, duplicates_list=[("a", "b")])
    evaluator(model)

    ForkingPickler.dumps(model)
