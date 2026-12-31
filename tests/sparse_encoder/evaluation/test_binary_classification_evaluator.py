from __future__ import annotations

import csv
from pathlib import Path

import pytest

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.evaluation import SparseBinaryClassificationEvaluator


def test_repeated_sentences_preserve_pair_order(sparse_static_embedding_model: SparseEncoder) -> None:
    evaluator = SparseBinaryClassificationEvaluator(
        sentences1=["cat", "big dog", "cat", "big dog", "cat"],
        sentences2=["big dog", "big dog", "cat", "cat", "cat"],
        labels=[0, 1, 1, 0, 1],
        similarity_fn_names=["cosine", "dot", "euclidean", "manhattan"],
    )
    metrics = evaluator(sparse_static_embedding_model)

    # Sparsity is measured over the two unique texts, while scores use all five pairs.
    assert metrics["active_dims"] == 1.5
    for name in evaluator.similarity_fn_names:
        assert metrics[f"{name}_accuracy"] == 1.0
        assert metrics[f"{name}_ap"] == 1.0


@pytest.mark.parametrize("similarity_fn_names", [None, ["dot"], ["cosine", "dot"]])
def test_binary_classification_evaluator_csv_columns_are_aligned(
    sparse_static_embedding_model: SparseEncoder, tmp_path: Path, similarity_fn_names: list[str] | None
) -> None:
    model = sparse_static_embedding_model
    evaluator = SparseBinaryClassificationEvaluator(
        sentences1=["A man is eating food.", "A cat sits outside.", "The girl plays guitar."],
        sentences2=["A man eats something.", "The sky is blue.", "A woman plays a guitar."],
        labels=[1, 0, 1],
        similarity_fn_names=similarity_fn_names,
    )
    metric_names = [
        f"{fn}_{metric}"
        for fn in similarity_fn_names or [model.similarity_fn_name]
        for metric in ["accuracy", "accuracy_threshold", "f1", "precision", "recall", "f1_threshold", "ap", "mcc"]
    ] + ["active_dims", "sparsity_ratio"]
    results = [evaluator(model, output_path=str(tmp_path), epoch=i, steps=i * 10) for i in range(2)]

    with open(tmp_path / evaluator.csv_file, newline="", encoding="utf-8") as f:
        header, *rows = list(csv.reader(f))

    assert header == ["epoch", "steps", *metric_names]
    assert len(rows) == 2
    for i, (row, metrics) in enumerate(zip(rows, results)):
        assert [float(value) for value in row] == pytest.approx([i, i * 10, *[metrics[key] for key in metric_names]])
