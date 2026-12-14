from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import Mock

import pytest

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.evaluation import SparseTripletEvaluator


def test_triplet_sparsity_uses_explicit_roles() -> None:
    evaluator = SparseTripletEvaluator(anchors=["a"], positives=["p"], negatives=["n"])
    model = Mock()
    model.sparsity.return_value = {"active_dims": 2, "sparsity_ratio": 0.5}

    for role in ["negative", "anchor", "positive", "negative"]:
        evaluator.embed_inputs(model, [role], encode_fn_name="query" if role == "anchor" else "document", role=role)

    assert dict(evaluator.sparsity_stats) == {
        "anchor_active_dims": [2],
        "anchor_sparsity_ratio": [0.5],
        "positive_active_dims": [2],
        "positive_sparsity_ratio": [0.5],
        "negative_active_dims": [2, 2],
        "negative_sparsity_ratio": [0.5, 0.5],
    }
    assert model.encode_query.call_count == 1
    assert model.encode_document.call_count == 3
    for call in model.encode_query.call_args_list + model.encode_document.call_args_list:
        assert "role" not in call.kwargs


@pytest.mark.parametrize("similarity_fn_names", [None, ["dot"], ["cosine", "dot"]])
def test_triplet_evaluator_csv_columns_are_aligned(
    sparse_static_embedding_model: SparseEncoder, tmp_path: Path, similarity_fn_names: list[str] | None
) -> None:
    model = sparse_static_embedding_model
    evaluator = SparseTripletEvaluator(
        anchors=["A man is eating food.", "The girl plays guitar."],
        positives=["A man eats something.", "A woman plays a guitar."],
        negatives=["The sky is blue.", "A cat sits outside."],
        similarity_fn_names=similarity_fn_names,
    )
    names = similarity_fn_names or [model.similarity_fn_name]
    sparsity_names = [
        f"{prefix}_{metric}"
        for prefix in ["anchor", "positive", "negative"]
        for metric in ["active_dims", "sparsity_ratio"]
    ]
    csv_names = [f"accuracy_{fn}" for fn in names] + sparsity_names
    metric_names = [f"{fn}_accuracy" for fn in names] + sparsity_names
    results = [evaluator(model, output_path=str(tmp_path), epoch=i, steps=i * 10) for i in range(2)]

    with open(tmp_path / evaluator.csv_file, newline="", encoding="utf-8") as f:
        header, *rows = list(csv.reader(f))

    assert header == ["epoch", "steps", *csv_names]
    assert len(rows) == 2
    for i, (row, metrics) in enumerate(zip(rows, results)):
        assert [float(value) for value in row] == pytest.approx([i, i * 10, *[metrics[key] for key in metric_names]])
