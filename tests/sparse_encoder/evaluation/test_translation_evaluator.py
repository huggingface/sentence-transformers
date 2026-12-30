from __future__ import annotations

import pytest

from sentence_transformers.sparse_encoder.evaluation import SparseTranslationEvaluator


@pytest.mark.parametrize("similarity_fn_name,expected", [("dot", 512 / 513), ("cosine", 1.0)])
def test_sparse_translation_across_blocks(sparse_static_embedding_model, similarity_fn_name, expected):
    model = sparse_static_embedding_model
    model.similarity_fn_name = similarity_fn_name
    sentences = ["alpha beta"] * 512 + ["alpha"]

    metrics = SparseTranslationEvaluator(sentences, sentences)(model)

    assert metrics["src2trg_accuracy"] == metrics["trg2src_accuracy"] == expected
    assert metrics["active_dims"] > 0
