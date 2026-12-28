from __future__ import annotations

import pytest

from sentence_transformers.sparse_encoder.evaluation import SparseTranslationEvaluator
from sentence_transformers.util import cos_sim


@pytest.mark.parametrize("similarity_fct,expected", [(None, 512 / 513), (cos_sim, 1.0)])
def test_sparse_translation_across_blocks(sparse_static_embedding_model, similarity_fct, expected):
    model = sparse_static_embedding_model
    sentences = ["alpha beta"] * 512 + ["alpha"]

    metrics = SparseTranslationEvaluator(sentences, sentences, similarity_fct=similarity_fct)(model)

    assert metrics["src2trg_accuracy"] == metrics["trg2src_accuracy"] == expected
    assert metrics["active_dims"] > 0
