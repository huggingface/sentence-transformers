from __future__ import annotations

import pytest

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.evaluation import SparseRerankingEvaluator
from sentence_transformers.util import cos_sim


@pytest.mark.parametrize("use_batched_encoding", [True, False])
@pytest.mark.parametrize(
    "similarity_fn_name, similarity_fct, expected_score",
    [("dot", None, 1.0), ("cosine", None, 0.0), ("dot", cos_sim, 0.0)],
)
def test_reranking_evaluator_similarity(
    sparse_static_embedding_model: SparseEncoder,
    use_batched_encoding: bool,
    similarity_fn_name: str,
    similarity_fct,
    expected_score: float,
) -> None:
    model = sparse_static_embedding_model
    model.similarity_fn_name = similarity_fn_name
    evaluator = SparseRerankingEvaluator(
        samples=[{"query": "alpha beta", "positive": ["alpha beta gamma delta epsilon"], "negative": ["alpha"]}],
        at_k=1,
        write_csv=False,
        use_batched_encoding=use_batched_encoding,
        similarity_fct=similarity_fct,
    )

    metrics = evaluator(model)
    assert metrics["mrr@1"] == expected_score
    assert metrics["ndcg@1"] == expected_score


@pytest.mark.parametrize("use_batched_encoding", [True, False])
def test_reranking_corpus_sparsity_weights_documents(
    sparse_static_embedding_model: SparseEncoder, use_batched_encoding: bool
) -> None:
    model = sparse_static_embedding_model
    evaluator = SparseRerankingEvaluator(
        samples=[
            {"query": "alpha", "positive": ["alpha"], "negative": ["beta"]},
            {
                "query": "alpha beta gamma",
                "positive": ["alpha beta gamma"],
                "negative": ["gamma beta alpha", "alpha gamma beta", "gamma alpha beta"],
            },
        ],
        write_csv=False,
        use_batched_encoding=use_batched_encoding,
    )

    metrics = evaluator(model)
    expected_active_dims = (2 * 1 + 4 * 3) / 6
    expected_sparsity_ratio = 1 - expected_active_dims / model.get_embedding_dimension()
    assert metrics["corpus_active_dims"] == pytest.approx(expected_active_dims)
    assert metrics["corpus_sparsity_ratio"] == pytest.approx(expected_sparsity_ratio)
