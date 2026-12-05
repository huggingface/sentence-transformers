from __future__ import annotations

import math

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.evaluation import SparseInformationRetrievalEvaluator
from sentence_transformers.sparse_encoder.modules import SparseStaticEmbedding


@pytest.fixture
def sparse_tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "alpha": 2, "beta": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=16
    )


@pytest.mark.parametrize(
    "corpus_override, device",
    [("model", "cpu"), ("sparse", "cpu"), ("dense", "cpu"), ("sparse", "cuda"), ("dense", "cuda")],
)
def test_corpus_overrides(corpus_override: str, device: str, sparse_tokenizer: PreTrainedTokenizerFast) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    query_model = SparseEncoder(
        modules=[SparseStaticEmbedding(sparse_tokenizer, weight=torch.tensor([0.0, 0.0, 2.0, 1.0]))], device=device
    )
    corpus_model = SparseEncoder(
        modules=[SparseStaticEmbedding(sparse_tokenizer, weight=torch.tensor([0.0, 0.0, 0.0, 2.0]))], device=device
    )
    for model in (query_model, corpus_model):
        model.model_card_data.generate_widget_examples = False

    evaluator = SparseInformationRetrievalEvaluator(
        queries={"q": "alpha beta"},
        corpus={"irrelevant": "alpha", "relevant": "beta"},
        relevant_docs={"q": {"relevant"}},
        corpus_chunk_size=1,
        accuracy_at_k=[1],
        precision_recall_at_k=[1],
        mrr_at_k=[1],
        ndcg_at_k=[1],
        map_at_k=[1],
        write_csv=False,
    )

    if corpus_override == "model":
        kwargs = {"corpus_model": corpus_model}
    else:
        corpus_embeddings = corpus_model.encode_document(["alpha", "beta"], convert_to_sparse_tensor=True)
        if corpus_override == "dense":
            corpus_embeddings = corpus_embeddings.to_dense()
        kwargs = {"corpus_embeddings": corpus_embeddings}

    metrics = evaluator(query_model, **kwargs)

    # Only the document encoder ranks beta above alpha for the query.
    assert metrics["dot_ndcg@1"] == 1.0
    assert metrics["dot_recall@1"] == 1.0
    assert metrics["corpus_active_dims"] == 0.5
    assert metrics["avg_flops"] == 0.5


def test_graded_relevance_with_sparse_dot_product(sparse_tokenizer: PreTrainedTokenizerFast) -> None:
    model = SparseEncoder(modules=[SparseStaticEmbedding(sparse_tokenizer)], device="cpu")
    evaluator = SparseInformationRetrievalEvaluator(
        queries={"q": "alpha beta"},
        corpus={"both": "alpha beta", "one": "alpha"},
        relevant_docs={"q": {"both": 0, "one": 1, "missing": 3}},
        ndcg_at_k=[2],
        precision_recall_at_k=[2],
        corpus_chunk_size=1,
    )
    metrics = evaluator(model)
    # Term overlap ranks the zero-grade document first; the highest grade is absent from the corpus.
    discount = 1 / math.log2(3)
    assert metrics["dot_ndcg@2"] == pytest.approx(discount / (3 + discount))
    assert metrics["dot_precision@2"] == 0.5
    assert metrics["dot_recall@2"] == 0.5
