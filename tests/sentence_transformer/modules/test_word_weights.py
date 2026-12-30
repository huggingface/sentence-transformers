from __future__ import annotations

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Dense, Pooling, WordEmbeddings, WordWeights
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_word_weights_encode_with_dense_preserves_dtype(dtype: torch.dtype) -> None:
    vocab = ["PAD", "red", "blue"]
    weights = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    dense_weight = torch.tensor([[1.0, 0.5], [-0.5, 1.0]])
    dense_bias = torch.tensor([0.25, -0.25])

    def build_model() -> SentenceTransformer:
        return SentenceTransformer(
            modules=[
                WordEmbeddings(WhitespaceTokenizer(vocab), weights.clone()),
                WordWeights(vocab, {"red": 2.0}),
                Pooling(2),
                Dense(2, 2, init_weight=dense_weight.clone(), init_bias=dense_bias.clone()),
            ],
            device="cpu",
        )

    expected = build_model().encode(["red blue", "blue"], convert_to_tensor=True)
    model = build_model().to(dtype=dtype)
    output = model.encode(["red blue", "blue"], convert_to_tensor=True)

    assert output.dtype == dtype
    torch.testing.assert_close(output, expected.to(dtype))

    numpy_output = model.encode(["red blue", "blue"])
    assert numpy_output.shape == (2, 2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_word_weights_forward_preserves_dtype_and_gradients(dtype: torch.dtype) -> None:
    vocab = ["PAD", "red", "blue"]
    word_weights = WordWeights(vocab, {"red": 2.0, "blue": 0.5}).to(dtype=dtype)

    input_ids = torch.tensor([[1, 2], [2, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.long)
    token_embeddings = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
        dtype=dtype,
        requires_grad=True,
    )

    out = word_weights(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_embeddings": token_embeddings,
        }
    )

    assert out["token_embeddings"].dtype == dtype
    assert out["token_weights_sum"].dtype == dtype
    torch.testing.assert_close(out["token_weights_sum"], torch.tensor([2.5, 0.5], dtype=dtype))
    expected_embeddings = torch.tensor(
        [[[2.0, 4.0], [1.5, 2.0]], [[2.5, 3.0], [0.0, 0.0]]],
        dtype=dtype,
    )
    torch.testing.assert_close(out["token_embeddings"], expected_embeddings)

    (out["token_embeddings"].sum() + out["token_weights_sum"].sum()).backward()
    assert token_embeddings.grad is not None
    assert token_embeddings.grad.dtype == dtype
    assert word_weights.emb_layer.weight.grad is not None
    assert word_weights.emb_layer.weight.grad.dtype == dtype


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pooling_mode", ["mean", "mean_sqrt_len_tokens", "weightedmean"])
def test_word_weights_pooling_modes_with_dense_preserve_dtype(dtype: torch.dtype, pooling_mode: str) -> None:
    vocab = ["PAD", "red", "blue"]
    words = WordEmbeddings(WhitespaceTokenizer(vocab), torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    model = SentenceTransformer(
        modules=[words, WordWeights(vocab, {"red": 2.0}), Pooling(2, pooling_mode=pooling_mode), Dense(2, 2)],
        device="cpu",
    ).to(dtype=dtype)

    output = model.encode(["red blue", "blue"], convert_to_tensor=True)
    assert output.dtype == dtype
    assert torch.isfinite(output).all()
