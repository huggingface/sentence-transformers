from __future__ import annotations

from pathlib import Path

import torch

from sentence_transformers import MultiVectorEncoder, SentenceTransformer
from sentence_transformers.base.modules import Normalize
from sentence_transformers.sentence_transformer.modules import Pooling, WordEmbeddings
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer


def test_normalize_save_load_custom_keys(tmp_path: Path) -> None:
    normalize = Normalize(module_input_name="token_embeddings", module_output_name="normalized_tokens")
    normalize.save(str(tmp_path))

    loaded_normalize = Normalize.load(str(tmp_path), local_files_only=True)
    assert loaded_normalize.module_input_name == "token_embeddings"
    assert loaded_normalize.module_output_name == "normalized_tokens"

    embeddings = torch.randn(2, 3, 4)
    expected = normalize({"token_embeddings": embeddings})
    actual = loaded_normalize({"token_embeddings": embeddings})
    assert torch.equal(actual["normalized_tokens"], expected["normalized_tokens"])


def test_normalize_float16_zero_rows_via_model_encode() -> None:
    tokenizer = WhitespaceTokenizer(vocab=["hello", "world"])
    weights = torch.tensor([[3.0, 4.0], [0.0, 0.0]], dtype=torch.float32)
    expected = torch.tensor([[0.6, 0.8], [0.0, 0.0]], dtype=torch.float16)

    st_with_norm = SentenceTransformer(
        modules=[WordEmbeddings(tokenizer=tokenizer, embedding_weights=weights.clone()), Pooling(2), Normalize()],
        device="cpu",
    ).half()
    torch.testing.assert_close(st_with_norm.encode(["hello", "oov"], convert_to_tensor=True), expected)

    st_encode_norm = SentenceTransformer(
        modules=[WordEmbeddings(tokenizer=tokenizer, embedding_weights=weights.clone()), Pooling(2)],
        device="cpu",
    ).half()
    torch.testing.assert_close(
        st_encode_norm.encode(["hello", "oov"], normalize_embeddings=True, convert_to_tensor=True), expected
    )

    mve_with_norm = MultiVectorEncoder(
        modules=[
            WordEmbeddings(tokenizer=tokenizer, embedding_weights=weights.clone()),
            Normalize(module_input_name="token_embeddings"),
        ],
        device="cpu",
    ).half()
    torch.testing.assert_close(mve_with_norm.encode(["hello world"])[0], expected)

    mve_encode_norm = MultiVectorEncoder(
        modules=[WordEmbeddings(tokenizer=tokenizer, embedding_weights=weights.clone())],
        device="cpu",
    ).half()
    torch.testing.assert_close(mve_encode_norm.encode(["hello world"], normalize_embeddings=True)[0], expected)
