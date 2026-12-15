from __future__ import annotations

from pathlib import Path

import pytest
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


@pytest.fixture
def word_embeddings() -> WordEmbeddings:
    tokenizer = WhitespaceTokenizer(vocab=["hello", "world"])
    return WordEmbeddings(tokenizer, embedding_weights=[[3.0, 4.0], [0.0, 0.0]])


@pytest.mark.parametrize("use_module", [True, False], ids=["module", "encode"])
def test_normalize_float16_sentences(word_embeddings: WordEmbeddings, use_module: bool) -> None:
    modules: list[torch.nn.Module] = [word_embeddings, Pooling(2)]
    if use_module:
        modules.append(Normalize())
    model = SentenceTransformer(modules=modules, device="cpu").half()

    embeddings = model.encode(["hello", ""], normalize_embeddings=not use_module, convert_to_tensor=True)
    torch.testing.assert_close(embeddings, torch.tensor([[0.6, 0.8], [0.0, 0.0]], dtype=torch.float16))


@pytest.mark.parametrize("use_module", [True, False], ids=["module", "encode"])
def test_normalize_float16_tokens(word_embeddings: WordEmbeddings, use_module: bool) -> None:
    modules: list[torch.nn.Module] = [word_embeddings]
    if use_module:
        modules.append(Normalize(module_input_name="token_embeddings"))
    model = MultiVectorEncoder(modules=modules, device="cpu").half()

    embeddings = model.encode("hello world", normalize_embeddings=not use_module)
    torch.testing.assert_close(embeddings, torch.tensor([[0.6, 0.8], [0.0, 0.0]], dtype=torch.float16))
