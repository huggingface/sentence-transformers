from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.modules import SparseStaticEmbedding
from tests.sparse_encoder.utils import sparse_allclose


@pytest.fixture
def word_level_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "alpha": 2, "beta": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", model_max_length=32)


@pytest.mark.parametrize("inference_device", ["cpu", "cuda"], indirect=True)
@pytest.mark.parametrize("convert_to_sparse_tensor", [True, False])
@pytest.mark.parametrize("save_to_cpu", [True, False])
def test_sparse_encoder_restores_input_order_across_batches(
    word_level_tokenizer: PreTrainedTokenizerFast,
    inference_device: str,
    convert_to_sparse_tensor: bool,
    save_to_cpu: bool,
) -> None:
    module = SparseStaticEmbedding(word_level_tokenizer, weight=torch.tensor([0.0, 3.0, 2.0, 1.0]))
    model = SparseEncoder(modules=[module], device=inference_device)
    embeddings = model.encode(
        ["beta", "", "alpha beta", "unknown", "alpha"],
        batch_size=2,
        convert_to_sparse_tensor=convert_to_sparse_tensor,
        save_to_cpu=save_to_cpu,
    )

    expected = torch.tensor(
        [[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 2, 1], [0, 3, 0, 0], [0, 0, 2, 0]],
        dtype=torch.float32,
        device="cpu" if save_to_cpu else inference_device,
    )
    assert embeddings.is_sparse == convert_to_sparse_tensor
    torch.testing.assert_close(embeddings.to_dense(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("sparse_dims", [1, 2])
@pytest.mark.parametrize("texts", [["alpha beta"], ["alpha beta", "beta"]])
def test_encode_sparse_module_output(
    word_level_tokenizer: PreTrainedTokenizerFast, sparse_dims: int, texts: list[str]
) -> None:
    class SparseOutput(SparseStaticEmbedding):
        def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            features = super().forward(features)
            features["sentence_embedding"] = features["sentence_embedding"].to_sparse(sparse_dims)
            return features

    model = SparseEncoder(modules=[SparseOutput(word_level_tokenizer)], device="cpu")
    embeddings = model.encode(texts, batch_size=1)
    expected = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]])[: len(texts)]

    assert embeddings.is_sparse == (sparse_dims == 2)
    assert not embeddings.is_inference()
    if embeddings.is_sparse:
        assert not embeddings.is_coalesced()
    torch.testing.assert_close(embeddings.to_dense(), expected)


def test_sparse_static_embedding_padding_ignored(inference_free_splade_bert_tiny_model: SparseEncoder) -> None:
    model = inference_free_splade_bert_tiny_model

    input_texts = ["This is a test input", "This is a considerably longer test input to check padding behavior."]

    # Encode the input texts
    batch_embeddings = model.encode_query(input_texts, save_to_cpu=True)

    single_embeddings = [model.encode_query(text, save_to_cpu=True) for text in input_texts]
    single_embeddings = torch.stack(single_embeddings)

    # Check that the batch embeddings match the single embeddings
    assert sparse_allclose(batch_embeddings, single_embeddings, atol=1e-6), (
        "Batch encoding does not match single encoding."
    )


def test_sparse_static_embedding_save_load(
    inference_free_splade_bert_tiny_model: SparseEncoder, tmp_path: Path
) -> None:
    model = inference_free_splade_bert_tiny_model

    assert isinstance(model[0].sub_modules.query[0], SparseStaticEmbedding), "SparseStaticEmbedding component missing"

    # Let's randomize the weights to ensure that we can check if they are maintained after saving and loading
    with torch.no_grad():
        model[0].sub_modules.query[0].weight.uniform_()

    # Define test inputs
    test_inputs = ["This is a simple test.", "Another example text for testing."]

    # Get embeddings before saving
    original_embeddings = model.encode_query(test_inputs, save_to_cpu=True)

    # Save the model
    save_path = tmp_path / "test_sparse_static_embedding_model"
    model.save_pretrained(save_path)

    # Load the model
    loaded_model = SparseEncoder(str(save_path))

    # Get embeddings after loading
    loaded_embeddings = loaded_model.encode_query(test_inputs, save_to_cpu=True)

    # Check if embeddings are the same before and after save/load
    assert sparse_allclose(original_embeddings, loaded_embeddings, atol=1e-6), "Embeddings changed after save and load"

    # Check if SparseStaticEmbedding weights are maintained after loading
    assert isinstance(loaded_model[0].sub_modules.query[0], SparseStaticEmbedding), (
        "SparseStaticEmbedding component missing after loading"
    )
    assert torch.allclose(model[0].sub_modules.query[0].weight, loaded_model[0].sub_modules.query[0].weight), (
        "SparseStaticEmbedding weights changed after save and load"
    )


def test_sparse_static_embedding_from_json_partial_vocabulary(
    splade_bert_tiny_model: SparseEncoder, tmp_path: Path
) -> None:
    tokenizer = splade_bert_tiny_model.tokenizer
    idf_path = tmp_path / "idf.json"
    idf_path.write_text(json.dumps({"paris": 3.1, "capital": 2.4, "france": 2.9}), encoding="utf-8")

    module = SparseStaticEmbedding.from_json(str(idf_path), tokenizer=tokenizer, frozen=True)
    assert module.get_embedding_dimension() == len(tokenizer.get_vocab())

    embeddings = module(module.preprocess(["capital", "zebra"]))["sentence_embedding"]
    assert embeddings[0, tokenizer.convert_tokens_to_ids("capital")] == 2.4
    assert embeddings[1].count_nonzero() == 0


@pytest.mark.parametrize("explicit_cache_folder", [False, True])
def test_sparse_static_embedding_loads_json_checkpoint(
    tmp_path: Path, explicit_cache_folder: bool, word_level_tokenizer: PreTrainedTokenizerFast
) -> None:
    module_path = tmp_path / "query"
    module_path.mkdir()
    word_level_tokenizer.save_pretrained(module_path)
    idf_path = module_path / "idf.json"
    idf_path.write_text(json.dumps({"alpha": 2.5, "beta": 1.0}), encoding="utf-8")
    (module_path / "config.json").write_text(json.dumps({"path": str(idf_path), "frozen": True}), encoding="utf-8")

    loaded = SparseStaticEmbedding.load(
        str(tmp_path),
        subfolder="query",
        cache_folder=str(tmp_path / "cache") if explicit_cache_folder else None,
        local_files_only=True,
    )

    assert not loaded.weight.requires_grad
    model = SparseEncoder(modules=[loaded], device="cpu")
    expected = torch.tensor([[0.0, 0.0, 2.5, 1.0], [0.0, 0.0, 0.0, 1.0]])
    torch.testing.assert_close(model.encode_query(["alpha beta", "beta"], convert_to_sparse_tensor=False), expected)


def test_from_json_skips_out_of_vocabulary_tokens(
    tmp_path: Path, word_level_tokenizer: PreTrainedTokenizerFast
) -> None:
    idf_path = tmp_path / "idf.json"
    idf_path.write_text(json.dumps({"alpha": 2.5, "zzzmissing": 7.0}), encoding="utf-8")

    module = SparseStaticEmbedding.from_json(str(idf_path), tokenizer=word_level_tokenizer)

    expected = torch.tensor([0.0, 0.0, 2.5, 0.0])
    torch.testing.assert_close(module.weight.detach(), expected, rtol=0, atol=0)


def test_from_json_keeps_explicit_unk_token_weight(
    tmp_path: Path, word_level_tokenizer: PreTrainedTokenizerFast
) -> None:
    idf_path = tmp_path / "idf.json"
    idf_path.write_text(json.dumps({"[UNK]": 1.5, "zzzmissing": 7.0, "beta": 1.0}), encoding="utf-8")

    module = SparseStaticEmbedding.from_json(str(idf_path), tokenizer=word_level_tokenizer)

    expected = torch.tensor([0.0, 1.5, 0.0, 1.0])
    torch.testing.assert_close(module.weight.detach(), expected, rtol=0, atol=0)
