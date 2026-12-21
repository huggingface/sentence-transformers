from __future__ import annotations

import logging

import pytest
import torch
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertForSequenceClassification,
    BertModel,
    BertTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
)

from sentence_transformers import CrossEncoder, MultiVectorEncoder, SentenceTransformer, SparseEncoder
from sentence_transformers.base.modules import Dense

MODEL_CLASSES = [SentenceTransformer, CrossEncoder, SparseEncoder, MultiVectorEncoder]


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "backbone"
    config = BertConfig(vocab_size=7, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    BertModel(config).save_pretrained(path)
    BertTokenizer(
        vocab={token: i for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"])}
    ).save_pretrained(path)
    return path


def library_warnings(caplog):
    return "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("sentence_transformers.") and record.levelno >= logging.WARNING
    )


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
@pytest.mark.parametrize("converted", [False, True])
def test_default_and_converted_loading_warns(checkpoint, tmp_path, caplog, model_class, converted):
    if converted:
        source_class = CrossEncoder if model_class is SentenceTransformer else SentenceTransformer
        source = source_class(str(checkpoint), device="cpu", local_files_only=True)
        checkpoint = tmp_path / "source"
        source.save_pretrained(str(checkpoint))

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model = model_class(str(checkpoint), device="cpu", local_files_only=True)
    warnings = library_warnings(caplog)
    assert model_class.__name__ in warnings
    assert str(checkpoint) in warnings
    assert ("Converting" if converted else "No modules.json") in warnings
    if model_class is SentenceTransformer:
        assert "mean pooling" in warnings
        assert model[1].pooling_mode == "mean"
    elif model_class is CrossEncoder:
        assert "classification head" in warnings
        assert "train" in warnings.lower()
    elif model_class is SparseEncoder:
        assert "SparseAutoEncoder" in warnings
        assert "train" in warnings.lower()
    else:
        assert "projection" in warnings
        assert "Training is required" in warnings

    # The first prediction must work without an eval() call or an empty batch.
    if model_class is CrossEncoder:
        expected = model.predict([("hello", "world")], convert_to_tensor=True)
        assert torch.isfinite(expected).all()
    else:
        kwargs = {"max_active_dims": 2} if model_class is SparseEncoder else {}
        expected = model.encode(["hello world"], **kwargs)
        assert len(expected) == 1

    saved = tmp_path / "saved"
    model.model_card_data.generate_widget_examples = False
    model.save_pretrained(str(saved))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        reloaded = model_class(str(saved), device="cpu", local_files_only=True)
    assert library_warnings(caplog) == ""
    assert [type(module) for module in reloaded] == [type(module) for module in model]
    actual = (
        reloaded.predict([("hello", "world")], convert_to_tensor=True)
        if model_class is CrossEncoder
        else reloaded.encode(["hello world"], **kwargs)
    )
    torch.testing.assert_close(actual, expected)


def test_pretrained_cross_encoder_head_is_not_reported_as_new(checkpoint, caplog):
    config = BertConfig.from_pretrained(checkpoint)
    BertForSequenceClassification(config).save_pretrained(checkpoint)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        CrossEncoder(str(checkpoint), device="cpu", local_files_only=True)
    assert "No modules.json" in library_warnings(caplog)
    assert "newly initialized classification head" not in library_warnings(caplog)


def test_sparse_mlm_logs_actual_pooling(checkpoint, caplog):
    BertForMaskedLM(BertConfig.from_pretrained(checkpoint)).save_pretrained(checkpoint)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model = SparseEncoder(str(checkpoint), device="cpu", local_files_only=True)
    warnings = library_warnings(caplog)
    assert "SpladePooling" in warnings
    assert "max" in warnings
    assert "SparseAutoEncoder" not in warnings
    assert len(model.encode(["hello"])) == 1


@pytest.mark.parametrize("is_causal", [True, False])
def test_causal_checkpoint_logs_selected_sentence_pooling(checkpoint, caplog, is_causal):
    config = LlamaConfig(
        vocab_size=7,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        is_causal=is_causal,
    )
    LlamaForCausalLM(config).save_pretrained(checkpoint)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model = SentenceTransformer(str(checkpoint), device="cpu", local_files_only=True)
    mode = "lasttoken" if is_causal else "mean"
    assert model[1].pooling_mode == mode
    assert f"Using {mode} pooling" in library_warnings(caplog)
    assert len(model.encode(["hello world"])) == 1


def test_causal_cross_encoder_logs_score_configuration(checkpoint, caplog):
    config = LlamaConfig(
        vocab_size=9,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
    )
    LlamaForCausalLM(config).save_pretrained(checkpoint)
    tokenizer = BertTokenizer.from_pretrained(checkpoint)
    tokenizer.add_tokens(["yes", "no"])
    tokenizer.save_pretrained(checkpoint)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model = CrossEncoder(str(checkpoint), device="cpu", local_files_only=True)
    warnings = library_warnings(caplog)
    assert "LogitScore" in warnings
    assert "'yes'/'no'" in warnings
    assert "classification head" not in warnings
    assert torch.isfinite(model.predict([("hello", "world")], convert_to_tensor=True)).all()


def test_converted_projection_is_not_reported_as_random(checkpoint, tmp_path, caplog):
    source = SentenceTransformer(str(checkpoint), device="cpu", local_files_only=True)
    source.add_module("projection", Dense(8, 4))
    saved = tmp_path / "projected"
    source.save_pretrained(str(saved))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model = MultiVectorEncoder(str(saved), device="cpu", local_files_only=True)
    assert "Converting SentenceTransformer" in library_warnings(caplog)
    assert "randomly" not in library_warnings(caplog)
    assert "Training is required" not in library_warnings(caplog)
    torch.testing.assert_close(model[1].linear.weight, source[2].linear.weight)
    assert len(model.encode(["hello"])) == 1
