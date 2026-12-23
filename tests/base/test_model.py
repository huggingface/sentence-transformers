from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import warnings
from collections import UserDict
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from huggingface_hub import CommitInfo, HfApi, RepoUrl
from PIL import Image
from torch import Tensor, nn
from transformers import AutoModel, BertConfig, BertModel, BertTokenizer, T5Config, T5EncoderModel

from sentence_transformers import CrossEncoder, MultiVectorEncoder, SentenceTransformer, SparseEncoder
from sentence_transformers.base.evaluation import BaseEvaluator
from sentence_transformers.base.modality_types import MessageDict, MultimodalInput
from sentence_transformers.base.model import BaseModel
from sentence_transformers.base.model_card import BaseModelCardData
from sentence_transformers.base.modules import Dense, Router, Transformer
from sentence_transformers.base.modules.module import Module


@pytest.mark.parametrize(
    ("model_fixture", "output_options"),
    [
        ("stsb_bert_tiny_model", {"normalize_embeddings": True}),
        ("stsb_bert_tiny_model", {"output_value": "token_embeddings"}),
        ("reranker_bert_tiny_model", {}),
        ("splade_bert_tiny_model", {}),
        ("splade_bert_tiny_model", {"convert_to_sparse_tensor": False}),
        ("mve_bert_tiny_model", {}),
    ],
)
def test_token_sorted_batches(model_fixture: str, output_options: dict, request: pytest.FixtureRequest) -> None:
    model = request.getfixturevalue(model_fixture)
    texts = ["international", "is it on?", "how long does it take to get to the airport?", "an example"] * 4
    texts += ["", "hi", "hi"]
    options = {"prompt": "query: ", "processing_kwargs": {"text": {"max_length": 12}}}
    if isinstance(model, CrossEncoder):
        inputs = [("what?", text) for text in texts]
        encode = model.predict
    else:
        inputs = texts
        encode = model.encode_document

    expected = encode(inputs, batch_size=1, **options, **output_options)
    widths = []
    with model.register_forward_pre_hook(lambda module, args: widths.append(args[0]["input_ids"].shape[1])):
        actual = encode(inputs, batch_size=2, **options, **output_options)

    lengths = [model.preprocess([item], **options)["input_ids"].shape[1] for item in inputs]
    assert widths == sorted(lengths, reverse=True)[::2]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("model_name", "input_format"),
    [
        ("huggingface-mic/Qwen3-0.6B-mic", "flat"),
        ("huggingface-mic/Qwen3-VL-2B-Instruct-mic", "structured"),
        ("huggingface-mic/clip-vit-base-patch32-mic", "text"),
    ],
)
def test_token_sorted_batches_with_multimodal_and_chat_models(model_name: str, input_format: str) -> None:
    model = SentenceTransformer(model_name, device="cpu", model_kwargs={"dtype": torch.float32})
    texts = ["international", "is it on?", "how long does it take to get to the airport from the city center?"]
    options: dict[str, Any] = {}
    if input_format == "text":
        inputs = texts
    else:
        if input_format == "flat":
            model.tokenizer.padding_side = "left"
        inputs = [
            [{"role": "user", "content": text if input_format == "flat" else [{"type": "text", "text": text}]}]
            for text in texts
        ]
        options = {
            "prompt": "Answer briefly.",
            "processing_kwargs": {"text": {"max_length": 24}, "chat_template": {"add_generation_prompt": True}},
        }

    batches = list(
        model._inference_batches(inputs=inputs, batch_size=2, show_progress_bar=False, preprocess_kwargs=options)
    )
    assert [indices.tolist() for indices, _ in batches] == [[2, 1], [0]]
    for indices, features in batches:
        expected = model.preprocess([inputs[i] for i in indices], **options)
        assert features.pop("modality") == expected.pop("modality")
        torch.testing.assert_close(features, dict(expected), rtol=0, atol=0)


def test_token_sorting_skips_media_and_explicit_chat_padding() -> None:
    model = SentenceTransformer("huggingface-mic/Qwen3-VL-2B-Instruct-mic", device="cpu")
    media = [{"role": "user", "content": [{"type": "image", "image": Image.new("RGB", (28, 28))}]}]
    backbone = model[0]
    assert isinstance(backbone, Transformer)
    assert not backbone._can_adjust_padding({"chat_template": {"padding": "max_length", "max_length": 32}})

    formatter = backbone.input_formatter
    with patch.object(formatter, "parse_inputs", wraps=formatter.parse_inputs) as parse:
        batches = list(
            model._inference_batches(inputs=[media] * 3, batch_size=2, show_progress_bar=False, preprocess_kwargs={})
        )
    assert [len(call.args[0]) for call in parse.call_args_list] == [2, 1]
    for indices, features in batches:
        assert features["num_images_per_sample"].tolist() == [1] * len(indices)


@pytest.mark.parametrize(
    "output", ["aligned", "metadata", "masked_token", "position_ids", "different_scalar", "different_keys"]
)
def test_token_sorting_with_custom_preprocess(stsb_bert_tiny_model: SentenceTransformer, output: str) -> None:
    class CustomModel(SentenceTransformer):
        def preprocess(self, inputs, prompt=None, **kwargs):
            features = super().preprocess(inputs, prompt=prompt, **kwargs)
            if output == "aligned":
                features["extra"] = features["input_ids"].unsqueeze(-1)
            elif output == "metadata":
                features["extra"] = list(inputs)
            elif output == "masked_token":
                features["attention_mask"][-1, 1] = 0
            elif output == "position_ids":
                ids = features["input_ids"]
                features["position_ids"] = torch.arange(ids.size(1)).expand_as(ids)
            elif output == "different_scalar":
                features["extra"] = len(inputs)
            elif len(inputs) == 1:
                features["extra"] = features["input_ids"]
            return features

    model = CustomModel(modules=list(stsb_bert_tiny_model))
    if output == "position_ids":
        model.tokenizer.padding_side = "left"
    texts = ["international", "is it on?", "how long does it take?"]
    options = {"processing_kwargs": {"text": {"padding": "longest", "return_special_tokens_mask": True}}}
    with patch.object(model, "preprocess", wraps=model.preprocess) as preprocess:
        batches = list(
            model._inference_batches(inputs=texts, batch_size=2, show_progress_bar=False, preprocess_kwargs=options)
        )
    assert [call.args[0] for call in preprocess.call_args_list] == [[texts[2], texts[0]], [texts[1]]]
    expected_order = [[2, 1], [0]] if output == "aligned" else [[2, 0], [1]]
    assert [indices.tolist() for indices, _ in batches] == expected_order
    for indices, features in batches:
        expected = model.preprocess([texts[i] for i in indices], **options)
        assert features.pop("modality") == expected.pop("modality")
        if output == "metadata":
            assert features.pop("extra") == expected.pop("extra")
        torch.testing.assert_close(dict(features), dict(expected), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("batch_size", "expected"),
    [
        (1, list(range(10))),
        (3, [0, 6, 7, 1, 5, 8, 2, 3, 9, 4]),
        (4, [0, 3, 6, 9, 1, 2, 7, 8, 4, 5]),
        (5, [0, 3, 4, 7, 8, 1, 2, 5, 6, 9]),
        (10, list(range(10))),
    ],
)
def test_flattened_batches_distribute_lengths(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch, batch_size: int, expected: list[int]
) -> None:
    model = stsb_bert_tiny_model
    monkeypatch.setattr(model[0], "can_flatten_inputs", True)
    monkeypatch.setattr(model, "preprocess", lambda inputs: {})
    texts = ["international", "how are you?", "good night", "is it on?", "goodbye", "hello", "four", "yes", "hi", "a"]
    batches = model._inference_batches(
        inputs=texts, batch_size=batch_size, show_progress_bar=False, preprocess_kwargs={}
    )
    np.testing.assert_array_equal(np.concatenate([indices for indices, _ in batches]), expected)


def test_interleaving_respects_message_content(monkeypatch: pytest.MonkeyPatch) -> None:
    model = SentenceTransformer("huggingface-mic/Qwen3-VL-2B-Instruct-mic", device="cpu")
    monkeypatch.setattr(model[0], "can_flatten_inputs", True)
    monkeypatch.setattr(model, "preprocess", lambda inputs: {})
    contents = [[{"type": "text", "text": text}] for text in ("a", "dddd", "bb", "ccc")]
    messages = [[{"role": "user", "content": content}] for content in contents]

    def batch_order():
        batches = model._inference_batches(
            inputs=messages, batch_size=2, show_progress_bar=False, preprocess_kwargs={}
        )
        return [indices.tolist() for indices, _ in batches]

    assert batch_order() == [[1, 0], [3, 2]]
    contents[-1].append({"type": "image", "url": "https://example.com/image.jpg"})
    assert batch_order() == [[1, 3], [2, 0]]


@pytest.mark.parametrize("interleave", [True, False])
def test_token_sorting_respects_flattening_override(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch, interleave: bool
) -> None:
    model = stsb_bert_tiny_model
    monkeypatch.setattr(model[0], "can_flatten_inputs", True)
    should_flatten = MagicMock(return_value=False)
    monkeypatch.setattr(model[0], "_should_flatten_inputs", should_flatten)
    texts = ["international", "is it on?", "how long does it take?"]
    batches = model._inference_batches(
        inputs=texts, batch_size=2, show_progress_bar=False, preprocess_kwargs={}, interleave=interleave
    )
    assert [indices.tolist() for indices, _ in batches] == [[2, 1], [0]]
    assert [call.args[0] for call in should_flatten.call_args_list] == [texts, [texts[2], texts[0]], [texts[1]]]


def test_token_sorting_skips_expanded_queries(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    model = mve_bert_tiny_model
    backbone = model[0]
    assert isinstance(backbone, Transformer)
    backbone.query_expansion = {"strategy": "fixed", "length": 16}
    queries = ["international", "is it on?", "how long does it take?"]
    expected = model.encode_query(queries, batch_size=1)
    actual = model.encode_query(queries, batch_size=2)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert all(embedding.shape[0] == 16 for embedding in actual)


def test_token_sorted_batches_use_active_route(stsb_bert_tiny_model: SentenceTransformer) -> None:
    from copy import deepcopy

    documents = cast(list[Module], list(stsb_bert_tiny_model))
    queries = deepcopy(documents)
    backbone = queries[0]
    assert isinstance(backbone, Transformer)
    backbone.processing_kwargs = {"text": {"padding": "max_length", "max_length": 16}}
    model = SentenceTransformer(modules=[Router.for_query_document(queries, documents)])
    texts = [MultimodalInput(text=text) for text in ["international", "is it on?", "how long does it take?"]]
    widths = []
    with model.register_forward_pre_hook(lambda module, args: widths.append(args[0]["input_ids"].shape[1])):
        model.encode_query(texts, batch_size=2)
        model.encode_document(texts, batch_size=2)

    assert widths[:2] == [16, 16]
    lengths = [model.preprocess([text], task="document")["input_ids"].shape[1] for text in texts]
    assert widths[2:] == [max(lengths), min(lengths)]


def test_token_sorting_skips_mixed_routes(stsb_bert_tiny_model: SentenceTransformer) -> None:
    from copy import deepcopy

    modules = cast(list[Module], list(stsb_bert_tiny_model))
    model = SentenceTransformer(modules=[Router({"text": modules, "message": deepcopy(modules)})])
    inputs = ["text", [{"role": "user", "content": "hello"}]]
    assert model._get_input_transformer(inputs) is None
    assert model._get_input_transformer(inputs, modality="text") is modules[0]


@pytest.mark.parametrize("model_class", [SentenceTransformer, MultiVectorEncoder])
def test_encode_image_tokens(model_class) -> None:
    model = model_class("huggingface-mic/vit-mic", device="cpu")
    images = [Image.new("RGB", (18, 30), "red"), Image.new("RGB", (30, 24), "blue")]
    embeddings = model.encode(images, output_value="token_embeddings")
    for image, embedding in zip(images, embeddings, strict=True):
        raw = model.encode(image, output_value=None)
        assert "attention_mask" not in raw
        torch.testing.assert_close(embedding, raw["token_embeddings"])
    with model[0].register_forward_hook(lambda module, args, output: output | {"attention_mask": None}):
        torch.testing.assert_close(model.encode(images[0], output_value="token_embeddings"), embeddings[0])


def test_preprocess_mixed_chat_and_text_matches_solo() -> None:
    model = SentenceTransformer("huggingface-mic/llava-mic", device="cpu", model_kwargs={"dtype": torch.float32})
    image = Image.new("RGB", (128, 128), "red")
    message: MessageDict = {
        "role": "user",
        "content": [{"type": "image", "image": image}, {"type": "text", "text": "Describe this image."}],
    }
    solo = model.preprocess([[message]])
    mixed = model.preprocess([[message], "plain text"])

    torch.testing.assert_close(mixed["input_ids"][0], solo["input_ids"][0])
    torch.testing.assert_close(mixed["pixel_values"], solo["pixel_values"])
    assert mixed["num_images_per_sample"].tolist() == [1, 0]


@pytest.mark.parametrize("model_class", [SentenceTransformer, MultiVectorEncoder])
@pytest.mark.parametrize("modality", ["text", ("image", "text")])
def test_encode_output_value_none_keeps_modality(model_class, modality) -> None:
    model = model_class("sentence-transformers-testing/stsb-bert-tiny-safetensors")
    texts = ["one", "a longer sentence", "two words", "three", "one more example"]
    with model.register_forward_hook(lambda module, args, output: output | {"modality": modality}):
        outputs = model.encode(texts, batch_size=2, output_value=None)

    assert [output["modality"] for output in outputs] == [modality] * len(texts)
    assert model.tokenizer.batch_decode([output["input_ids"] for output in outputs], skip_special_tokens=True) == texts
    assert all(output["input_ids"].ndim == 1 for output in outputs)
    assert all(output["token_embeddings"].ndim == 2 for output in outputs)


@pytest.mark.parametrize("model_class", [SentenceTransformer, MultiVectorEncoder])
@pytest.mark.parametrize("truncate_dim", [0, -1])
def test_invalid_truncate_dim(model_class, truncate_dim: int) -> None:
    with pytest.raises(ValueError, match="truncate_dim"):
        model_class(truncate_dim=truncate_dim)

    model = model_class(modules=[Dense(16, 16)], truncate_dim=8, device="cpu")
    with pytest.raises(ValueError, match="truncate_dim"):
        model.truncate_dim = truncate_dim
    assert model.get_embedding_dimension() == 8
    with pytest.raises(ValueError, match="truncate_dim"):
        model.encode([], truncate_dim=truncate_dim)


@pytest.mark.parametrize("model_class", [SentenceTransformer, MultiVectorEncoder])
@pytest.mark.parametrize(("truncate_dim", "error"), [(-1, ValueError), (8.5, TypeError)])
def test_invalid_saved_truncate_dim(model_class, truncate_dim, error, tmp_path: Path) -> None:
    model = model_class(modules=[Dense(16, 16)], device="cpu")
    model.save_pretrained(tmp_path, create_model_card=False)
    config_path = tmp_path / "config_sentence_transformers.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["truncate_dim"] = truncate_dim
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(error):
        model_class(tmp_path)
    assert model_class(tmp_path, truncate_dim=8).get_embedding_dimension() == 8


def test_set_base_model_uses_resolved_revision_without_hub_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    class ResolvedRevision(str):
        initial = "main"
        resolved = "f3cb857cba53019a20df283396bcca179cf051a4"

    get_model_info = MagicMock()
    monkeypatch.setattr("sentence_transformers.base.model_card.get_model_info", get_model_info)

    data = BaseModelCardData()
    assert data.set_base_model("sentence-transformers-testing/stsb-bert-tiny-safetensors", ResolvedRevision("main"))

    get_model_info.assert_not_called()
    assert data.base_model == "sentence-transformers-testing/stsb-bert-tiny-safetensors"
    assert data.base_model_revision == ResolvedRevision.resolved


class BaseModelPreprocessTest:
    def create_dense_text_model(
        self, request: pytest.FixtureRequest
    ) -> Any:  # pragma: no cover - to be implemented by subclasses
        """Return a dense text model instance for the concrete test class.

        Subclasses should use ``request.getfixturevalue(...)`` to obtain the
        concrete model fixture, e.g. ``stsb_bert_tiny_model`` or
        ``splade_bert_tiny_model``.
        """
        raise NotImplementedError

    def create_text_inputs(self) -> list:  # pragma: no cover - to be implemented by subclasses
        raise NotImplementedError

    @pytest.fixture(autouse=True)
    def _setup_model(self, request: pytest.FixtureRequest) -> None:
        self.model = self.create_dense_text_model(request)

    @pytest.fixture(autouse=True)
    def _setup_inputs(self) -> None:
        self.inputs = self.create_text_inputs()

    def test_preprocess(self) -> None:
        model = self.model
        inputs = self.inputs
        input_length = len(inputs)
        features = model.preprocess(inputs)

        assert isinstance(features, (dict, UserDict))

        for key, value in features.items():
            if isinstance(value, Tensor):
                assert value.size(0) == input_length

    def test_preprocess_accepts_prompt(self) -> None:
        model = self.model
        inputs = self.inputs

        features_without_prompt = model.preprocess(inputs)
        features_with_prompt = model.preprocess(inputs, prompt="Instruction: ")

        assert isinstance(features_without_prompt, (dict, UserDict))
        assert isinstance(features_with_prompt, (dict, UserDict))
        assert set(features_without_prompt.keys()).issubset(features_with_prompt.keys())
        assert any(
            not torch.equal(features_without_prompt[key], features_with_prompt[key])
            for key in features_without_prompt.keys()
            if isinstance(features_without_prompt[key], Tensor)
        )


class TestSentenceTransformerPreprocess(BaseModelPreprocessTest):
    def create_dense_text_model(self, request: pytest.FixtureRequest) -> SentenceTransformer:
        return request.getfixturevalue("stsb_bert_tiny_model")

    def create_text_inputs(self) -> list:
        return ["This is a test.", "Another test sentence."]


class TestCrossEncoderPreprocess(BaseModelPreprocessTest):
    def create_dense_text_model(self, request: pytest.FixtureRequest) -> CrossEncoder:
        return request.getfixturevalue("reranker_bert_tiny_model")

    def create_text_inputs(self) -> list:
        return [("This is a test.", "This is a test."), ("Another test sentence.", "Yet another sentence.")]


class TestSparseEncoderPreprocess(BaseModelPreprocessTest):
    def create_dense_text_model(self, request: pytest.FixtureRequest) -> SparseEncoder:
        return request.getfixturevalue("splade_bert_tiny_model")

    def create_text_inputs(self) -> list:
        return ["This is a test.", "Another test sentence."]


# A 3D array is inferred as the "image" modality, a 1D array as "audio". Values are never read
# because preprocess() raises before processing, so reusing these constants across cases is safe.
_IMAGE = np.zeros((8, 8, 3), dtype=np.uint8)
_AUDIO = np.zeros((16000,), dtype=np.float32)


@pytest.mark.parametrize(
    ("modalities", "inputs", "expected", "forbidden"),
    [
        # Genuinely unsupported modality -> "Modality 'X' is not supported".
        pytest.param(
            ["text"],
            [_IMAGE],
            ["Modality 'image' is not supported", "Supported modalities: text"],
            ["mixes", "individually", "chat-style"],
            id="unsupported-image-on-text-only",
        ),
        pytest.param(
            ["text"],
            [{"text": "a cat", "image": _IMAGE}],
            ["Modality 'image+text' is not supported", "Supported modalities: text"],
            ["individually", "mixes", "chat-style"],
            id="unsupported-combined-dict-on-text-only",
        ),
        # Combinable but not combined: every part is supported, the model just cannot fuse them
        # without 'message' support, so the guidance is to encode each modality separately.
        pytest.param(
            ["text", "image"],
            [{"text": "a cat", "image": _IMAGE}],
            [
                "supports image and text individually",
                "cannot combine them in a single input",
                "Encode each modality separately",
            ],
            ["is not supported", "mixes", "does not support"],
            id="combinable-single-dict-on-text-image",
        ),
        pytest.param(
            ["text", "image"],
            ["a sentence", _IMAGE],
            ["mixes multiple modalities (image, text)", "Encode each modality separately"],
            ["does not support", "is not supported", "chat-style"],
            id="combinable-mixed-batch-on-text-image",
        ),
        pytest.param(
            ["text", "image"],
            ["a sentence", {"text": "a cat", "image": _IMAGE}],
            ["mixes multiple modalities (image+text, text)", "Encode each modality separately"],
            ["does not support", "is not supported"],
            id="combinable-mixed-batch-with-dict-on-text-image",
        ),
        # Mixed batch where a base modality is genuinely unsupported -> name the unsupported part(s).
        pytest.param(
            ["text"],
            ["a sentence", _IMAGE],
            ["mixes multiple modalities (image, text)", "does not support image", "Supported modalities: text"],
            ["Encode each modality separately", "chat-style"],
            id="mixed-batch-unsupported-image-on-text-only",
        ),
        pytest.param(
            ["text"],
            [{"text": "a cat", "image": _IMAGE}, {"text": "a dog"}],
            ["mixes multiple modalities (image+text, text)", "does not support image"],
            ["Encode each modality separately"],
            id="mixed-batch-dict-and-text-on-text-only",
        ),
        pytest.param(
            ["text"],
            ["a sentence", _AUDIO, _IMAGE],
            ["mixes multiple modalities (audio, image, text)", "does not support audio, image"],
            ["Encode each modality separately"],
            id="mixed-batch-multiple-unsupported-on-text-only",
        ),
        # Explicit chat-style message inputs on a model without 'message' support.
        pytest.param(
            ["text"],
            [{"role": "user", "content": "hi"}],
            ["does not support chat-style 'message' inputs", "Supported modalities: text"],
            ["mixes", "Modality '"],
            id="explicit-messages-on-text-only",
        ),
        pytest.param(
            ["text", "image"],
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
            ["does not support chat-style 'message' inputs", "Supported modalities: text, image"],
            ["mixes", "does not support image"],
            id="explicit-messages-on-text-image",
        ),
        # Chat-style messages mixed with other inputs: the model lacks 'message' support, so the
        # chat-style inputs are the blocking issue. "message" must not be listed as a content modality.
        pytest.param(
            ["text"],
            [{"role": "user", "content": "hi"}, _IMAGE],
            ["does not support chat-style 'message' inputs", "mixes with other modalities"],
            ["multiple modalities", ", message", "does not support image"],
            id="messages-mixed-with-image-on-text-only",
        ),
        pytest.param(
            ["text"],
            [{"role": "user", "content": "hi"}, "a plain sentence"],
            ["does not support chat-style 'message' inputs", "mixes with other modalities"],
            ["multiple modalities", ", message", "does not support text"],
            id="messages-mixed-with-text-on-text-only",
        ),
    ],
)
def test_preprocess_modality_error_messages(
    stsb_bert_tiny_model: SentenceTransformer,
    monkeypatch: pytest.MonkeyPatch,
    modalities: list[str],
    inputs: list,
    expected: list[str],
    forbidden: list[str],
) -> None:
    """preprocess() should raise a clear, accurate ValueError for each unsupported-modality scenario.

    The model's supported modalities are simulated via ``modalities``. Inputs use real inference
    (numpy arrays for image/audio, dicts for combined/chat inputs) so the full path is exercised.
    ``forbidden`` guards against misleading wording, e.g. claiming a modality is unsupported when
    every part is actually supported.
    """
    monkeypatch.setattr(type(stsb_bert_tiny_model), "modalities", property(lambda self: modalities))

    with pytest.raises(ValueError) as exc_info:
        stsb_bert_tiny_model.preprocess(inputs)

    message = str(exc_info.value)
    for substring in expected:
        assert substring in message, f"expected {substring!r} in error message, got: {message!r}"
    for substring in forbidden:
        assert substring not in message, f"did not expect {substring!r} in error message, got: {message!r}"


def test_preprocess_passes_supported_modality(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """preprocess() should succeed with text inputs on a text-only model."""
    features = stsb_bert_tiny_model.preprocess(["Hello world"])
    assert isinstance(features, (dict, UserDict))
    assert "input_ids" in features


def test_preprocess_skips_modality_check_for_empty_inputs(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preprocess() should skip the modality check when inputs is empty."""

    def fail_if_called(inputs, **kwargs):
        raise AssertionError("infer_batch_modality should not be called for empty inputs")

    monkeypatch.setattr("sentence_transformers.base.model.infer_batch_modality", fail_if_called)
    features = stsb_bert_tiny_model.preprocess([])
    assert isinstance(features, dict)


def test_config_delegates_to_underlying_transformers_model(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """`model.config` should return the underlying transformers PretrainedConfig so
    integrations like Deepspeed and transformers.Trainer can read `hidden_size` etc.
    """
    assert stsb_bert_tiny_model.config is not None
    assert hasattr(stsb_bert_tiny_model.config, "hidden_size")
    assert stsb_bert_tiny_model.config.hidden_size == stsb_bert_tiny_model.transformers_model.config.hidden_size


def test_config_returns_none_when_no_underlying_transformers_model(
    static_embedding_model: SentenceTransformer,
) -> None:
    """If the model has no underlying transformers PreTrainedModel (e.g. StaticEmbedding-only),
    `model.config` returns `None` instead of raising.
    """
    assert static_embedding_model.config is None


def test_config_is_settable(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """Assigning ``model.config`` should not raise and should round-trip through the
    underlying transformers model (fixes optimum ONNX export regression in v5.5.0).
    """
    original_config = stsb_bert_tiny_model.config
    assert original_config is not None
    new_config = type(original_config)(**original_config.to_dict())
    stsb_bert_tiny_model.config = new_config
    assert stsb_bert_tiny_model.config is new_config
    assert stsb_bert_tiny_model.transformers_model.config is new_config


def test_config_setter_on_model_without_underlying_transformers_model(
    static_embedding_model: SentenceTransformer,
) -> None:
    """Assigning ``model.config`` on a StaticEmbedding-only model (no underlying transformers
    model) should be silently ignored, i.e. ``model.config`` keeps returning ``None``.
    """
    assert static_embedding_model.config is None
    static_embedding_model.config = object()
    assert static_embedding_model.config is None


def test_sentence_transformer(stsb_bert_tiny_model: SentenceTransformer) -> None:
    assert stsb_bert_tiny_model.supports("text")
    assert not stsb_bert_tiny_model.supports("image")
    assert not stsb_bert_tiny_model.supports("audio")
    assert not stsb_bert_tiny_model.supports("video")
    assert not stsb_bert_tiny_model.supports("message")
    assert not stsb_bert_tiny_model.supports(("image", "text"))


def test_sparse_encoder(splade_bert_tiny_model: SparseEncoder) -> None:
    assert splade_bert_tiny_model.supports("text")
    assert not splade_bert_tiny_model.supports("image")
    assert not splade_bert_tiny_model.supports(("image", "text"))


def test_cross_encoder(reranker_bert_tiny_model: CrossEncoder) -> None:
    assert reranker_bert_tiny_model.supports("text")
    assert not reranker_bert_tiny_model.supports("image")
    assert not reranker_bert_tiny_model.supports(("image", "text"))


@pytest.mark.parametrize(
    "modalities, modality, expected",
    [
        (["text"], "text", True),
        (["text"], "image", False),
        (["text", "image"], "text", True),
        (["text", "image"], "image", True),
        (["text", "image"], "audio", False),
        (["text", "message"], "image", False),
        (["text", ("image", "text")], ("image", "text"), True),
        (["text", "image"], ("image", "text"), False),
        (["text", "audio"], ("audio", "text"), False),
        (["text", "image", "message"], ("image", "text"), True),
        (["text", "audio", "message"], ("audio", "text"), True),
        (["text", "image", "audio", "message"], ("image", "text"), True),
        (["text", "image", "audio", "message"], ("audio", "text"), True),
        (["text", "image", "audio", "message"], ("audio", "image"), True),
        (["text", "image", "audio", "message"], ("audio", "image", "text"), True),
        (["text", "message"], ("image", "text"), False),
        (["text", "image", "message"], ("audio", "text"), False),
        (["text", "image", "message"], ("video", "text"), False),
        (["text", "image", "audio", "video", "message"], ("video", "audio", "image", "text"), True),
        (["text", "image", "audio", "video", "message"], "video", True),
        (["text", "image", "audio", "video", "message"], "message", True),
        (["text", "message"], "message", True),
        (["text"], "message", False),
    ],
    ids=[
        "text_only-supports_text",
        "text_only-rejects_image",
        "text_image-supports_text",
        "text_image-supports_image",
        "text_image-rejects_audio",
        "text_message-rejects_image",
        "explicit_tuple-supports_image_text",
        "text_image-rejects_tuple_without_message",
        "text_audio-rejects_tuple_without_message",
        "text_image_message-supports_image_text_tuple",
        "text_audio_message-supports_audio_text_tuple",
        "text_image_audio_message-supports_image_text_tuple",
        "text_image_audio_message-supports_audio_text_tuple",
        "text_image_audio_message-supports_audio_image_tuple",
        "text_image_audio_message-supports_triple_tuple",
        "text_message-rejects_tuple_with_missing_part",
        "text_image_message-rejects_audio_text_tuple",
        "text_image_message-rejects_video_text_tuple",
        "all_modalities-supports_quad_tuple",
        "all_modalities-supports_video",
        "all_modalities-supports_message",
        "text_message-supports_message",
        "text_only-rejects_message",
    ],
)
def test_supports_parametrized(
    monkeypatch: pytest.MonkeyPatch,
    stsb_bert_tiny_model: SentenceTransformer,
    modalities: list,
    modality: str | tuple,
    expected: bool,
) -> None:
    monkeypatch.setattr(type(stsb_bert_tiny_model), "modalities", property(lambda self: modalities))
    assert stsb_bert_tiny_model.supports(modality) == expected


def test_use_auth_token_warns() -> None:
    """Passing use_auth_token should emit a FutureWarning."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        SentenceTransformer(modules=[torch.nn.Linear(10, 10)], use_auth_token="fake-token")
        future_warnings = [
            x for x in w if issubclass(x.category, FutureWarning) and "use_auth_token" in str(x.message)
        ]
        assert len(future_warnings) == 1


def test_use_auth_token_and_token_raises() -> None:
    """Passing both token and use_auth_token should raise ValueError."""
    with pytest.raises(ValueError, match="Both `token` and `use_auth_token`"):
        SentenceTransformer(modules=[torch.nn.Linear(10, 10)], token="tok", use_auth_token="tok2")


def test_empty_modules_raises() -> None:
    """Passing an empty modules list should raise ValueError."""
    with pytest.raises(ValueError, match="An empty modules list was passed"):
        SentenceTransformer(modules=[])


def test_cache_folder_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """When cache_folder is None, it should fall back to SENTENCE_TRANSFORMERS_HOME env var."""
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", "/tmp/fake_cache")
    model = SentenceTransformer(modules=[torch.nn.Linear(10, 10)])
    assert model is not None


def test_hub_revision_is_resolved_before_model_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve_mock = MagicMock(return_value="resolved-revision")
    load_kwargs = {}

    def mock_load_modules(self, model_name_or_path, **kwargs):
        load_kwargs.update(kwargs)
        return [torch.nn.Linear(2, 2)], {}

    monkeypatch.setattr("sentence_transformers.base.model._resolve_model_revision", resolve_mock)
    monkeypatch.setattr(SentenceTransformer, "_load_modules", mock_load_modules)

    SentenceTransformer(
        "some-org/some-model",
        revision="branch",
        token="token",
        cache_folder="/cache",
        local_files_only=True,
        device="cpu",
    )

    resolve_mock.assert_called_once_with(
        "some-org/some-model",
        "branch",
        token="token",
        cache_folder="/cache",
        local_files_only=True,
    )
    assert load_kwargs["revision"] == "resolved-revision"


def test_save_creates_expected_files(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    """save() should create config_sentence_transformers.json and modules.json."""
    stsb_bert_tiny_model.save(str(tmp_path))

    config_path = tmp_path / "config_sentence_transformers.json"
    modules_path = tmp_path / "modules.json"
    assert config_path.exists()
    assert modules_path.exists()

    config = json.loads(config_path.read_text(encoding="utf8"))
    assert "__version__" in config

    modules_config = json.loads(modules_path.read_text(encoding="utf8"))
    assert isinstance(modules_config, list)
    assert len(modules_config) > 0
    for module_entry in modules_config:
        assert "idx" in module_entry
        assert "name" in module_entry
        assert "path" in module_entry
        assert "type" in module_entry


def test_save_none_path_is_noop(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """save(None) should return immediately without error."""
    stsb_bert_tiny_model.save(None)  # type: ignore[arg-type]


def test_save_pretrained_delegates_to_save(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    """save_pretrained() should produce the same files as save()."""
    stsb_bert_tiny_model.save_pretrained(str(tmp_path))
    assert (tmp_path / "config_sentence_transformers.json").exists()
    assert (tmp_path / "modules.json").exists()


def test_save_without_model_card(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    """save(create_model_card=False) should not create README.md."""
    stsb_bert_tiny_model.save(str(tmp_path), create_model_card=False)
    assert not (tmp_path / "README.md").exists()
    assert (tmp_path / "modules.json").exists()


def test_save_with_safe_serialization_fallback(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When a module's save() doesn't accept safe_serialization, fall back to save without it."""
    original_save = type(stsb_bert_tiny_model[0]).save
    call_log = []

    def patched_save(self, path, safe_serialization=None):
        if safe_serialization is not None:
            call_log.append("safe")
            raise TypeError("unexpected keyword argument 'safe_serialization'")
        call_log.append("fallback")
        return original_save(self, path)

    monkeypatch.setattr(type(stsb_bert_tiny_model[0]), "save", patched_save)

    stsb_bert_tiny_model.save(str(tmp_path))
    assert "safe" in call_log
    assert "fallback" in call_log


@pytest.mark.parametrize("path_type", [str, Path])
def test_save_load_roundtrip(
    stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path, caplog, path_type: type
) -> None:
    """A model saved and re-loaded should produce the same embeddings."""
    sentences = ["Hello world", "Testing roundtrip"]
    original_embeddings = stsb_bert_tiny_model.encode(sentences)

    stsb_bert_tiny_model.save(str(tmp_path))
    with caplog.at_level(logging.INFO, logger="sentence_transformers.base.model"):
        loaded_model = SentenceTransformer(path_type(tmp_path), local_files_only=True)
    loaded_embeddings = loaded_model.encode(sentences)

    np.testing.assert_allclose(original_embeddings, loaded_embeddings, atol=1e-5)
    assert f"Loading SentenceTransformer model from {tmp_path}" in caplog.text
    assert "Defaulting to" not in caplog.text


def test_save_load_roundtrip_sparse_encoder(splade_bert_tiny_model: SparseEncoder, tmp_path: Path, caplog) -> None:
    """A SparseEncoder model saved and re-loaded should produce the same embeddings."""
    sentences = ["Hello world", "Testing roundtrip"]
    encode_kwargs = {"convert_to_sparse_tensor": False, "save_to_cpu": True}
    original_embeddings = splade_bert_tiny_model.encode(sentences, **encode_kwargs)

    splade_bert_tiny_model.save(str(tmp_path))
    with caplog.at_level(logging.INFO, logger="sentence_transformers.base.model"):
        loaded_model = SparseEncoder(str(tmp_path))
    loaded_embeddings = loaded_model.encode(sentences, **encode_kwargs)

    np.testing.assert_allclose(original_embeddings, loaded_embeddings, atol=1e-5)
    assert f"Loading SparseEncoder model from {tmp_path}" in caplog.text


def test_save_load_roundtrip_cross_encoder(reranker_bert_tiny_model: CrossEncoder, tmp_path: Path, caplog) -> None:
    """A CrossEncoder model saved and re-loaded should produce the same predictions."""
    pairs = [("Hello", "World"), ("Testing", "Roundtrip")]
    original_preds = reranker_bert_tiny_model.predict(pairs)

    reranker_bert_tiny_model.save(str(tmp_path))
    with caplog.at_level(logging.INFO, logger="sentence_transformers.base.model"):
        loaded_model = CrossEncoder(str(tmp_path))
    loaded_preds = loaded_model.predict(pairs)

    np.testing.assert_allclose(original_preds, loaded_preds, atol=1e-5)
    assert f"Loading CrossEncoder model from {tmp_path}" in caplog.text


@pytest.mark.parametrize(
    ("model_class", "warning"),
    [
        (SentenceTransformer, "mean pooling"),
        (CrossEncoder, "classification head"),
        (SparseEncoder, "randomly initialized SparseAutoEncoder"),
        (MultiVectorEncoder, "randomly initialized projection"),
    ],
)
def test_load_logs_no_modules_json(
    stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path, caplog, model_class: type, warning: str
) -> None:
    stsb_bert_tiny_model[0].save(str(tmp_path))

    with caplog.at_level(logging.INFO, logger="sentence_transformers.base.model"):
        model_class(str(tmp_path))

    assert f"No modules.json found for {tmp_path}" in caplog.text
    assert f"initializing a new {model_class.__name__} model" in caplog.text
    assert any(record.levelno == logging.WARNING and warning in record.message for record in caplog.records)


def test_load_pretrained_classifier_without_modules_json(
    reranker_bert_tiny_model: CrossEncoder, tmp_path: Path, caplog
) -> None:
    reranker_bert_tiny_model[0].save(str(tmp_path))

    with caplog.at_level(logging.WARNING):
        CrossEncoder(str(tmp_path))

    assert "No modules.json" not in caplog.text
    assert "classification head" not in caplog.text


@pytest.mark.parametrize(
    ("model_class", "warning"),
    [
        (CrossEncoder, "finetune the CrossEncoder before inference"),
        (SparseEncoder, "randomly initialized SparseAutoEncoder"),
        (MultiVectorEncoder, "randomly initialized projection"),
    ],
)
def test_load_logs_converting_model_type(
    stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path, caplog, model_class: type, warning: str
) -> None:
    stsb_bert_tiny_model.save(str(tmp_path))

    with caplog.at_level(logging.WARNING):
        model_class(str(tmp_path))

    assert f"Converting SentenceTransformer model {tmp_path} to {model_class.__name__}" in caplog.text
    assert warning in caplog.text


class _FakeEvaluator(BaseEvaluator):
    def __init__(self, result: dict[str, float]) -> None:
        super().__init__()
        self.result = result
        self.calls: list[tuple] = []

    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        self.calls.append((model, output_path))
        return self.result


def test_evaluate_calls_evaluator(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """evaluate() should call the evaluator and return its result."""
    evaluator = _FakeEvaluator({"score": 0.95})

    result = stsb_bert_tiny_model.evaluate(evaluator)
    assert result == {"score": 0.95}
    assert len(evaluator.calls) == 1
    assert evaluator.calls[0] == (stsb_bert_tiny_model, None)


def test_evaluate_creates_output_dir(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    """evaluate() should create output_path directory if it doesn't exist."""
    evaluator = _FakeEvaluator({"score": 0.9})
    output_path = str(tmp_path / "eval_output" / "nested")

    result = stsb_bert_tiny_model.evaluate(evaluator, output_path=output_path)

    assert result == {"score": 0.9}
    assert os.path.isdir(output_path)
    assert evaluator.calls[0] == (stsb_bert_tiny_model, output_path)


def test_load_module_class_from_ref_sentence_transformers(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A sentence_transformers.* class ref should be imported directly."""
    from sentence_transformers.sentence_transformer.modules import Pooling

    cls = stsb_bert_tiny_model._load_module_class_from_ref(
        "sentence_transformers.sentence_transformer.modules.Pooling",
        model_name_or_path="unused",
        trust_remote_code=False,
        revision=None,
        model_kwargs=None,
    )
    assert cls is Pooling


def test_load_module_class_from_ref_untrusted_ref_raises(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-sentence_transformers class ref without `trust_remote_code=True` is refused: the import
    would run repository-chosen code."""
    dynamic_loading_attempted = False

    def mock_get_class(class_ref, model_name_or_path, **kwargs):
        nonlocal dynamic_loading_attempted
        dynamic_loading_attempted = True
        raise OSError("must not be reached for an untrusted ref")

    monkeypatch.setattr(
        "transformers.dynamic_module_utils.get_class_from_dynamic_module",
        mock_get_class,
    )

    with pytest.raises(ValueError, match="trust_remote_code"):
        stsb_bert_tiny_model._load_module_class_from_ref(
            "torch.nn.Linear",
            model_name_or_path="nonexistent_path_12345",
            trust_remote_code=False,
            revision=None,
            model_kwargs=None,
        )
    # The refusal must come from the gate, before any remote (dynamic) loading is attempted.
    assert not dynamic_loading_attempted


def test_load_module_class_from_ref_trust_remote_code_fallback(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With trust_remote_code=True, should try dynamic import first, then fall back on error."""

    def mock_get_class(class_ref, model_name_or_path, **kwargs):
        raise OSError("not found")

    monkeypatch.setattr(
        "transformers.dynamic_module_utils.get_class_from_dynamic_module",
        mock_get_class,
    )

    cls = stsb_bert_tiny_model._load_module_class_from_ref(
        "torch.nn.ReLU",
        model_name_or_path="nonexistent_path_12345",
        trust_remote_code=True,
        revision=None,
        model_kwargs=None,
    )
    assert cls is nn.ReLU


def test_load_module_class_from_ref_code_revision(stsb_bert_tiny_model: SentenceTransformer) -> None:
    model_kwargs = {"code_revision": "v1.0", "other": "value"}
    with patch("transformers.dynamic_module_utils.get_class_from_dynamic_module", return_value=nn.ReLU) as load_class:
        stsb_bert_tiny_model._load_module_class_from_ref(
            "torch.nn.ReLU",
            model_name_or_path="unused",
            trust_remote_code=True,
            revision="main",
            model_kwargs=model_kwargs,
        )
    assert load_class.call_args.kwargs["code_revision"] == "v1.0"
    assert model_kwargs == {"code_revision": "v1.0", "other": "value"}


def test_code_revision_reaches_backbone(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    stsb_bert_tiny_model.save_pretrained(tmp_path, create_model_card=False)
    with patch.object(AutoModel, "from_pretrained", wraps=AutoModel.from_pretrained) as load_backbone:
        SentenceTransformer(
            tmp_path,
            revision="model-rev",
            model_kwargs={"code_revision": "code-rev"},
            trust_remote_code=True,
            local_files_only=True,
        )
    assert load_backbone.call_args.kwargs["revision"] == "model-rev"
    assert load_backbone.call_args.kwargs["code_revision"] == "code-rev"


@pytest.mark.parametrize("backend", ["onnx", "openvino"])
def test_backend_code_revision(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path, backend: str) -> None:
    pytest.importorskip(
        "optimum.onnxruntime.modeling" if backend == "onnx" else "optimum.intel.openvino", exc_type=ImportError
    )
    stsb_bert_tiny_model.save_pretrained(tmp_path, create_model_card=False)
    model_kwargs = {"provider": "CPUExecutionProvider"} if backend == "onnx" else {}
    pinned = {**model_kwargs, "code_revision": "code-rev"}
    with pytest.raises(ValueError, match="export does not support code_revision"):
        SentenceTransformer(tmp_path, backend=backend, model_kwargs=pinned)

    model = SentenceTransformer(tmp_path, backend=backend, device="cpu", model_kwargs=model_kwargs)
    model.save_pretrained(tmp_path, create_model_card=False)
    with pytest.raises(ValueError, match="export does not support code_revision"):
        SentenceTransformer(tmp_path, backend=backend, model_kwargs={**pinned, "export": True})

    reloaded = SentenceTransformer(tmp_path, backend=backend, device="cpu", model_kwargs=pinned)
    np.testing.assert_allclose(reloaded.encode("hello"), model.encode("hello"))


def test_t5_loads_with_code_revision(tmp_path: Path) -> None:
    config = T5Config(vocab_size=5, d_model=8, d_ff=16, d_kv=4, num_heads=2, num_layers=1)
    T5EncoderModel(config).save_pretrained(tmp_path)
    BertTokenizer().save_pretrained(tmp_path)
    model_kwargs = {"code_revision": "code-rev"}
    model = SentenceTransformer(tmp_path, model_kwargs=model_kwargs, local_files_only=True)
    saved_path = tmp_path / "saved"
    model.save_pretrained(saved_path, create_model_card=False)

    reloaded = SentenceTransformer(saved_path, model_kwargs=model_kwargs, local_files_only=True)
    assert isinstance(reloaded.transformers_model, T5EncoderModel)
    assert model_kwargs == {"code_revision": "code-rev"}


@pytest.mark.parametrize("model_class", [SentenceTransformer, CrossEncoder, SparseEncoder])
def test_model_path_pointing_to_a_file_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_class: type
) -> None:
    """A path that exists but is not a directory is not a local model, and must be rejected before any
    loading happens. `load_file_path` only skips its Hub fallback for real directories, so accepting a file
    would source `modules.json` (and the module class it names) from the Hub while the path still counts as
    local. A file whose name collides with a repo id would then silently load that repo (#3801).
    """
    collision = tmp_path / "bert-base-uncased"
    collision.write_text("not a model")

    def fail_hub_request(*args, **kwargs):
        raise AssertionError("no Hub request may be made for a path that points to a file")

    monkeypatch.setattr("sentence_transformers.util.file_io.hf_hub_download", fail_hub_request)
    monkeypatch.setattr("sentence_transformers.util.file_io.snapshot_download", fail_hub_request)

    with pytest.raises(NotADirectoryError, match="is a file, not a directory"):
        model_class(str(collision))


@pytest.mark.parametrize("model_class", [SentenceTransformer, CrossEncoder, SparseEncoder, MultiVectorEncoder])
@pytest.mark.parametrize("path_type", [str, Path])
def test_missing_model_path_raises_file_not_found(tmp_path: Path, model_class: type, path_type: type) -> None:
    missing = tmp_path / "checkpoints" / "does-not-exist"
    with pytest.raises(FileNotFoundError, match="not found"):
        model_class(path_type(missing))


def _setup_hub_mocks(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict | list]:
    """Set up common mocks for push_to_hub tests.

    Returns a dict with:
      - "upload_folder": dict capturing the most recent upload_folder kwargs
      - "create_branch_calls": list of (repo_id, branch) tuples
    """
    state = {"upload_folder": {}, "create_branch_calls": []}

    def mock_create_repo(self, repo_id, **kwargs):
        return RepoUrl(f"https://huggingface.co/{repo_id}")

    def mock_upload_folder(self, **kwargs):
        state["upload_folder"].update(kwargs)
        commit_hash = "123456" if kwargs.get("revision") is None else "678901"
        commit_info_kwargs = {
            "commit_url": f"https://huggingface.co/{kwargs.get('repo_id')}/commit/{commit_hash}",
            "commit_message": "commit_message",
            "commit_description": "commit_description",
            "oid": "oid",
            "pr_url": f"https://huggingface.co/{kwargs.get('repo_id')}/discussions/123",
        }
        try:
            return CommitInfo(**commit_info_kwargs)
        except TypeError:
            return CommitInfo(**commit_info_kwargs, _endpoint=None)

    def mock_create_branch(self, repo_id, branch, revision=None, **kwargs):
        state["create_branch_calls"].append((repo_id, branch))
        return None

    monkeypatch.setattr(HfApi, "create_repo", mock_create_repo)
    monkeypatch.setattr(HfApi, "upload_folder", mock_upload_folder)
    monkeypatch.setattr(HfApi, "create_branch", mock_create_branch)

    return state


def test_push_to_hub_sparse_encoder(splade_bert_tiny_model: SparseEncoder, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _setup_hub_mocks(monkeypatch)
    mock_kwargs = state["upload_folder"]
    model = splade_bert_tiny_model

    url = model.push_to_hub("sparse-encoder-testing/splade-bert-tiny-nq")
    assert mock_kwargs["repo_id"] == "sparse-encoder-testing/splade-bert-tiny-nq"
    assert url == "https://huggingface.co/sparse-encoder-testing/splade-bert-tiny-nq/commit/123456"
    mock_kwargs.clear()

    url = model.push_to_hub("sparse-encoder-testing/splade-bert-tiny-nq", create_pr=True)
    assert url == "https://huggingface.co/sparse-encoder-testing/splade-bert-tiny-nq/discussions/123"
    mock_kwargs.clear()

    url = model.push_to_hub("sparse-encoder-testing/splade-bert-tiny-nq", revision="test-branch")
    assert mock_kwargs["revision"] == "test-branch"
    assert url == "https://huggingface.co/sparse-encoder-testing/splade-bert-tiny-nq/commit/678901"


def test_push_to_hub_create_pr_commit_description_sentence_transformer(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _setup_hub_mocks(monkeypatch)
    mock_kwargs = state["upload_folder"]
    model = stsb_bert_tiny_model
    repo_id = "sentence-transformers-testing/stsb-bert-tiny-safetensors"

    model.push_to_hub(repo_id, create_pr=True)
    desc = mock_kwargs["commit_description"]
    assert "automatically generated to add SentenceTransformer compatibility" in desc
    assert "push_to_hub" in desc
    assert "Full Model Architecture" in desc
    assert str(model) in desc
    assert "model.encode(" in desc
    assert "model.similarity(" in desc
    assert "from sentence_transformers import SentenceTransformer" in desc
    assert f'"{repo_id}"' in desc
    assert 'backend="torch"' in desc


def test_push_to_hub_create_pr_commit_description_cross_encoder(
    reranker_bert_tiny_model: CrossEncoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _setup_hub_mocks(monkeypatch)
    mock_kwargs = state["upload_folder"]
    model = reranker_bert_tiny_model
    repo_id = "cross-encoder-testing/reranker-bert-tiny"

    model.push_to_hub(repo_id, create_pr=True)
    desc = mock_kwargs["commit_description"]
    assert "automatically generated to add CrossEncoder compatibility" in desc
    assert "Full Model Architecture" in desc
    assert "model.predict(" in desc
    assert "model.rank(" in desc
    assert "from sentence_transformers import CrossEncoder" in desc
    assert f'"{repo_id}"' in desc


def test_push_to_hub_create_pr_commit_description_sparse_encoder(
    splade_bert_tiny_model: SparseEncoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _setup_hub_mocks(monkeypatch)
    mock_kwargs = state["upload_folder"]
    model = splade_bert_tiny_model
    repo_id = "sparse-encoder-testing/splade-bert-tiny-nq"

    model.push_to_hub(repo_id, create_pr=True)
    desc = mock_kwargs["commit_description"]
    assert "automatically generated to add SparseEncoder compatibility" in desc
    assert "Full Model Architecture" in desc
    assert "model.encode(" in desc
    assert "model.similarity(" in desc
    assert "from sentence_transformers import SparseEncoder" in desc
    assert f'"{repo_id}"' in desc


def test_push_to_hub_no_commit_description_without_create_pr(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _setup_hub_mocks(monkeypatch)
    mock_kwargs = state["upload_folder"]

    stsb_bert_tiny_model.push_to_hub("test-org/test-model")
    assert mock_kwargs["commit_description"] is None


def test_push_to_hub_commit_message_includes_backend(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _setup_hub_mocks(monkeypatch)
    mock_kwargs = state["upload_folder"]

    stsb_bert_tiny_model.push_to_hub("test-org/test-model")
    assert mock_kwargs["commit_message"] == "Add new SentenceTransformer model"


def test_push_to_hub_create_branch_on_revision(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _setup_hub_mocks(monkeypatch)

    stsb_bert_tiny_model.push_to_hub("test-org/test-model")
    assert state["create_branch_calls"] == []

    stsb_bert_tiny_model.push_to_hub("test-org/test-model", revision="my-branch")
    assert ("test-org/test-model", "my-branch") in state["create_branch_calls"]


def test_save_to_hub_deprecation_warning(
    splade_bert_tiny_model: SparseEncoder, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """save_to_hub should log a deprecation warning."""
    _setup_hub_mocks(monkeypatch)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        url = splade_bert_tiny_model.save_to_hub("sparse-encoder-testing/splade-bert-tiny-nq")
        assert url == "https://huggingface.co/sparse-encoder-testing/splade-bert-tiny-nq/commit/123456"
        assert any("save_to_hub" in record.message and "deprecated" in record.message for record in caplog.records)


def test_save_to_hub_organization_conflict_raises(
    splade_bert_tiny_model: SparseEncoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_to_hub with conflicting organization in repo_id should raise ValueError."""
    _setup_hub_mocks(monkeypatch)

    with pytest.raises(ValueError, match="Providing an `organization` to `save_to_hub` is deprecated"):
        splade_bert_tiny_model.save_to_hub("org1/model-name", organization="different-org")


def test_tokenize_deprecation_warning(stsb_bert_tiny_model: SentenceTransformer, caplog) -> None:
    """tokenize() should emit a warning directing to preprocess()."""
    with caplog.at_level(logging.WARNING, logger="sentence_transformers.base.model"):
        result = stsb_bert_tiny_model.tokenize(["Hello world"])
    assert "tokenize" in caplog.text and "deprecated" in caplog.text and "preprocess" in caplog.text
    assert isinstance(result, (dict, UserDict))


@pytest.mark.parametrize("name", ["activation_checkpointing", "gradient_checkpointing"])
@pytest.mark.parametrize(
    "model_fixture",
    ["stsb_bert_tiny_model", "reranker_bert_tiny_model", "splade_bert_tiny_model", "mve_bert_tiny_model"],
)
def test_checkpointing_enable(name: str, model_fixture: str, request: pytest.FixtureRequest) -> None:
    model = request.getfixturevalue(model_fixture)
    getattr(model, f"{name}_enable")(**{f"{name}_kwargs": {"use_reentrant": False}})
    assert any(getattr(module, "gradient_checkpointing", False) for module in model.transformers_model.modules())


@pytest.mark.parametrize("name", ["activation_checkpointing", "gradient_checkpointing"])
@pytest.mark.parametrize("module_api", ["new", "old", "both"])
@pytest.mark.parametrize("checkpointing_kwargs", [None, {"use_reentrant": False}])
def test_checkpointing_enable_options(name: str, module_api: str, checkpointing_kwargs: dict | None) -> None:
    module = nn.Module()
    if module_api in ("new", "both"):
        module.activation_checkpointing_enable = MagicMock()
    if module_api in ("old", "both"):
        module.gradient_checkpointing_enable = MagicMock()
    model = SentenceTransformer(modules=[module], device="cpu")

    getattr(model, f"{name}_enable")(**{f"{name}_kwargs": checkpointing_kwargs}, every_n_layers=2, offload=True)

    method = module.gradient_checkpointing_enable if module_api == "old" else module.activation_checkpointing_enable
    method.assert_called_once_with(checkpointing_kwargs, every_n_layers=2, offload=True)
    if module_api == "both":
        module.gradient_checkpointing_enable.assert_not_called()


@pytest.mark.parametrize("name", ["activation_checkpointing", "gradient_checkpointing"])
def test_checkpointing_enable_skips_unsupported_wrapper(name: str, caplog: pytest.LogCaptureFixture) -> None:
    child = nn.Module()
    child.activation_checkpointing_enable = MagicMock()
    wrapper = nn.Sequential(child, nn.Identity())
    wrapper.supports_gradient_checkpointing = False
    setattr(wrapper, f"{name}_enable", MagicMock())
    model = SentenceTransformer(modules=[wrapper], device="cpu")

    model.activation_checkpointing_enable({"use_reentrant": False})

    getattr(wrapper, f"{name}_enable").assert_not_called()
    child.activation_checkpointing_enable.assert_called_once_with({"use_reentrant": False})
    assert "does not support activation checkpointing" in caplog.text


def test_device_property(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """device property should return a torch.device."""
    dev = stsb_bert_tiny_model.device
    assert isinstance(dev, torch.device)
    assert dev == next(stsb_bert_tiny_model.parameters()).device


@pytest.mark.parametrize(
    "model_class, model_id",
    [
        (SentenceTransformer, "sentence-transformers-testing/stsb-bert-tiny-safetensors"),
        (CrossEncoder, "cross-encoder-testing/reranker-bert-tiny-gooaq-bce"),
        (SparseEncoder, "sparse-encoder-testing/inference-free-splade-bert-tiny-nq"),
    ],
)
def test_device_map_controls_placement(model_class: type, model_id: str) -> None:
    """A ``device_map`` in ``model_kwargs`` must control placement and not be overridden by the
    auto-detected ``device``. Previously the unconditional ``self.to(device)`` would e.g. pull a
    ``device_map="cuda:1"`` model back onto ``cuda:0``. The fix lives in the shared base, so this is
    checked for every model family. See #3822."""
    # device_map pins the backbone to CPU. Even when a GPU is present (so the auto-detected device
    # would be cuda), the device_map must win and nothing should be moved to cuda.
    model = model_class(model_id, model_kwargs={"device_map": {"": "cpu"}})
    assert model.transformers_model.device.type == "cpu"
    assert all(param.device.type == "cpu" for param in model.parameters())


def test_device_argument_warns_when_device_map_present(caplog: pytest.LogCaptureFixture) -> None:
    """Passing both ``device`` and a ``device_map`` should warn that ``device_map`` wins. See #3822."""
    model_id = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
    with caplog.at_level(logging.WARNING, logger="sentence_transformers.base.model"):
        # device="cuda" is inert here (device_map controls placement), so this is safe without a GPU.
        model = SentenceTransformer(model_id, device="cuda", model_kwargs={"device_map": {"": "cpu"}})
    assert model.device.type == "cpu"
    assert "Ignoring `device=cuda`" in caplog.text


def test_encode_ignores_a_device_for_a_device_map_model(caplog: pytest.LogCaptureFixture) -> None:
    """``encode`` must honour a ``device_map`` too, not just the constructor. See #3822.

    ``transformers`` hands a model to accelerate only when the map spans several devices or offloads
    to disk, so for a single-device map the requested map is the only trace there is to go on.
    """
    model_id = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
    model = SentenceTransformer(model_id, model_kwargs={"device_map": {"": "cpu"}})
    assert model._accelerate_placement_hook is None

    with caplog.at_level(logging.WARNING, logger="sentence_transformers.base.model"):
        with (
            patch.object(model, "to", wraps=model.to) as move,
            patch.object(model, "_place_modules", wraps=model._place_modules) as align,
        ):
            model.encode(["hello"], device="meta")
            model.encode(["hello"], device="meta")

    move.assert_not_called()
    align.assert_called_once_with()
    assert "Ignoring `device=meta`" in caplog.text


def test_device_map_alignment_reaches_modules_outside_the_backbone() -> None:
    """A ``Router`` holds the backbone several levels down, so alignment cannot skip modules by index.

    ``self[0]`` is the entire model for a Router-first architecture, while the query route holds
    parameters accelerate never placed and that nothing else would move onto the backbone's device.
    """
    model = SparseEncoder(
        "sparse-encoder-testing/inference-free-splade-bert-tiny-nq", model_kwargs={"device_map": {"": "cpu"}}
    )
    route = model[0].sub_modules["query"]
    assert model.transformers_model not in list(route.modules())
    route.register_buffer("state", torch.ones(1, dtype=torch.float64))
    backbone_dtype = model.transformers_model.dtype

    model._place_modules()

    assert route.state.device == model.device
    assert route.state.dtype == model.dtype
    assert model.transformers_model.dtype == backbone_dtype


def test_pool_takes_placement_over_from_an_undispatched_device_map() -> None:
    """The pool guard must ask about accelerate hooks, not about the ``device_map`` itself.

    ``device_map="auto"`` on a model that fits attaches no hooks, so pooling is safe. The pool then
    owns placement, and clearing the requested map is what lets each worker move its own copy.
    """
    model = SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors", model_kwargs={"device_map": {"": "cpu"}}
    )
    with patch("torch.multiprocessing.get_context"):  # the guard and hand-off, without real workers
        model.start_multi_process_pool(["cpu"])

    assert model._device_map is None
    with patch.object(model, "to", wraps=model.to) as move:
        model._resolve_inference_device("meta")
    move.assert_called_once()


@pytest.mark.slow
@pytest.mark.parametrize(
    "target_devices",
    [
        ["cpu", "cpu"],
        pytest.param(
            ["cpu", "cuda:0"], marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
    ids=["cpu", "cpu_cuda"],
)
def test_multi_process_encoding_works_with_an_undispatched_device_map(target_devices: list[str]) -> None:
    """``device_map="auto"`` on a model that fits leaves an ordinary model, which a pool can still use.

    ``transformers`` attaches no accelerate hooks in that case, so moving the model to the CPU to share
    it is safe, and each worker is then free to place its own copy.
    """
    model = SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors", model_kwargs={"device_map": "auto"}
    )
    expected = model.encode(["a", "b", "c", "d"])
    embeddings = model.encode(["a", "b", "c", "d"], device=target_devices, chunk_size=2)

    assert embeddings.shape == (4, 128)
    np.testing.assert_allclose(embeddings, expected, rtol=1e-4, atol=1e-5)
    assert model._device_map is None  # the pool took placement over from the `device_map`


ENCODE_MODELS = [
    ("stsb_bert_tiny_model", "encode", ["hello"]),
    ("splade_bert_tiny_model", "encode", ["hello"]),
    ("reranker_bert_tiny_model", "predict", [("query", "passage")]),
    ("mve_bert_tiny_model", "encode", ["hello"]),
    ("static_embedding_model", "encode", ["hello"]),
]
ENCODE_MODEL_IDS = [
    "sentence_transformer",
    "sparse_encoder",
    "cross_encoder",
    "multi_vector_encoder",
    "static_embedding",
]
PLACEMENT_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]


@pytest.mark.parametrize(["model_fixture", "encode_method", "inputs"], ENCODE_MODELS, ids=ENCODE_MODEL_IDS)
def test_encode_does_not_move_a_model_that_is_already_in_place(
    request: pytest.FixtureRequest, model_fixture: str, encode_method: str, inputs: list
) -> None:
    """Encoding must skip redundant moves for every model family, including static embeddings."""
    model = request.getfixturevalue(model_fixture)

    with patch.object(model, "to", wraps=model.to) as move:
        getattr(model, encode_method)(inputs)
    move.assert_not_called()


@pytest.mark.parametrize("spelling", ["type", "type_and_index", "device_object"])
def test_encode_recognises_every_spelling_of_the_device_it_is_on(
    stsb_bert_tiny_model: SentenceTransformer, spelling: str
) -> None:
    """``"cuda"`` and ``torch.device("cpu")`` name the device the model's parameters are on.

    A parameter on an accelerator always reports an index, so comparing ``torch.device("cuda")``
    against it would differ and move the model on every call. The requested device is resolved the
    way a tensor reports it to keep the two comparable. The spellings are derived from the device
    the model loaded onto, so the accelerator case is exercised wherever one is available.
    """
    device = stsb_bert_tiny_model.device
    requested = {
        "type": device.type,
        "type_and_index": f"{device.type}:{device.index or 0}",
        "device_object": device,
    }[spelling]
    with patch.object(stsb_bert_tiny_model, "to", wraps=stsb_bert_tiny_model.to) as move:
        stsb_bert_tiny_model.encode(["hello"], device=requested)
    move.assert_not_called()


@pytest.mark.parametrize(["model_fixture", "encode_method", "inputs"], ENCODE_MODELS[:4], ids=ENCODE_MODEL_IDS[:4])
@pytest.mark.parametrize("stranded", ["buffer", "module"])
@pytest.mark.parametrize("explicit_device", [False, True])
def test_encode_moves_a_model_that_is_not_in_place(
    request: pytest.FixtureRequest,
    model_fixture: str,
    encode_method: str,
    inputs: list,
    stranded: str,
    explicit_device: bool,
) -> None:
    """A model that spans two devices must still be moved when a device is asked for.

    ``model.device`` reports the underlying transformers model, so a separately loaded module or a
    buffer can sit elsewhere without showing up there. ``to()`` moves buffers as well as parameters,
    so both have to be considered.
    """
    model = request.getfixturevalue(model_fixture)
    expected = model.device
    requested = f"{expected.type}:{expected.index or 0}" if explicit_device else None

    if stranded == "buffer":
        name, buffer = next(iter(model.named_buffers()))
        owner = model.get_submodule(name.rsplit(".", 1)[0])
        attribute = name.rsplit(".", 1)[1]
        setattr(owner, attribute, None)
        owner.register_buffer(attribute, buffer.to("meta"))
    else:
        module = [child for child in model.modules() if next(child.parameters(recurse=False), None) is not None][-1]
        module.to("meta")

    with patch.object(model, "to", wraps=model.to) as move:
        with contextlib.suppress(NotImplementedError):  # a meta tensor cannot be moved back
            getattr(model, encode_method)(inputs, device=requested)
    move.assert_called_once_with(requested if explicit_device else expected)


@pytest.fixture
def dispatched_model(tmp_path_factory: pytest.TempPathFactory) -> SentenceTransformer:
    """Offload the first module so parameter order cannot identify the execution device."""
    return SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        model_kwargs={
            "device_map": {"embeddings": "disk", "encoder": "cpu", "pooler": "cpu"},
            "offload_folder": str(tmp_path_factory.mktemp("offload")),
        },
    )


def test_multi_process_pool_refuses_a_dispatched_model(dispatched_model: SentenceTransformer) -> None:
    """accelerate's hooks cannot survive being moved to the CPU and forked into worker processes."""
    with pytest.raises(ValueError, match="dispatched by accelerate"):
        dispatched_model.start_multi_process_pool(["cpu"])


def test_device_reports_where_a_dispatched_model_runs(dispatched_model: SentenceTransformer) -> None:
    """An offloaded parameter sits on ``meta`` until accelerate streams it in, so it cannot name the device."""
    assert dispatched_model.transformers_model.device == torch.device("meta")
    assert dispatched_model.device == torch.device("cpu")


def test_encode_with_composed_accelerate_hooks(dispatched_model: SentenceTransformer) -> None:
    from accelerate.hooks import ModelHook, add_hook_to_module

    expected = dispatched_model.encode(["hello"])
    add_hook_to_module(dispatched_model.transformers_model, ModelHook(), append=True)

    assert dispatched_model.device == torch.device("cpu")
    np.testing.assert_allclose(dispatched_model.encode(["hello"]), expected)


@pytest.mark.parametrize("hooked", [False, True])
def test_placement_hook_is_cached(hooked: bool) -> None:
    from accelerate.hooks import ModelHook

    module = nn.Linear(2, 2)
    hook = None
    if hooked:
        hook = ModelHook()
        hook.execution_device = torch.device("cpu")
        module._hf_hook = hook

    model = SentenceTransformer(modules=[module], device="cpu")
    assert model._accelerate_placement_hook is hook
    with patch.object(model, "modules", side_effect=AssertionError("Unexpected module scan")):
        assert model._accelerate_placement_hook is hook
        assert model._placement_is_delegated is hooked
        model._device_map = {"": "cpu"}
        assert model._placement_is_delegated
        model._device_map = None
        assert model._placement_is_delegated is hooked
    model._resolve_inference_device(None)
    assert model.__dict__["_accelerate_placement_hook"] is hook


def test_clear_placement_cache_refreshes_added_replaced_and_removed_hooks() -> None:
    from accelerate.hooks import ModelHook

    model = SentenceTransformer(modules=[nn.Linear(2, 2)], device="cpu")
    model._resolve_inference_device(None)
    for hook in [ModelHook(), ModelHook(), None]:
        if hook is not None:
            hook.execution_device = torch.device("cpu")
        model[0]._hf_hook = hook
        model.clear_placement_cache()
        assert "_accelerate_placement_hook" not in model.__dict__
        assert model._accelerate_placement_hook is hook
        assert model._placement_is_delegated is (hook is not None)


def test_first_inference_alignment_retries_after_failure() -> None:
    model = SentenceTransformer(modules=[nn.Linear(2, 2)], device="cpu")
    model._device_map = {"": "cpu"}
    model.register_buffer("state", torch.ones(1, device="meta"))
    with pytest.raises(NotImplementedError, match="meta"):
        model._resolve_inference_device(None)
    assert not model._modules_placed

    model.state = torch.ones(1)
    model._resolve_inference_device(None)
    assert model._modules_placed
    with patch.object(model, "_place_modules", side_effect=AssertionError("Unexpected alignment")):
        model._resolve_inference_device(None)


def test_clear_placement_cache_realigns_modules_added_after_inference() -> None:
    model = SentenceTransformer(modules=[nn.Linear(2, 2)], device="cpu")
    model._device_map = {"": "cpu"}
    model._resolve_inference_device(None)
    module = nn.Linear(2, 2, dtype=torch.float64)
    model.add_module("dense", module)
    model._resolve_inference_device(None)
    assert module.weight.dtype == torch.float64

    model.clear_placement_cache()
    model._resolve_inference_device(None)
    assert module.weight.dtype == torch.float32


@pytest.mark.parametrize("prebuilt", [False, True])
@pytest.mark.parametrize("execution_device", PLACEMENT_DEVICES)
def test_offloaded_static_embedding(tmp_path: Path, prebuilt: bool, execution_device: str) -> None:
    from accelerate import disk_offload
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from sentence_transformers.sentence_transformer.modules import StaticEmbedding

    tokenizer = Tokenizer(WordLevel({"hello": 0, "[UNK]": 1}, unk_token="[UNK]"))
    embedding = StaticEmbedding(tokenizer, embedding_dim=8)
    model = SentenceTransformer(modules=[embedding], device="cpu")
    expected = model.encode(["hello"])
    disk_offload(embedding, str(tmp_path), execution_device=torch.device(execution_device))
    model.clear_placement_cache()
    if prebuilt:
        model = SentenceTransformer(modules=[embedding], device="cpu")

    assert model.transformers_model is None
    assert model.device == torch.device(execution_device)
    with patch.object(model, "to", wraps=model.to) as move:
        np.testing.assert_allclose(model.encode(["hello"]), expected)
        np.testing.assert_allclose(model.encode(["hello"], device="meta"), expected)
    move.assert_not_called()
    with pytest.raises(RuntimeError, match="offloaded"):
        model.half()
    with pytest.raises(ValueError, match="dispatched by accelerate"):
        model.start_multi_process_pool(["cpu"])


def test_dispatched_second_backbone_is_not_cast_or_moved(
    stsb_bert_tiny_model: SentenceTransformer, dispatched_model: SentenceTransformer
) -> None:
    from sentence_transformers.base.modules import Router

    router = Router({"query": list(stsb_bert_tiny_model), "document": list(dispatched_model)})
    model = SentenceTransformer(modules=[router], device="cpu")
    assert model.transformers_model is stsb_bert_tiny_model.transformers_model
    assert model.device == torch.device("cpu")
    np.testing.assert_allclose(model.encode_document(["hello"]), dispatched_model.encode(["hello"]))
    with pytest.raises(RuntimeError, match="offloaded"):
        model.to(torch.float16)


@pytest.mark.parametrize("move_method", ["to", "cpu"])
def test_explicit_move_overrides_a_single_device_map(move_method: str) -> None:
    model = SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors", model_kwargs={"device_map": {"": "cpu"}}
    )
    model._resolve_inference_device(None)
    model.to(torch.float64)
    assert model._placement_is_delegated
    model._resolve_inference_device(None)
    if move_method == "to":
        model.to("cpu")
    else:
        model.cpu()
    assert not model._placement_is_delegated


@pytest.mark.parametrize(
    "args, kwargs, overrides_map",
    [
        pytest.param((), {"device": "cpu"}, True, id="device_keyword"),
        pytest.param(("cpu", torch.float64), {}, True, id="device_and_dtype"),
        pytest.param((torch.empty(0),), {}, True, id="tensor_positional"),
        pytest.param((), {"tensor": torch.empty(0)}, True, id="tensor_keyword"),
        pytest.param((torch.float64,), {}, False, id="dtype_positional"),
        pytest.param((), {"dtype": torch.float64}, False, id="dtype_keyword"),
        pytest.param((None, torch.float64), {}, False, id="none_and_dtype"),
        pytest.param((), {"memory_format": torch.preserve_format}, False, id="memory_format"),
        pytest.param((), {}, False, id="no_arguments"),
    ],
)
def test_to_overloads_respect_device_map(args: tuple, kwargs: dict, overrides_map: bool) -> None:
    model = SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors", model_kwargs={"device_map": {"": "cpu"}}
    )

    model.to(*args, **kwargs)

    assert model._device_map == (None if overrides_map else {"": "cpu"})


def test_device_uses_buffers_without_parameters() -> None:
    module = nn.Module()
    module.register_buffer("state", torch.ones(1))
    model = SentenceTransformer(modules=[module], device="cpu")
    model.to("meta")
    assert model.device == torch.device("meta")


def test_device_move_does_not_turn_parameters_into_inference_tensors() -> None:
    model = SentenceTransformer(modules=[nn.Linear(2, 2)], device="cpu")
    with torch.inference_mode():
        model._resolve_inference_device("meta")
    assert all(not parameter.is_inference() for parameter in model.parameters())


@pytest.mark.parametrize("inputs", [["hello"], []])
@pytest.mark.parametrize("model_class", [SentenceTransformer, SparseEncoder])
def test_parameterless_model_uses_requested_input_device(inputs: list[str], model_class: type) -> None:
    class InputEmbedding(Module):
        def preprocess(self, inputs: list[str], **kwargs) -> dict[str, Tensor]:
            return {"sentence_embedding": torch.ones(len(inputs), 3)}

        def forward(self, features: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
            return features

        def save(self, output_path: str, **kwargs) -> None:
            pass

    model = model_class(modules=[InputEmbedding()], device="cpu")
    kwargs = {"convert_to_sparse_tensor": False} if model_class is SparseEncoder else {}
    embeddings = model.encode(inputs, device="meta", convert_to_tensor=True, **kwargs)
    assert embeddings.device == torch.device("meta")
    assert embeddings.shape == ((1, 3) if inputs else (0,))


def test_parameterless_cross_encoder_uses_requested_device_for_empty_predictions() -> None:
    model = CrossEncoder(modules=[nn.Identity()], device="cpu")
    scores = model.predict([], device="meta", convert_to_tensor=True)
    assert scores.device == torch.device("meta")
    assert scores.shape == (0,)


@pytest.mark.parametrize(["model_fixture", "encode_method", "inputs"], ENCODE_MODELS[:4], ids=ENCODE_MODEL_IDS[:4])
@pytest.mark.parametrize("execution_device", PLACEMENT_DEVICES)
@pytest.mark.parametrize("offload", ["cpu", "disk"])
def test_offloaded_inference_for_each_model_family(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    model_fixture: str,
    encode_method: str,
    inputs: list,
    execution_device: str,
    offload: str,
) -> None:
    from accelerate import cpu_offload, disk_offload

    model = request.getfixturevalue(model_fixture).to("cpu")
    expected = getattr(model, encode_method)(inputs)
    model.to(execution_device)
    if offload == "disk":
        disk_offload(model.transformers_model, str(tmp_path), execution_device=torch.device(execution_device))
    else:
        cpu_offload(model.transformers_model, execution_device=torch.device(execution_device))
    model.clear_placement_cache()

    assert model.device == torch.device(execution_device)
    before = {name: parameter.device for name, parameter in model.named_parameters()}

    with patch.object(model, "to", wraps=model.to) as move:
        actual = getattr(model, encode_method)(inputs)

    move.assert_not_called()
    assert {name: parameter.device for name, parameter in model.named_parameters()} == before
    torch.testing.assert_close(actual, expected, check_device=False, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", [None, "cpu", "cpu:0"])
def test_encode_torchao_quantized_weights(stsb_bert_tiny_model: SentenceTransformer, device: str | None) -> None:
    quantization = pytest.importorskip("torchao.quantization")
    model = stsb_bert_tiny_model.to("cpu")
    quantization.quantize_(
        model.transformers_model, quantization.Int8WeightOnlyConfig(version=2, set_inductor_config=False)
    )

    embeddings = model.encode(["hello"], device=device)

    assert embeddings.shape == (1, 128)
    assert np.isfinite(embeddings).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(["model_fixture", "encode_method", "inputs"], ENCODE_MODELS, ids=ENCODE_MODEL_IDS)
def test_encode_cpu_cuda_round_trip(
    request: pytest.FixtureRequest, model_fixture: str, encode_method: str, inputs: list
) -> None:
    model = request.getfixturevalue(model_fixture).to("cpu")
    expected = getattr(model, encode_method)(inputs)
    for device in ("cuda", "cpu"):
        actual = getattr(model, encode_method)(inputs, device=device)
        tensors = list(model.parameters()) + list(model.buffers())
        assert all(tensor.device.type == device and not tensor.is_inference() for tensor in tensors)
        torch.testing.assert_close(actual, expected, check_device=False, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("device", [None, "cuda", "cuda:0", torch.device("cuda:0")], ids=str)
def test_encode_torchao_quantized_weights_on_cuda(
    stsb_bert_tiny_model: SentenceTransformer, device: str | torch.device | None
) -> None:
    quantization = pytest.importorskip("torchao.quantization")
    model = stsb_bert_tiny_model.to("cuda")
    quantization.quantize_(
        model.transformers_model, quantization.Int8WeightOnlyConfig(version=2, set_inductor_config=False)
    )
    with patch.object(model, "to", wraps=model.to) as move:
        embeddings = model.encode(["hello"], device=device)
    move.assert_not_called()
    assert embeddings.shape == (1, 128)
    assert np.isfinite(embeddings).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_encode_torchao_quantized_cpu_cuda_round_trip(stsb_bert_tiny_model: SentenceTransformer) -> None:
    quantization = pytest.importorskip("torchao.quantization")
    model = stsb_bert_tiny_model.to("cpu")
    quantization.quantize_(
        model.transformers_model, quantization.Int8WeightOnlyConfig(version=2, set_inductor_config=False)
    )
    expected = model.encode(["hello"])
    for device in ("cuda", "cpu"):
        actual = model.encode(["hello"], device=device)
        assert model.device.type == device
        assert all(not parameter.is_inference() for parameter in model.parameters())
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(["model_fixture", "encode_method", "inputs"], ENCODE_MODELS[:4], ids=ENCODE_MODEL_IDS[:4])
@pytest.mark.parametrize("offload", ["cpu", "disk"])
def test_load_gpu_offload_map_for_each_model_family(
    request: pytest.FixtureRequest, tmp_path: Path, model_fixture: str, encode_method: str, inputs: list, offload: str
) -> None:
    model = request.getfixturevalue(model_fixture).to("cpu")
    expected = getattr(model, encode_method)(inputs)
    prefix = "bert." if hasattr(model.transformers_model, "bert") else ""
    bert = model.transformers_model.bert if prefix else model.transformers_model
    device_map = {f"{prefix}{name}": "cuda:0" for name, _ in bert.named_children() if name != "encoder"}
    device_map.update(
        {
            f"{prefix}encoder.layer.{index}": offload if index == 0 else "cuda:0"
            for index in range(len(bert.encoder.layer))
        }
    )
    if prefix:
        device_map.update({name: "cuda:0" for name, _ in model.transformers_model.named_children() if name != "bert"})
    model.save(str(tmp_path / "model"))
    model = type(model)(
        str(tmp_path / "model"),
        model_kwargs={
            "device_map": device_map,
            "offload_folder": str(tmp_path / "offload"),
        },
    )
    assert model.device == torch.device("cuda:0")
    before = {name: parameter.device for name, parameter in model.named_parameters()}
    assert any(device.type == "meta" for device in before.values())
    actual = getattr(model, encode_method)(inputs)
    torch.testing.assert_close(actual, expected, check_device=False, rtol=1e-4, atol=1e-5)
    assert {name: parameter.device for name, parameter in model.named_parameters()} == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("device_map", ["auto", {"": "cpu"}, {"": "cuda:0"}], ids=["auto", "cpu", "cuda"])
@pytest.mark.parametrize("move_method", ["to", "device_method"])
def test_single_device_map_ignores_encode_device_until_explicit_move(device_map: str | dict, move_method: str) -> None:
    model = SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors", model_kwargs={"device_map": device_map}
    )
    assert model._accelerate_placement_hook is None
    initial_device = model.device
    target = "cpu" if initial_device.type == "cuda" else "cuda"
    expected = model.encode(["hello"])
    with patch.object(model, "to", wraps=model.to) as move:
        actual = model.encode(["hello"], device=target)
    move.assert_not_called()
    assert model.device == initial_device
    np.testing.assert_allclose(actual, expected)

    if move_method == "to":
        model.to(target)
    else:
        getattr(model, target)()
    assert not model._placement_is_delegated
    actual = model.encode(["hello"], device=initial_device)
    assert model.device == initial_device
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("offload", ["cpu", "disk"])
def test_mixed_gpu_offload_map_with_auxiliary_dense(tmp_path: Path, offload: str) -> None:
    from sentence_transformers.sentence_transformer.modules import Dense

    model = SentenceTransformer("sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cpu")
    model.add_module("dense", Dense(model.get_sentence_embedding_dimension(), 32))
    expected = model.encode(["hello"])
    model.save(str(tmp_path / "model"))
    model = SentenceTransformer(
        str(tmp_path / "model"),
        model_kwargs={
            "device_map": {"embeddings": offload, "encoder": "cuda:0", "pooler": "cuda:0"},
            "offload_folder": str(tmp_path / "offload"),
        },
    )
    assert model.device == torch.device("cuda:0")
    assert next(model.transformers_model.parameters()).device.type == "meta"
    assert model[-1].linear.weight.device == model.device
    before = {name: parameter.device for name, parameter in model.named_parameters()}
    for device in (None, "cpu", "cuda"):
        actual = model.encode(["hello"], device=device)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        assert {name: parameter.device for name, parameter in model.named_parameters()} == before


def test_placement_dtype_ignores_outer_parameters() -> None:
    from sentence_transformers.sentence_transformer.modules import Dense

    model = SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        model_kwargs={"device_map": {"": "cpu"}, "dtype": torch.float64},
    )
    dense = Dense(model.get_embedding_dimension(), 32).double()
    model.add_module("dense", dense)
    model.register_parameter("scale", nn.Parameter(torch.ones(1)))

    embeddings = model.encode(["hello"], convert_to_tensor=True)

    assert embeddings.shape == (1, 32)
    assert embeddings.dtype == dense.linear.weight.dtype == model.transformers_model.dtype == torch.float64
    torch.testing.assert_close(model.encode(["hello"], convert_to_tensor=True), embeddings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("explicit_device", [False, True])
@pytest.mark.parametrize(
    "placement, dtype",
    [
        ("ordinary", torch.float32),
        ("device_map", torch.float32),
        ("device_map", torch.float16),
        ("offload", torch.float32),
        ("offload", torch.float16),
    ],
)
def test_encode_aligns_appended_dense_module(
    stsb_bert_tiny_model: SentenceTransformer,
    tmp_path: Path,
    explicit_device: bool,
    placement: str,
    dtype: torch.dtype,
) -> None:
    from sentence_transformers.sentence_transformer.modules import Dense

    if placement == "ordinary":
        model = stsb_bert_tiny_model.to("cuda")
    else:
        device_map = (
            {"": "cuda:0"}
            if placement == "device_map"
            else {"embeddings": "disk", "encoder": "cuda:0", "pooler": "cuda:0"}
        )
        model = SentenceTransformer(
            "sentence-transformers-testing/stsb-bert-tiny-safetensors",
            model_kwargs={"device_map": device_map, "offload_folder": str(tmp_path), "dtype": dtype},
        )
    backbone_devices = {name: tensor.device for name, tensor in model.transformers_model.named_parameters()}
    dense = Dense(model.get_embedding_dimension(), 32)
    model.add_module("dense", dense)
    model.register_buffer("stranded", torch.ones(1))

    embeddings = model.encode(["hello"], device="cuda" if explicit_device else None, convert_to_tensor=True)

    assert embeddings.shape == (1, 32)
    assert embeddings.device == model.device == dense.linear.weight.device == model.stranded.device
    assert embeddings.dtype == dense.linear.weight.dtype == model.stranded.dtype == dtype
    assert not dense.linear.weight.is_inference()
    assert not model.stranded.is_inference()
    assert {name: tensor.device for name, tensor in model.transformers_model.named_parameters()} == backbone_devices
    with patch.object(model, "_place_modules", side_effect=AssertionError("Unexpected alignment")):
        repeated = model.encode(["hello"], convert_to_tensor=True)
    torch.testing.assert_close(repeated, embeddings)


@pytest.mark.parametrize("device", [None, "cpu"], ids=str)
def test_encode_leaves_a_dispatched_model_where_accelerate_put_it(
    dispatched_model: SentenceTransformer, device: str | None
) -> None:
    """accelerate owns placement for a ``device_map`` model, and moving it destroys the offloaded weights."""
    before = {name: parameter.device for name, parameter in dispatched_model.named_parameters()}

    with (
        patch.object(dispatched_model, "to", wraps=dispatched_model.to) as move,
        patch.object(dispatched_model, "_place_modules", wraps=dispatched_model._place_modules) as align,
    ):
        embeddings = dispatched_model.encode(["hello"], **({} if device is None else {"device": device}))
        repeated = dispatched_model.encode(["hello"], **({} if device is None else {"device": device}))

    move.assert_not_called()
    align.assert_called_once_with()
    np.testing.assert_allclose(repeated, embeddings)
    assert embeddings.shape == (1, 128)
    assert {name: parameter.device for name, parameter in dispatched_model.named_parameters()} == before


@pytest.mark.parametrize(
    "move",
    [
        lambda model: model.to("cpu"),
        lambda model: model.cpu(),
        lambda model: model.cuda(),
        lambda model: model.half(),
        lambda model: model.to(torch.float16),
    ],
    ids=["to_device", "cpu", "cuda", "half", "to_dtype"],
)
def test_every_mover_refuses_an_offloaded_model(
    dispatched_model: SentenceTransformer, move: Callable[[SentenceTransformer], object]
) -> None:
    """``cpu()`` and ``half()`` reach ``nn.Module._apply`` without ever calling ``to``, and ``_apply``
    recurses past accelerate's guard on the backbone, so the guard belongs on ``_apply`` itself.

    accelerate refuses ``to(dtype)`` for the same reason, a cast rewriting the resident weights while
    the offloaded shard keeps the dtype it was saved with. It leaves ``half()`` alone, since it only
    patches ``to`` and ``cuda``, so refusing that one is a deliberate strengthening rather than parity.

    Nothing may be mutated on the way to the refusal.
    """
    before = ({name: p.device for name, p in dispatched_model.named_parameters()}, dispatched_model.dtype)
    device_map = dispatched_model._device_map

    with pytest.raises(RuntimeError, match="offloaded to cpu or disk"):
        move(dispatched_model)

    assert ({name: p.device for name, p in dispatched_model.named_parameters()}, dispatched_model.dtype) == before
    assert dispatched_model._device_map == device_map


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_device_map_aligns_auxiliary_modules_to_backbone() -> None:
    """With a ``device_map`` placing the backbone on a GPU, separately-loaded modules (e.g. Dense,
    which load on CPU) must be moved onto the backbone's device, else the forward pass mismatches."""
    from sentence_transformers.sentence_transformer.modules import Dense, Pooling, Transformer

    model_id = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
    transformer = Transformer(model_id)
    dim = transformer.get_embedding_dimension()
    model = SentenceTransformer(modules=[transformer, Pooling(dim), Dense(dim, 64)], device="cpu")

    with tempfile.TemporaryDirectory() as tmp_dir:
        model.save(tmp_dir)
        reloaded = SentenceTransformer(tmp_dir, model_kwargs={"device_map": {"": 0}})

    for param in reloaded.parameters():
        assert param.device.type == "cuda"
    # A cross-device mismatch would raise here.
    assert reloaded.encode("hello world").shape == (64,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_device_map_ignored_for_prebuilt_modules() -> None:
    """``device_map`` only applies when loading from a name (via ``from_pretrained``). With pre-built
    ``modules`` it is inert, so it must not suppress the usual ``self.to(device)`` and strand the model."""
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

    model_id = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
    transformer = Transformer(model_id)  # loads on CPU
    pooling = Pooling(transformer.get_embedding_dimension())
    # device defaults to the auto-detected GPU. The stray device_map must not prevent the move there.
    model = SentenceTransformer(modules=[transformer, pooling], model_kwargs={"device_map": {"": "cpu"}})
    assert model.device.type == "cuda"


def test_get_max_seq_length(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """get_max_seq_length should return an int for transformer-based models."""
    max_seq = stsb_bert_tiny_model.get_max_seq_length()
    assert isinstance(max_seq, int)
    assert max_seq > 0


def test_can_flatten_inputs_transformer_model(
    stsb_bert_tiny_model: SentenceTransformer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_can_flatten_inputs should delegate to the Transformer module's can_flatten_inputs attribute."""
    from sentence_transformers.base.modules import Transformer

    assert isinstance(stsb_bert_tiny_model[0], Transformer)
    # Force can_flatten_inputs on the Transformer to True and check propagation
    monkeypatch.setattr(stsb_bert_tiny_model[0], "can_flatten_inputs", True)
    assert stsb_bert_tiny_model._can_flatten_inputs() is True
    # Force it to False and check
    monkeypatch.setattr(stsb_bert_tiny_model[0], "can_flatten_inputs", False)
    assert stsb_bert_tiny_model._can_flatten_inputs() is False


def test_can_flatten_inputs_static_model(static_retrieval_mrl_en_v1_model: SentenceTransformer) -> None:
    """A StaticEmbedding model (non-Transformer first module) should not support flattened inputs."""
    from sentence_transformers.base.modules import Transformer

    assert not isinstance(static_retrieval_mrl_en_v1_model[0], Transformer)
    assert static_retrieval_mrl_en_v1_model._can_flatten_inputs() is False


def test_dtype_property(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """dtype should return a torch.dtype for a model with parameters."""
    dtype = stsb_bert_tiny_model.dtype
    assert isinstance(dtype, torch.dtype)


def test_dtype_no_parameters() -> None:
    """dtype should return None for a model with no parameters."""
    model = SentenceTransformer(modules=[torch.nn.Module()])
    assert model.dtype is None


def test_is_singular_input_string(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A string input should be singular."""
    assert stsb_bert_tiny_model.is_singular_input("hello") is True


def test_is_singular_input_list(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A list input should be a batch (not singular)."""
    assert stsb_bert_tiny_model.is_singular_input(["hello", "world"]) is False


def test_is_singular_input_tuple(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A tuple input should be a batch (not singular)."""
    assert stsb_bert_tiny_model.is_singular_input(("hello", "world")) is False


def test_is_singular_input_conversation(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A bare conversation (list of role/content message dicts) is one input, not a batch."""
    conversation = [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "Paris."},
    ]
    assert stsb_bert_tiny_model.is_singular_input(conversation) is True
    assert stsb_bert_tiny_model.is_singular_input([{"role": "user", "content": "hi"}]) is True


def test_is_singular_input_conversation_batch(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A list of conversations is a batch, and non-message dicts do not trigger the conversation rule."""
    conversations = [[{"role": "user", "content": "hi"}], [{"role": "user", "content": "hello"}]]
    assert stsb_bert_tiny_model.is_singular_input(conversations) is False
    assert stsb_bert_tiny_model.is_singular_input([{"role": "user", "content": "hi"}, "plain text"]) is False
    multimodal_batch = [{"text": "a photo"}, {"text": "a dog"}]
    assert stsb_bert_tiny_model.is_singular_input(multimodal_batch) is False


def test_is_singular_input_numpy(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A numeric numpy array should be singular (treated as an audio waveform)."""
    assert stsb_bert_tiny_model.is_singular_input(np.array([1, 2, 3])) is True


def test_is_singular_input_tensor(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A torch tensor should be singular (not a list type)."""
    assert stsb_bert_tiny_model.is_singular_input(torch.tensor([1, 2, 3])) is True


def test_is_singular_input_numpy_1d_strings(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A 1D numpy string array is a batch of texts (e.g. from np.unique), not a single audio input."""
    assert stsb_bert_tiny_model.is_singular_input(np.array(["hello", "world"])) is False
    assert stsb_bert_tiny_model.is_singular_input(np.unique(["a", "b", "a"])) is False


def test_is_singular_input_numpy_2d_strings(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A 2D numpy string array is a batch of text pairs."""
    assert stsb_bert_tiny_model.is_singular_input(np.array([["q1", "d1"], ["q2", "d2"]])) is False


def test_is_singular_input_numpy_bytes(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A numpy byte-string array is not treated as a text batch (downstream modality inference
    does not handle Python ``bytes``), so it falls through to the default singular interpretation."""
    assert stsb_bert_tiny_model.is_singular_input(np.array([b"hello", b"world"])) is True


def test_is_singular_input_numpy_object(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A numpy object array is a batch (no valid single-sample type is an object ndarray)."""
    assert stsb_bert_tiny_model.is_singular_input(np.array(["hello", "world"], dtype=object)) is False


def test_is_singular_input_numpy_0d_string(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A 0-dim numpy string array represents a single text."""
    assert stsb_bert_tiny_model.is_singular_input(np.array("hello")) is True


def test_encode_numpy_1d_string_array(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """Regression test for #3718: encoding a 1D numpy string array should not raise and
    should produce one embedding per element."""
    texts = np.array(["Access Management", "Press Coordination", "Financial Reports"])
    embeddings = stsb_bert_tiny_model.encode(texts, show_progress_bar=False)
    expected = stsb_bert_tiny_model.encode(texts.tolist(), show_progress_bar=False)
    assert embeddings.shape[0] == 3
    assert np.allclose(embeddings, expected)


def test_encode_numpy_2d_string_array(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """Encoding a 2D numpy string array should match encoding the equivalent nested list."""
    pairs = np.array([["what is AI?", "AI is artificial intelligence."], ["what is ML?", "ML is machine learning."]])
    embeddings = stsb_bert_tiny_model.encode(pairs, show_progress_bar=False)
    expected = stsb_bert_tiny_model.encode(pairs.tolist(), show_progress_bar=False)
    assert embeddings.shape[0] == 2
    assert np.allclose(embeddings, expected)


def test_encode_numpy_empty(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """Encoding an empty string ndarray should return an empty result, like ``encode([])``."""
    embeddings = stsb_bert_tiny_model.encode(np.array([], dtype=str), show_progress_bar=False)
    expected = stsb_bert_tiny_model.encode([], show_progress_bar=False)
    assert np.array_equal(embeddings, expected)


@pytest.mark.parametrize(
    "initial_prompts, config_prompts, expected_prompts",
    [
        ({}, {"query": "Search: ", "passage": "Passage: "}, {"query": "Search: ", "passage": "Passage: "}),
        (
            {"query": "My custom: "},
            {"query": "Search: ", "passage": "Passage: "},
            {"query": "My custom: ", "passage": "Passage: "},
        ),
        ({"query": ""}, {"query": "Search: "}, {"query": ""}),
        ({"query": None}, {"query": "Search: "}, {"query": "Search: "}),
    ],
    ids=[
        "saved_prompts_fill_empty_slots",
        "user_prompts_not_overwritten",
        "empty_string_is_intentional",
        "none_placeholder_is_overwritten",
    ],
)
def test_parse_model_config_prompts(
    stsb_bert_tiny_model: SentenceTransformer, initial_prompts, config_prompts, expected_prompts
) -> None:
    stsb_bert_tiny_model.prompts = initial_prompts
    stsb_bert_tiny_model.default_prompt_name = None
    stsb_bert_tiny_model._parse_model_config({"prompts": config_prompts})
    assert stsb_bert_tiny_model.prompts == expected_prompts


@pytest.mark.parametrize(
    "initial_default, config_default, expected_default",
    [
        (None, "query", "query"),
        ("my_prompt", "query", "my_prompt"),
    ],
    ids=["from_config_when_none", "not_overwritten_when_set"],
)
def test_parse_model_config_default_prompt_name(
    stsb_bert_tiny_model: SentenceTransformer, initial_default, config_default, expected_default
) -> None:
    stsb_bert_tiny_model.prompts = {}
    stsb_bert_tiny_model.default_prompt_name = initial_default
    stsb_bert_tiny_model._parse_model_config({"default_prompt_name": config_default})
    assert stsb_bert_tiny_model.default_prompt_name == expected_default


def test_get_model_type_no_config_defaults_to_sentence_transformer(
    stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path
) -> None:
    """When config_sentence_transformers.json is missing, _get_model_type defaults to 'SentenceTransformer'."""
    # Empty directory, no config file
    result = stsb_bert_tiny_model._get_model_type(str(tmp_path), token=None, cache_folder=None, local_files_only=True)
    assert result == "SentenceTransformer"


def test_get_model_type_missing_key_defaults_to_sentence_transformer(
    stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path
) -> None:
    """A config without 'model_type' key should default to 'SentenceTransformer' (backward compat)."""
    config_path = tmp_path / "config_sentence_transformers.json"
    config_path.write_text(json.dumps({"__version__": "1.0.0"}), encoding="utf8")

    result = stsb_bert_tiny_model._get_model_type(str(tmp_path), token=None, cache_folder=None, local_files_only=True)
    assert result == "SentenceTransformer"


def test_get_model_type_reads_model_type(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    """_get_model_type should return the model_type from config when present."""
    config_path = tmp_path / "config_sentence_transformers.json"
    config_path.write_text(json.dumps({"__version__": "1.0.0", "model_type": "SparseEncoder"}), encoding="utf8")

    result = stsb_bert_tiny_model._get_model_type(str(tmp_path), token=None, cache_folder=None, local_files_only=True)
    assert result == "SparseEncoder"


def save_with_model_config(model: SentenceTransformer, path: Path, **config_updates: Any) -> None:
    """Save a model, then update its config_sentence_transformers.json, e.g. to add requirements."""
    model.save_pretrained(str(path))
    config_path = path / "config_sentence_transformers.json"
    config = json.loads(config_path.read_text(encoding="utf8"))
    config.update(config_updates)
    config_path.write_text(json.dumps(config), encoding="utf8")


def test_met_requirements_load_normally(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    save_with_model_config(stsb_bert_tiny_model, tmp_path, requirements={"transformers": ">=1.0"})

    model = SentenceTransformer(str(tmp_path))
    assert len(model) == len(stsb_bert_tiny_model)


def test_unmet_requirements_raise_when_loading(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    save_with_model_config(stsb_bert_tiny_model, tmp_path, requirements={"transformers": ">=999"})

    with pytest.raises(ImportError, match="transformers>=999"):
        SentenceTransformer(str(tmp_path))


class StrictLoadModule(Module):
    """Third-party-style module: load() pins an exact keyword list with no **kwargs catch-all."""

    config_keys: list[str] = ["scale"]

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, features: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
        return features

    def save(self, output_path: str, *args, safe_serialization: bool = True, **kwargs) -> None:
        self.save_config(output_path)

    @classmethod
    def load(
        cls,
        model_name_or_path: str,
        subfolder: str = "",
        token: bool | str | None = None,
        cache_folder: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        model_kwargs: dict | None = None,
        processor_kwargs: dict | None = None,
        config_kwargs: dict | None = None,
        backend: str = "torch",
    ) -> StrictLoadModule:
        config = cls.load_config(
            model_name_or_path,
            subfolder=subfolder,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        return cls(**config)


def test_modules_and_path_combo_warns_and_loads_from_path(caplog) -> None:
    """Passing both ``model_name_or_path`` and ``modules`` silently discarded the modules: now it
    warns, and the checkpoint's own modules win."""
    from sentence_transformers.base.modules import Normalize

    with caplog.at_level(logging.WARNING):
        model = SentenceTransformer("sentence-transformers-testing/stsb-bert-tiny-safetensors", modules=[Normalize()])
    assert any("`modules` argument is ignored" in record.message for record in caplog.records)
    assert len(model) == 2  # the checkpoint's Transformer + Pooling, not the single Normalize


def test_third_party_module_with_strict_load_signature_round_trips(tmp_path: Path) -> None:
    """The loader passes init_defaults to module.load() only when the model provides some: a
    third-party module pinning the exact keyword list without **kwargs must keep loading."""
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

    transformer = Transformer("sentence-transformers-testing/stsb-bert-tiny-safetensors")
    pooling = Pooling(transformer.get_embedding_dimension(), "mean")
    model = SentenceTransformer(modules=[transformer, pooling, StrictLoadModule(scale=2.0)])
    model.save_pretrained(str(tmp_path))

    reloaded = SentenceTransformer(str(tmp_path), trust_remote_code=True)
    strict = reloaded[2]
    assert isinstance(strict, StrictLoadModule)
    assert strict.scale == 2.0
    reloaded.encode(["round trip"])


def test_private_load_with_module_classes_loads_without_trust_remote_code(tmp_path: Path) -> None:
    """A module class outside Sentence Transformers needs ``trust_remote_code=True``, which also permits
    remote code for the backbone. Supplying the class this process already imported loads it without the
    flag. A strict ``load()`` signature must survive that too, so it never sees the extra keyword."""
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
    from sentence_transformers.util import fullname

    transformer = Transformer("sentence-transformers-testing/stsb-bert-tiny-safetensors")
    pooling = Pooling(transformer.get_embedding_dimension(), "mean")
    SentenceTransformer(modules=[transformer, pooling, StrictLoadModule(scale=2.0)]).save_pretrained(str(tmp_path))

    with pytest.raises(ValueError, match="trust_remote_code"):
        SentenceTransformer(str(tmp_path))

    # The mapping exempts only what it names: a ref it does not cover is still refused.
    with pytest.raises(ValueError, match="trust_remote_code"):
        SentenceTransformer._load_with_module_classes(str(tmp_path), {"other.pkg.Thing": StrictLoadModule})

    reloaded = SentenceTransformer._load_with_module_classes(
        str(tmp_path), {fullname(StrictLoadModule): StrictLoadModule}
    )
    assert isinstance(reloaded[2], StrictLoadModule)
    assert reloaded[2].scale == 2.0
    assert reloaded.trust_remote_code is False
    reloaded.encode(["round trip"])


def _save_cpu_dtype_checkpoint(path: Path, dtype: torch.dtype = torch.float16) -> str:
    config = BertConfig(vocab_size=5, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    BertModel(config).to(dtype).save_pretrained(path)
    BertTokenizer(
        vocab={token: i for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])}
    ).save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("model_kwargs", "override_dtype"),
    [
        (None, None),
        ({"dtype": "auto"}, None),
        ({"torch_dtype": "auto"}, None),
        ({"dtype": None}, None),
        ({"device_map": {"": "cpu"}}, None),
        ({"dtype": torch.float16}, torch.float16),
        ({"dtype": "bfloat16"}, torch.bfloat16),
        ({"torch_dtype": torch.float16}, torch.float16),
        ({"torch_dtype": "bfloat16"}, torch.bfloat16),
        ({"dtype": torch.float32}, torch.float32),
        ({"dtype": None, "torch_dtype": torch.float16}, torch.float16),
        ({"dtype": torch.float16, "torch_dtype": "auto"}, torch.float16),
        ({"dtype": "auto", "torch_dtype": torch.float16}, None),
    ],
)
def test_cpu_dtype_warning_from_checkpoint(dtype, model_kwargs, override_dtype, tmp_path: Path, caplog) -> None:
    model_path = _save_cpu_dtype_checkpoint(tmp_path, dtype)

    with caplog.at_level(logging.WARNING, logger="sentence_transformers.base.model"):
        model = SentenceTransformer(model_path, device="cpu", model_kwargs=model_kwargs, local_files_only=True)

    assert model.dtype == (override_dtype or dtype)
    messages = [record.message for record in caplog.records if "This model was loaded in" in record.message]
    if dtype == torch.float32 or override_dtype is not None:
        assert not messages
    else:
        assert len(messages) == 1
        assert f"{dtype} on CPU" in messages[0]
        assert 'model_kwargs={"dtype": torch.float32}' in messages[0]


@pytest.mark.parametrize("model_class", [SentenceTransformer, SparseEncoder, CrossEncoder, MultiVectorEncoder])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cpu_dtype_warning_once(model_class, dtype, tmp_path: Path, caplog) -> None:
    model_path = _save_cpu_dtype_checkpoint(tmp_path, dtype)
    with caplog.at_level(logging.WARNING, logger="sentence_transformers.base.model"):
        for _ in range(2):
            model_class(model_path, device="cpu", local_files_only=True)
    assert sum("This model was loaded in" in record.message for record in caplog.records) == 1


@pytest.mark.parametrize("backend", ["onnx", "openvino"])
def test_cpu_dtype_warning_skips_other_backends(backend, tmp_path: Path, caplog) -> None:
    model_path = _save_cpu_dtype_checkpoint(tmp_path)
    module = BertModel.from_pretrained(model_path, local_files_only=True)
    with patch.object(SentenceTransformer, "_load_modules", return_value=([module], None)):
        SentenceTransformer(model_path, device="cpu", backend=backend)
    assert "This model was loaded in" not in caplog.text


@pytest.mark.parametrize("execution_device", ["cuda:0", "mps"])
def test_cpu_dtype_warning_uses_execution_device(execution_device, tmp_path: Path, caplog) -> None:
    model_path = _save_cpu_dtype_checkpoint(tmp_path)
    module = BertModel.from_pretrained(model_path, local_files_only=True)
    module._hf_hook = SimpleNamespace(execution_device=execution_device)
    with patch.object(SentenceTransformer, "_load_modules", return_value=([module], None)):
        model = SentenceTransformer(model_path)
    assert next(model.parameters()).device.type == "cpu"
    assert model.device == torch.device(execution_device)
    assert "This model was loaded in" not in caplog.text


@pytest.mark.parametrize("dtype_key", ["dtype", "torch_dtype"])
@pytest.mark.parametrize("model_kwargs", [None, {"dtype": "auto"}])
def test_cpu_dtype_warning_respects_config_dtype(dtype_key, model_kwargs, tmp_path: Path, caplog) -> None:
    model_path = _save_cpu_dtype_checkpoint(tmp_path)
    model = SentenceTransformer(
        model_path,
        device="cpu",
        model_kwargs=model_kwargs,
        config_kwargs={dtype_key: torch.bfloat16},
        local_files_only=True,
    )
    assert model.dtype == torch.bfloat16
    assert "This model was loaded in" not in caplog.text


def test_cpu_dtype_warning_skips_prebuilt_modules(tmp_path: Path, caplog) -> None:
    model_path = _save_cpu_dtype_checkpoint(tmp_path)
    module = BertModel.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True)
    model = SentenceTransformer(modules=[module], device="cpu")
    assert model.dtype == torch.bfloat16
    assert "This model was loaded in" not in caplog.text


def test_cpu_dtype_warning_skips_static_checkpoint(tmp_path: Path, caplog, clear_warning_once_cache) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from sentence_transformers.sentence_transformer.modules import StaticEmbedding

    tokenizer = Tokenizer(WordLevel({"hello": 0, "[UNK]": 1}, unk_token="[UNK]"))
    module = StaticEmbedding(tokenizer, embedding_weights=torch.ones(2, 8, dtype=torch.bfloat16))
    SentenceTransformer(modules=[module], device="cpu").save_pretrained(str(tmp_path), create_model_card=False)
    caplog.clear()
    clear_warning_once_cache()

    model = SentenceTransformer(str(tmp_path), device="cpu", local_files_only=True)
    assert model.dtype == torch.bfloat16
    assert "This model was loaded in" not in caplog.text


def test_cpu_dtype_warning_skips_parameterless_model(caplog) -> None:
    SentenceTransformer(modules=[nn.Identity()], device="cpu")
    assert "This model was loaded in" not in caplog.text


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_model_rejects_external_dense_module(tmp_path: Path, absolute: bool, trust_remote_code: bool) -> None:
    outside_model = tmp_path / "outside_model" / "2_Dense"
    outside_model.mkdir(parents=True)
    Dense(4, 2, bias=False, activation_function=nn.Identity()).save(str(outside_model))
    model = tmp_path / "model"
    model.mkdir()
    path = str(outside_model) if absolute else "../outside_model/2_Dense"
    modules = [{"idx": 0, "name": "0", "path": path, "type": "sentence_transformers.models.Dense"}]
    (model / "modules.json").write_text(json.dumps(modules))

    with pytest.raises(ValueError, match="Invalid model path"):
        SentenceTransformer(str(model), trust_remote_code=trust_remote_code, local_files_only=True, device="cpu")


@pytest.mark.parametrize("path", ["", ".", "0_Dense", "nested/0_Dense"])
def test_model_loads_relative_dense_module(tmp_path: Path, path: str) -> None:
    module_path = tmp_path / path
    module_path.mkdir(parents=True, exist_ok=True)
    dense = Dense(4, 2, bias=False, activation_function=nn.Identity())
    dense.save(str(module_path))
    modules = [{"idx": 0, "name": "0", "path": path, "type": "sentence_transformers.models.Dense"}]
    (tmp_path / "modules.json").write_text(json.dumps(modules))

    model = SentenceTransformer(str(tmp_path), local_files_only=True, device="cpu")
    inputs = torch.randn(3, 4)
    actual = model({"sentence_embedding": inputs})["sentence_embedding"]
    torch.testing.assert_close(actual, inputs @ dense.linear.weight.T)


def test_model_validates_all_paths_before_resolving_classes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    modules = [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Normalize"},
        {"idx": 1, "name": "1", "path": "../outside_model", "type": "sentence_transformers.models.Normalize"},
    ]
    (tmp_path / "modules.json").write_text(json.dumps(modules))
    resolve_class = MagicMock(side_effect=AssertionError("Module class resolution must not run"))
    monkeypatch.setattr(BaseModel, "_load_module_class_from_ref", resolve_class)

    with pytest.raises(ValueError, match="Invalid model path"):
        SentenceTransformer(str(tmp_path), local_files_only=True, device="cpu")
    resolve_class.assert_not_called()


@pytest.mark.parametrize("external", [False, True])
def test_legacy_model_module_paths(tmp_path: Path, external: bool) -> None:
    loaded_paths = []

    class LegacyDense(Dense):
        @staticmethod
        def load(input_path):
            loaded_paths.append(Path(input_path))
            return Dense.load(input_path, local_files_only=True)

    model_path = tmp_path / "model"
    model_path.mkdir()
    module_path = tmp_path / "outside_model" if external else model_path / "nested" / "dense"
    module_path.mkdir(parents=True)
    Dense(4, 2).save(str(module_path))
    path = "../outside_model" if external else "nested/dense"
    module_classes = {"test.LegacyDense": LegacyDense}

    modules = [{"idx": 0, "name": "0", "path": path, "type": "test.LegacyDense"}]
    (model_path / "modules.json").write_text(json.dumps(modules))

    def load():
        return SentenceTransformer._load_with_module_classes(
            str(model_path), module_classes=module_classes, local_files_only=True, device="cpu"
        )

    if external:
        with pytest.raises(ValueError, match="Invalid model path"):
            load()
        assert loaded_paths == []
    else:
        load()
        assert loaded_paths == [module_path]
