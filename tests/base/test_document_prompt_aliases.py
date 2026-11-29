"""Offline regression tests using real model construction, loaders and prompt resolution."""

from __future__ import annotations

import copy
import json
import pickle
from unittest.mock import patch

import pytest
import torch

from sentence_transformers import MultiVectorEncoder, SentenceTransformer, SparseEncoder
from sentence_transformers.base.model import _UnsetPrompt
from sentence_transformers.sentence_transformer.modules import BoW

ENCODERS = (SentenceTransformer, SparseEncoder, MultiVectorEncoder)
CASES = [
    ({"passage": "p "}, None, {}, "p "),
    ({"corpus": "c "}, None, {}, "c "),
    ({"passage": "p ", "corpus": "c "}, None, {}, "p "),
    ({"document": "d ", "passage": "p "}, None, {}, "d "),
    ({"document": "", "passage": "p ", "corpus": "c "}, None, {}, ""),
    ({"document": "d "}, None, {"prompt": ""}, ""),
    ({"document": "d "}, None, {"prompt": "", "prompt_name": "document"}, ""),
    ({"query": "q "}, "query", {}, None),
    ({"passage": "", "corpus": "c "}, None, {}, ""),
    ({"passage": "p "}, "document", {}, "p "),
    ({"passage": "p "}, None, {"prompt_name": "document"}, None),
    ({"passage": "p "}, None, {"prompt": "custom "}, "custom "),
]


def make_model(cls, prompts=None, default_prompt_name=None):
    return cls(
        modules=[BoW(["p", "c", "d", "q"])],
        prompts=prompts,
        default_prompt_name=default_prompt_name,
        device="cpu",
    )


def resolved(model, **kwargs):
    def spy(**call):
        assert call["task"] == "document"
        return model._resolve_prompt(call.get("prompt"), call.get("prompt_name"))

    with patch.object(model, "encode", side_effect=spy):
        return model.encode_document(["d"], **kwargs)


@pytest.mark.parametrize("cls", ENCODERS)
@pytest.mark.parametrize("prompts,default,kwargs,expected", CASES)
def test_selection(cls, prompts, default, kwargs, expected):
    actual = resolved(make_model(cls, prompts, default), **kwargs)
    assert (actual or "") == (expected or "")


@pytest.mark.parametrize("cls", ENCODERS)
def test_empty_argument_forwarded_unchanged(cls):
    model = make_model(cls, {"document": "d "})
    with patch.object(model, "encode", return_value=None) as encode:
        model.encode_document(["d"], prompt="")
    assert encode.call_args.kwargs["prompt"] == ""
    assert encode.call_args.kwargs["prompt_name"] is None


@pytest.mark.parametrize("cls", ENCODERS)
@pytest.mark.parametrize("explicit_document", (False, True))
def test_save_load_and_alias_override(cls, explicit_document, tmp_path):
    prompts = {"passage": "p "}
    if explicit_document:
        prompts["document"] = ""
    model = make_model(cls, prompts)
    model.save(str(tmp_path), create_model_card=False)
    loaded = cls(str(tmp_path), local_files_only=True, device="cpu")
    assert (resolved(loaded) or "") == ("" if explicit_document else "p ")
    overridden = cls(str(tmp_path), prompts={"passage": "new "}, local_files_only=True, device="cpu")
    assert (resolved(overridden) or "") == ("" if explicit_document else "new ")


@pytest.mark.parametrize("cls", ENCODERS)
def test_runtime_explicit_empty(cls):
    model = make_model(cls, {"passage": "p "})
    model.prompts["document"] = ""
    assert resolved(model) == ""


def test_real_dense_encoding():
    model = make_model(SentenceTransformer, {"passage": "p "})
    actual = model.encode_document(["d"], convert_to_tensor=True)
    expected = model.encode(["d"], prompt="p ", convert_to_tensor=True)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("cls", ENCODERS)
def test_no_prompts_model_card_and_fallback(cls):
    model = make_model(cls)
    assert model.prompts["document"] == ""
    assert isinstance(model.prompts["document"], _UnsetPrompt)
    assert resolved(model) == ""


@pytest.mark.parametrize("cls", ENCODERS)
def test_old_saved_empty_document_stays_authoritative(cls, tmp_path):
    model = make_model(cls, {"passage": "p "})
    model.save(str(tmp_path), create_model_card=False)
    config_path = next(tmp_path.glob("config_*encoder.json"), None)
    if config_path is None:
        config_path = tmp_path / "config_sentence_transformers.json"
    config = json.loads(config_path.read_text())
    config["prompts"]["document"] = ""
    config_path.write_text(json.dumps(config))
    loaded = cls(str(tmp_path), local_files_only=True, device="cpu")
    assert resolved(loaded) == ""


@pytest.mark.parametrize("cls", ENCODERS)
def test_constructor_empty_document_overrides_saved_nonempty(cls, tmp_path):
    model = make_model(cls, {"document": "d ", "passage": "p "})
    model.save(str(tmp_path), create_model_card=False)
    loaded = cls(str(tmp_path), prompts={"document": ""}, local_files_only=True, device="cpu")
    assert resolved(loaded) == ""


def test_ir_warning_matches_selected_alias():
    from sentence_transformers.multi_vector_encoder.evaluation import MultiVectorInformationRetrievalEvaluator
    from sentence_transformers.sentence_transformer.evaluation.information_retrieval import (
        InformationRetrievalEvaluator,
    )

    evaluator = MultiVectorInformationRetrievalEvaluator(
        queries={"q": "q"}, corpus={"d": "d"}, relevant_docs={"q": {"d"}}, corpus_prompt="custom "
    )
    model = make_model(MultiVectorEncoder, {"passage": "p "})
    with (
        patch.object(InformationRetrievalEvaluator, "__call__", return_value={}),
        patch(
            "sentence_transformers.multi_vector_encoder.evaluation.information_retrieval.logger.warning_once"
        ) as warning,
    ):
        evaluator(model)
        assert "registered 'passage' prompt" in warning.call_args.args[0]
        warning.reset_mock()
        model.prompts["document"] = ""
        evaluator(model)
        warning.assert_not_called()


def saved_prompts(path):
    config_path = next(path.glob("config_*encoder.json"), None) or path / "config_sentence_transformers.json"
    return json.loads(config_path.read_text())["prompts"]


@pytest.mark.parametrize("cls", ENCODERS)
def test_unset_prompt_is_a_plain_string_everywhere(cls):
    model = make_model(cls, {"passage": "p "})
    unset = model.prompts["document"]
    assert type(unset) is _UnsetPrompt
    assert all(isinstance(value, str) for value in model.prompts.values())
    assert model.prompts == {"query": "", "document": "", "passage": "p "}
    assert unset == "" and not unset and unset + "text" == "text"
    assert json.dumps(model.prompts) == '{"query": "", "document": "", "passage": "p "}'
    assert type(copy.deepcopy(unset)) is _UnsetPrompt
    assert type(pickle.loads(pickle.dumps(unset))) is _UnsetPrompt
    assert type(copy.deepcopy(model.prompts)["document"]) is _UnsetPrompt


@pytest.mark.parametrize("cls", ENCODERS)
def test_explicit_empty_document_is_not_the_sentinel(cls, tmp_path):
    model = make_model(cls, {"document": "", "passage": "p "})
    assert type(model.prompts["document"]) is str
    assert resolved(model) == ""
    # Explicit "" is saved, so it stays authoritative after a reload.
    model.save(str(tmp_path), create_model_card=False)
    assert saved_prompts(tmp_path)["document"] == ""
    loaded = cls(str(tmp_path), local_files_only=True, device="cpu")
    assert type(loaded.prompts["document"]) is str
    assert resolved(loaded) == ""
    # Assigning "" at runtime also replaces the sentinel.
    other = make_model(cls, {"passage": "p "})
    assert resolved(other) == "p "
    other.prompts["document"] = ""
    assert type(other.prompts["document"]) is str
    assert resolved(other) == ""


@pytest.mark.parametrize("cls", ENCODERS)
def test_unset_prompts_are_omitted_from_saved_config_and_reinjected(cls, tmp_path):
    model = make_model(cls, {"query": "q ", "passage": "p "})
    model.save(str(tmp_path / "first"), create_model_card=False)
    assert saved_prompts(tmp_path / "first") == {"query": "q ", "passage": "p "}
    loaded = cls(str(tmp_path / "first"), local_files_only=True, device="cpu")
    assert type(loaded.prompts["document"]) is _UnsetPrompt
    assert resolved(loaded) == "p "
    loaded.save(str(tmp_path / "second"), create_model_card=False)
    assert saved_prompts(tmp_path / "second") == saved_prompts(tmp_path / "first")


@pytest.mark.parametrize("cls", ENCODERS)
def test_constructor_none_document_is_unset(cls, tmp_path):
    model = make_model(cls, {"document": None, "passage": "p "})
    assert type(model.prompts["document"]) is _UnsetPrompt
    assert resolved(model) == "p "
    # A None passed to the constructor still lets a saved prompt fill it.
    make_model(cls, {"document": "saved ", "passage": "p "}).save(str(tmp_path), create_model_card=False)
    loaded = cls(str(tmp_path), prompts={"document": None}, local_files_only=True, device="cpu")
    assert loaded.prompts["document"] == "saved "
    assert resolved(loaded) == "saved "


@pytest.mark.parametrize("cls", ENCODERS)
def test_custom_default_prompts_without_document_key(cls):
    class Custom(cls):
        _default_prompts = {"query": None}

    model = Custom(modules=[BoW(["p", "q"])], prompts={"passage": "p "}, device="cpu")
    assert "document" not in model.prompts
    assert resolved(model) == "p "
    assert saved_prompts_of(model) == {"passage": "p "}


def saved_prompts_of(model):
    return model._get_model_config()["prompts"]


@pytest.mark.parametrize("cls", ENCODERS)
def test_model_card_with_unset_prompt(cls):
    for prompts, expected in (({}, False), ({"passage": "p "}, True)):
        model = make_model(cls, prompts)
        model.model_card_data.ir_model = None
        model.model_card_data.register_model(model)
        if cls is not MultiVectorEncoder:  # MultiVectorEncoder marks itself as an IR model regardless of prompts
            assert bool(model.model_card_data.ir_model) is expected


def test_mine_hard_negatives_with_unset_document_prompt():
    from datasets import Dataset

    from sentence_transformers.util import mine_hard_negatives

    dataset = Dataset.from_dict({"query": ["p c", "d q", "p d", "c q"], "answer": ["p", "d", "c", "q"]})

    def prompts_seen(model, **kwargs):
        calls = []
        original = model.preprocess

        def spy(*args, **kw):
            calls.append((kw.get("task"), kw.get("prompt")))
            return original(*args, **kw)

        with patch.object(model, "preprocess", side_effect=spy):
            mine_hard_negatives(
                dataset, model, range_max=3, num_negatives=1, batch_size=4, use_faiss=False, verbose=False, **kwargs
            )
        return set(calls)

    # Nothing configured for documents: the default "query" prompt must not leak onto the corpus.
    model = make_model(SentenceTransformer, {"query": "q: "}, default_prompt_name="query")
    assert prompts_seen(model) == {("query", "q: "), ("document", "")}
    # A configured "passage" prompt is now used for the corpus, and an explicit corpus_prompt="" still wins.
    model = make_model(SentenceTransformer, {"query": "q: ", "passage": "p: "})
    assert prompts_seen(model) == {("query", "q: "), ("document", "p: ")}
    assert prompts_seen(model, corpus_prompt="") == {("query", "q: "), ("document", "")}
