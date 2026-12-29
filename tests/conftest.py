from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from copy import deepcopy
from functools import cache
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from filelock import FileLock
from huggingface_hub import snapshot_download
from huggingface_hub.utils import validate_repo_id
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from sentence_transformers import CrossEncoder, MultiVectorEncoder, SentenceTransformer, SparseEncoder
from sentence_transformers.sentence_transformer.modules import (
    Pooling,
    StaticEmbedding,
    Transformer,
    WordEmbeddings,
)
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer
from sentence_transformers.sparse_encoder.modules import SparseStaticEmbedding
from sentence_transformers.util import is_datasets_available

if is_datasets_available():
    from datasets import DatasetDict, load_dataset


@pytest.fixture(scope="session", autouse=os.environ.get("RUNNER_OS") == "macOS")
def macos_ci_device():
    # Keep general tests on CPU while allowing tests that explicitly request MPS.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("sentence_transformers.base.model.get_device_name", lambda: "cpu")
        monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
        monkeypatch.setattr("transformers.training_args.is_torch_mps_available", lambda: False)
        yield


def _clear_warning_once_cache() -> None:
    # Nothing to clear when warning_once is not the lru_cache-wrapped transformers version, as then
    # it does not suppress repeats in the first place.
    cache_clear = getattr(getattr(logging.Logger, "warning_once", None), "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


@pytest.fixture(autouse=True)
def clear_warning_once_cache():
    """transformers caches ``warning_once`` globally, so without this a warning emitted by one test
    silences it in every later test. Request the fixture by name to clear the cache again part-way
    through a test.
    """
    _clear_warning_once_cache()
    return _clear_warning_once_cache


def _fake_model_info(model_id: str) -> SimpleNamespace:
    validate_repo_id(model_id)
    if os.path.exists(model_id):
        raise ValueError(f"{model_id!r} is a local path, not a Hub model ID")
    return SimpleNamespace(id=model_id, sha="0123456789abcdef0123456789abcdef01234567")


def _fake_dataset_info(dataset_id: str) -> SimpleNamespace:
    validate_repo_id(dataset_id)
    if os.path.exists(dataset_id):
        raise ValueError(f"{dataset_id!r} is a local path, not a Hub dataset ID")
    return SimpleNamespace(id=dataset_id, cardData=None)


@pytest.fixture(scope="session", autouse=True)
def mock_hub_info():
    """Mock the Hub requests checking whether base models and datasets exist, e.g. to dodge rate limits in CI."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("sentence_transformers.base.model_card.get_model_info", _fake_model_info)
        monkeypatch.setattr("sentence_transformers.base.model_card.get_dataset_info", _fake_dataset_info)
        yield


@pytest.fixture(scope="session", autouse=True)
def cache_hub_revision_resolution(pytestconfig: pytest.Config, tmp_path_factory: pytest.TempPathFactory):
    """Resolve each Hub revision once per test run, including across local xdist workers."""
    from sentence_transformers.util import file_io

    resolve_revision = file_io._hub_resolve_revision
    if resolve_revision is None:
        yield
        return

    from huggingface_hub import ResolvedRevision

    shared_dir = None
    if hasattr(pytestconfig, "workerinput"):
        shared_dir = tmp_path_factory.getbasetemp().parent / "hub-revisions"
        shared_dir.mkdir(exist_ok=True)

    @cache
    def resolve_once(repo_id, repo_type, revision, token):
        if shared_dir is None:
            return resolve_revision(repo_id, repo_type=repo_type, revision=revision, token=token)

        key = json.dumps((repo_id, repo_type, revision, token)).encode()
        path = shared_dir / hashlib.sha256(key).hexdigest()
        if not path.exists():
            with FileLock(path.with_suffix(".lock")):
                if not path.exists():
                    result = resolve_revision(repo_id, repo_type=repo_type, revision=revision, token=token)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(result.resolved)
                    tmp.replace(path)
                    return result
        sha = path.read_text()
        try:
            return ResolvedRevision(sha, initial=revision, repo_id=repo_id, repo_type=repo_type)
        except TypeError:
            # Older Hub versions do not track the repo on ResolvedRevision.
            return ResolvedRevision(sha, initial=revision)

    def cached_resolve_revision(
        repo_id,
        *,
        repo_type=None,
        revision=None,
        cache_dir=None,
        local_files_only=False,
        token=None,
    ):
        if cache_dir is not None or local_files_only or hasattr(revision, "resolved"):
            return resolve_revision(
                repo_id,
                repo_type=repo_type,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
            )

        return resolve_once(repo_id, repo_type, revision, token)

    file_io._hub_resolve_revision = cached_resolve_revision
    try:
        yield
    finally:
        file_io._hub_resolve_revision = resolve_revision


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # Neuron workers need free cores before other tests initialize the parent runtime.
    neuron_pool_test = (
        "tests/sentence_transformer/test_multi_process.py::test_multi_process_encode_same_as_standard_encode[neuron]"
    )
    items.sort(key=lambda item: item.nodeid != neuron_pool_test)


@pytest.fixture(params=["cpu", "cuda", "neuron"])
def inference_device(request: pytest.FixtureRequest) -> str:
    """Run each dependent test once per listed device, skipping unavailable accelerators."""
    device = request.param
    if device != "cpu" and not (hasattr(torch, device) and getattr(torch, device).is_available()):
        pytest.skip(f"{device} is not available")
    return device


# Sentence Transformers
STSB_BERT_TINY = "sentence-transformers-testing/stsb-bert-tiny-safetensors"


@pytest.fixture(scope="session")
def stsb_bert_tiny_path() -> str:
    return snapshot_download(STSB_BERT_TINY, ignore_patterns="*.bin")


@pytest.fixture(scope="session")
def _stsb_bert_tiny_model(stsb_bert_tiny_path: str) -> SentenceTransformer:
    # DenoisingAutoEncoderLoss reloads the tokenizer and decoder from the encoder's path.
    model = SentenceTransformer(stsb_bert_tiny_path)
    model.model_card_data.set_base_model(STSB_BERT_TINY, revision=os.path.basename(stsb_bert_tiny_path))
    model.model_card_data.generate_widget_examples = False  # Disable widget examples generation for testing
    return model


@pytest.fixture()
def stsb_bert_tiny_model(_stsb_bert_tiny_model: SentenceTransformer) -> SentenceTransformer:
    return deepcopy(_stsb_bert_tiny_model)


@pytest.fixture(scope="session")
def _word_embeddings_model() -> SentenceTransformer:
    # The pretrained word embedding models on the Hub are hundreds of megabytes and no test depends on
    # their actual vectors, so this stand-in is built locally instead.
    vocab = ["hello", "world", "sentence", "transformers", "embedding", "model", "text", "vector"]
    generator = torch.Generator().manual_seed(12)
    word_embeddings = WordEmbeddings(
        tokenizer=WhitespaceTokenizer(vocab=vocab),
        embedding_weights=torch.rand(len(vocab), 300, generator=generator),
    )
    model = SentenceTransformer(modules=[word_embeddings, Pooling(300, "mean")])
    model.model_card_data.generate_widget_examples = False  # Disable widget examples generation for testing
    return model


@pytest.fixture()
def word_embeddings_model(_word_embeddings_model: SentenceTransformer) -> SentenceTransformer:
    return deepcopy(_word_embeddings_model)


@pytest.fixture(scope="session")
def _static_retrieval_mrl_en_v1_model() -> SentenceTransformer:
    model_id = "sentence-transformers/static-retrieval-mrl-en-v1"
    return SentenceTransformer(model_id)


@pytest.fixture()
def static_retrieval_mrl_en_v1_model(_static_retrieval_mrl_en_v1_model: SentenceTransformer) -> SentenceTransformer:
    return deepcopy(_static_retrieval_mrl_en_v1_model)


@pytest.fixture()
def clip_vit_b_32_model() -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/clip-ViT-B-32")


@pytest.fixture(scope="session")
def _distilbert_base_uncased_model() -> SentenceTransformer:
    model_id = "distilbert/distilbert-base-uncased"
    word_embedding_model = Transformer(model_id)
    pooling_model = Pooling(word_embedding_model.get_embedding_dimension())
    model = SentenceTransformer(modules=[word_embedding_model, pooling_model])
    if not model.model_card_data.base_model:
        model.model_card_data.base_model = model_id
    return model


@pytest.fixture()
def distilbert_base_uncased_model(_distilbert_base_uncased_model: SentenceTransformer) -> SentenceTransformer:
    return deepcopy(_distilbert_base_uncased_model)


# Cross Encoders
@pytest.fixture(scope="session")
def _reranker_bert_tiny_model() -> CrossEncoder:
    model_id = "cross-encoder-testing/reranker-bert-tiny-gooaq-bce"
    model = CrossEncoder(model_id)
    model.model_card_data.generate_widget_examples = False  # Disable widget examples generation for testing
    return model


@pytest.fixture()
def reranker_bert_tiny_model(_reranker_bert_tiny_model) -> CrossEncoder:
    return deepcopy(_reranker_bert_tiny_model)


# Sparse Encoders
@pytest.fixture(scope="session")
def _splade_bert_tiny_model() -> SparseEncoder:
    model_id = "sparse-encoder-testing/splade-bert-tiny-nq"
    model = SparseEncoder(model_id)
    model.model_card_data.generate_widget_examples = False  # Disable widget examples generation for testing
    return model


@pytest.fixture()
def splade_bert_tiny_model(_splade_bert_tiny_model: SparseEncoder) -> SparseEncoder:
    return deepcopy(_splade_bert_tiny_model)


# Multi Vector Encoders
@pytest.fixture(scope="session")
def _mve_bert_tiny_model() -> MultiVectorEncoder:
    model_id = "multi-vector-encoder-testing/bert-tiny-multi-vector"
    model = MultiVectorEncoder(model_id)
    model.model_card_data.generate_widget_examples = False  # Disable widget examples generation for testing
    return model


@pytest.fixture()
def mve_bert_tiny_model(_mve_bert_tiny_model: MultiVectorEncoder) -> MultiVectorEncoder:
    return deepcopy(_mve_bert_tiny_model)


@pytest.fixture(scope="session")
def _inference_free_splade_bert_tiny_model() -> SparseEncoder:
    model_id = "sparse-encoder-testing/inference-free-splade-bert-tiny-nq"
    model = SparseEncoder(model_id)
    model.model_card_data.generate_widget_examples = False  # Disable widget examples generation for testing
    return model


@pytest.fixture()
def inference_free_splade_bert_tiny_model(_inference_free_splade_bert_tiny_model: SparseEncoder) -> SparseEncoder:
    return deepcopy(_inference_free_splade_bert_tiny_model)


@pytest.fixture(scope="session")
def _csr_bert_tiny_model() -> SparseEncoder:
    model = SparseEncoder(STSB_BERT_TINY)
    model[-1].k = 16
    model[-1].k_aux = 32
    model.model_card_data.generate_widget_examples = False  # Disable widget examples generation for testing
    return model


@pytest.fixture()
def csr_bert_tiny_model(_csr_bert_tiny_model: SparseEncoder) -> SparseEncoder:
    return deepcopy(_csr_bert_tiny_model)


# Tokenization & Datasets
@pytest.fixture(scope="session")
def _tokenizer() -> Tokenizer:
    return Tokenizer.from_pretrained("google-bert/bert-base-uncased")


@pytest.fixture()
def tokenizer(_tokenizer: Tokenizer) -> Tokenizer:
    return deepcopy(_tokenizer)


@pytest.fixture
def embedding_weights():
    return np.random.rand(30522, 768).astype(np.float32)


@pytest.fixture
def static_embedding(tokenizer: Tokenizer, embedding_weights) -> StaticEmbedding:
    return StaticEmbedding(tokenizer, embedding_weights=embedding_weights)


@pytest.fixture
def static_embedding_model(static_embedding: StaticEmbedding) -> SentenceTransformer:
    model = SentenceTransformer(modules=[static_embedding])
    model.model_card_data.generate_widget_examples = False
    return model


@pytest.fixture
def sparse_static_embedding_model(tokenizer: Tokenizer) -> SparseEncoder:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=512
    )
    model = SparseEncoder(modules=[SparseStaticEmbedding(tokenizer)])
    model.model_card_data.generate_widget_examples = False
    return model


@pytest.fixture(scope="session")
def stsb_dataset_dict(pytestconfig: pytest.Config, tmp_path_factory: pytest.TempPathFactory) -> DatasetDict:
    if not hasattr(pytestconfig, "workerinput"):
        return load_dataset("sentence-transformers/stsb")

    path = tmp_path_factory.getbasetemp().parent / "stsb"
    if not path.exists():
        with FileLock(path.with_suffix(".lock")):
            if not path.exists():
                dataset = load_dataset("sentence-transformers/stsb")
                tmp = tmp_path_factory.mktemp("stsb")
                dataset.save_to_disk(str(tmp))
                tmp.rename(path)
    return DatasetDict.load_from_disk(str(path))


@pytest.fixture()
def cache_dir():
    """
    In the CI environment, we use a temporary directory as `cache_dir`
    to avoid keeping the downloaded models on disk after the test.
    """
    if os.environ.get("CI", None):
        # Note: `ignore_cleanup_errors=True` is used to avoid NotADirectoryError in Windows on GitHub Actions.
        # See https://github.com/python/cpython/issues/107408, https://www.scivision.dev/python-tempfile-permission-error-windows/
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            yield tmp_dir
    else:
        yield None


@pytest.fixture
def nano_datasets(monkeypatch):
    from datasets import Dataset

    splits = ["first_task", "second_task"]
    subsets = {
        "corpus": Dataset.from_list(
            [
                {"_id": "d0", "text": "Paris is the capital of France."},
                {"_id": "d1", "text": "Berlin is the capital of Germany."},
            ]
        ),
        "queries": Dataset.from_list([{"_id": "q0", "text": "What is the capital of France?"}]),
        "bm25": Dataset.from_list([{"query-id": "q0", "corpus-ids": ["d1", "d0"]}]),
        "hybrid": Dataset.from_list([{"query-id": "q0", "corpus-ids": ["d0", "d1"]}]),
    }

    def load(dataset_id, subset, split):
        if subset == "qrels":
            relevant = "d1" if split == "second_task" else "d0"
            return Dataset.from_list([{"query-id": "q0", "corpus-id": relevant}])
        return subsets[subset]

    load_mock = Mock(side_effect=load)
    discover_mock = Mock(return_value=splits)
    monkeypatch.setattr("datasets.load_dataset", load_mock)
    monkeypatch.setattr("datasets.get_dataset_split_names", discover_mock)
    return SimpleNamespace(
        dataset_id="test-org/custom-nano", splits=splits, subsets=subsets, load=load_mock, discover=discover_mock
    )
