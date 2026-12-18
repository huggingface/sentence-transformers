from __future__ import annotations

import inspect
import pickle
from copy import deepcopy
from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import BertConfig, BertForSequenceClassification, BertModel, KernelConfig, PreTrainedModel

from sentence_transformers import CrossEncoder, MultiVectorEncoder, SentenceTransformer, SparseEncoder
from sentence_transformers.base.modules import Router
from sentence_transformers.multi_vector_encoder.losses import (
    CachedMultiVectorMultipleNegativesRankingLoss,
    MultiVectorDistillKLDivLoss,
    MultiVectorMarginMSELoss,
    MultiVectorMultipleNegativesRankingLoss,
    MultiVectorTokenPoolingLoss,
)
from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling
from sentence_transformers.multi_vector_encoder.scoring import (
    colbert_kd_scores,
    colbert_scores,
    colbert_scores_pairwise,
    mean_colbert_kd_scores,
    mean_colbert_scores,
    mean_colbert_scores_pairwise,
)
from sentence_transformers.multi_vector_encoder.scoring.colbert import (
    _colbert_kd_scores,
    _colbert_scores,
    _colbert_scores_pairwise,
    _MaxSimScorer,
)
from sentence_transformers.sentence_transformer.modules import Dense, Normalize
from sentence_transformers.util import maxsim, maxsim_pairwise
from sentence_transformers.util.file_io import httpx
from sentence_transformers.util.similarity import _maxsim_score_documents, _maxsim_score_pairs

kernels = pytest.importorskip("kernels", minversion="0.17.2")
kernel_layer = import_module(kernels.LayerRepository.__module__)
supports_dynamic_mapping = "device" in inspect.signature(KernelConfig.create_compatible_mapping).parameters
EXPECTED_TRUSTED_KERNEL_REPOS = [
    "sentence-transformers/late-interaction-kernels",
    "sentence-transformers/ward-clustering",
]


class ScaledMaxSim(nn.Module):
    can_torch_compile = True

    def forward(self, a, b, a_mask, b_mask):
        return 2 * _maxsim_score_documents(a, b, a_mask, b_mask)


class ScaledMaxSimPairwise(nn.Module):
    can_torch_compile = True

    def forward(self, a, b, a_mask, b_mask):
        return 2 * _maxsim_score_pairs(a, b, a_mask, b_mask)


class InferenceMaxSim(nn.Module):
    has_backward = False

    def forward(self, a, b, a_mask, b_mask):
        assert not self.training
        return 3 * _maxsim_score_documents(a, b, a_mask, b_mask)


class ReferenceGelu(nn.Module):
    can_torch_compile = True

    def forward(self, hidden_states):
        return torch.nn.functional.gelu(hidden_states)


class SingletonWard(nn.Module):
    def forward(self, distances, lengths, cluster_counts):
        return torch.zeros_like(distances[..., 0], dtype=torch.int64), (lengths > 0).long()


class InferenceWard(SingletonWard):
    has_backward = False


@pytest.fixture
def loader(monkeypatch):
    calls = []
    module = SimpleNamespace(
        layers=SimpleNamespace(
            ScaledMaxSim=ScaledMaxSim,
            ScaledMaxSimPairwise=ScaledMaxSimPairwise,
            InferenceMaxSim=InferenceMaxSim,
            SingletonWard=SingletonWard,
            InferenceWard=InferenceWard,
            MaxSim=ScaledMaxSim,
            MaxSimPairwise=ScaledMaxSimPairwise,
            WardClustering=SingletonWard,
            Gelu=ReferenceGelu,
        )
    )
    monkeypatch.setattr(kernel_layer, "get_kernel", lambda *args, **kwargs: calls.append((args, kwargs)) or module)
    if hasattr(kernels.LayerRepository, "_resolve_revision"):
        monkeypatch.setattr(
            kernels.LayerRepository, "_resolve_revision", lambda self: self._revision or f"v{self._version}"
        )
    monkeypatch.setattr(kernel_layer, "_CACHED_LAYER", {})
    return calls


def config(repo="test/kernel", **mapping):
    # Transformers skips repository strings on CPU. Supply ready-to-use providers for the CPU tests.
    return KernelConfig(
        {
            key: dict.fromkeys(("cpu", "cuda"), kernels.LayerRepository(repo, layer_name=value, version=1))
            for key, value in mapping.items()
        },
        inherit_mapping=False,
    )


def scorer():
    return _MaxSimScorer(scorer_config())


def scorer_config():
    return config(STMaxSim="ScaledMaxSim", STMaxSimPairwise="ScaledMaxSimPairwise")


@pytest.fixture
def embeddings():
    torch.manual_seed(17)
    return torch.randn(3, 4, 8), torch.randn(3, 6, 8)


@pytest.fixture(scope="module")
def transformers_kernel_default():
    return BertModel.from_pretrained("sentence-transformers-testing/stsb-bert-tiny-safetensors").use_kernels


@pytest.mark.parametrize("normalize", [False, True])
def test_maxsim_isolation_masks_and_chunking(loader, embeddings, normalize):
    a, b = embeddings
    a_mask = torch.tensor([[1, 0, 1, 1]]).expand(3, -1)
    b_mask = torch.tensor([[0, 1, 1, 0, 1, 0]]).expand(3, -1)
    selected = scorer()
    selected.length_normalize = normalize
    reference = maxsim(a, b, a_mask, b_mask, length_normalize=normalize)
    torch.testing.assert_close(selected(a, b, a_mask, b_mask, chunk_elements=1), 2 * reference)
    torch.testing.assert_close(_MaxSimScorer()(a, b, a_mask, b_mask, length_normalize=normalize), reference)
    reference_pairs = maxsim_pairwise(a, b, a_mask, b_mask, length_normalize=normalize)
    torch.testing.assert_close(selected.pairwise(a, b, a_mask, b_mask, chunk_elements=1), 2 * reference_pairs)
    assert len(loader) == 2


def test_maxsim_ragged_and_empty_inputs(loader, embeddings):
    a, b = embeddings
    a, b = [a[0, :1], a[1]], [b[0, :2], b[1], b[2, :0]]
    selected = scorer()
    torch.testing.assert_close(selected(a, b, chunk_elements=1), 2 * maxsim(a, b))
    torch.testing.assert_close(selected([], b), maxsim([], b))
    torch.testing.assert_close(selected.pairwise([], []), maxsim_pairwise([], []))


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("pairwise", [False, True])
def test_maxsim_provider_receives_matching_dtypes_and_boolean_masks(loader, monkeypatch, embeddings, padded, pairwise):
    operation = ScaledMaxSimPairwise if pairwise else ScaledMaxSim
    reference = _maxsim_score_pairs if pairwise else _maxsim_score_documents

    def forward(self, a, b, a_mask, b_mask):
        assert a.dtype == b.dtype == torch.float32
        assert a_mask.dtype == b_mask.dtype == torch.bool
        return 2 * reference(a, b, a_mask, b_mask)

    monkeypatch.setattr(operation, "forward", forward)
    a, b = embeddings
    a = a.bfloat16()
    if not padded:
        a, b = [a[0, :1], a[1]], [b[0, :2], b[1]]
    selected = scorer()
    score = selected.pairwise if pairwise else selected
    expected = maxsim_pairwise if pairwise else maxsim
    torch.testing.assert_close(score(a, b), 2 * expected(a, b))
    assert loader


@pytest.mark.parametrize("preferences", [None, KernelConfig(), KernelConfig(inherit_mapping=False)])
def test_model_keeps_reference_scoring_without_matching_kernels(loader, embeddings, preferences):
    model = MultiVectorEncoder(modules=[Normalize()], device="cpu", kernel_config=preferences)
    torch.testing.assert_close(model.similarity(*embeddings), maxsim(*embeddings))
    torch.testing.assert_close(model.similarity_pairwise(*embeddings), maxsim_pairwise(*embeddings))
    assert not loader


def test_model_kernel_config_is_copied_and_local(loader, embeddings):
    preferences = scorer_config()
    configured = MultiVectorEncoder(modules=[Normalize()], device="cpu", kernel_config=preferences)
    preferences.kernel_mapping.clear()
    reference = MultiVectorEncoder(modules=[Normalize()], device="cpu")
    torch.testing.assert_close(configured.similarity(*embeddings), 2 * maxsim(*embeddings))
    torch.testing.assert_close(reference.similarity(*embeddings), maxsim(*embeddings))


def test_model_rejects_invalid_kernel_config():
    with pytest.raises(TypeError, match="kernel_config must be a transformers.KernelConfig"):
        MultiVectorEncoder(modules=[Normalize()], device="cpu", kernel_config={})


def test_model_binding_and_reference_checkpoint(loader, embeddings, tmp_path):
    module = Dense(8, 8, module_input_name="token_embeddings")
    parameters = dict(module.named_parameters())
    model = MultiVectorEncoder(
        modules=[module], device="cpu", similarity_fn_name="meanmaxsim", kernel_config=scorer_config()
    )
    assert not loader
    a, b = embeddings
    torch.testing.assert_close(model.similarity(a, b), 2 * maxsim(a, b) / a.shape[1])
    torch.testing.assert_close(model.similarity_pairwise(a, b), 2 * maxsim_pairwise(a, b) / a.shape[1])
    assert len(model) == 1
    assert list(model.state_dict()) == [f"0.{name}" for name in module.state_dict()]
    assert all(parameter is dict(model.named_parameters())[f"0.{name}"] for name, parameter in parameters.items())
    assert not hasattr(model, "_kernel_scope")
    assert not hasattr(model, "set_kernel_config")
    model.save_pretrained(str(tmp_path), create_model_card=False)
    restored = MultiVectorEncoder(str(tmp_path), device="cpu")
    torch.testing.assert_close(restored.similarity(a, b), maxsim(a, b) / a.shape[1])
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    configured = MultiVectorEncoder(str(tmp_path), device="cpu", kernel_config=scorer_config())
    torch.testing.assert_close(configured.similarity(a, b), 2 * maxsim(a, b) / a.shape[1])
    model.similarity_fn_name = "maxsim"
    torch.testing.assert_close(model.similarity(a, b), 2 * maxsim(a, b))


def test_changing_similarity_keeps_kernel_provider_and_cache(loader, embeddings):
    model = MultiVectorEncoder(modules=[Normalize()], device="cpu", kernel_config=scorer_config())
    a, b = embeddings
    a_mask, b_mask = torch.ones(a.shape[:2], dtype=torch.bool), torch.ones(b.shape[:2], dtype=torch.bool)
    a_mask[0, -1] = False
    b_mask[1, :2] = False
    scorer = model._similarity
    model.similarity(a, b, a_mask=a_mask, b_mask=b_mask)
    operations = dict(scorer._operations)

    for name in ("maxsim", "meanmaxsim", "meanmaxsim", "maxsim", None):
        model.similarity_fn_name = name
        normalize = name == "meanmaxsim"
        expected = maxsim(a, b, a_mask, b_mask, length_normalize=normalize)
        expected_pairs = maxsim_pairwise(a, b, a_mask, b_mask, length_normalize=normalize)
        torch.testing.assert_close(model.similarity(a, b, a_mask=a_mask, b_mask=b_mask), 2 * expected)
        torch.testing.assert_close(model.similarity_pairwise(a, b, a_mask=a_mask, b_mask=b_mask), 2 * expected_pairs)
        assert model._similarity is scorer
        assert model._similarity_pairwise.__self__ is scorer
        assert all(scorer._operations[key] is value for key, value in operations.items())
    assert len(loader) == 2


@pytest.mark.parametrize("round_trip", [deepcopy, lambda value: pickle.loads(pickle.dumps(value))])
def test_scorer_and_bound_model_round_trip(loader, embeddings, round_trip):
    selected = scorer()
    selected(*embeddings)
    torch.testing.assert_close(round_trip(selected)(*embeddings), 2 * maxsim(*embeddings))
    model = MultiVectorEncoder(modules=[Normalize()], device="cpu", kernel_config=scorer_config())
    restored = round_trip(model)
    torch.testing.assert_close(restored.similarity(*embeddings), 2 * maxsim(*embeddings))
    torch.testing.assert_close(restored.similarity_pairwise(*embeddings), 2 * maxsim_pairwise(*embeddings))


@pytest.mark.parametrize(
    "loss_class,reference_scorer",
    [
        (MultiVectorMultipleNegativesRankingLoss, colbert_scores),
        (CachedMultiVectorMultipleNegativesRankingLoss, colbert_scores),
        (MultiVectorDistillKLDivLoss, colbert_kd_scores),
        (MultiVectorMarginMSELoss, colbert_scores_pairwise),
    ],
)
@pytest.mark.parametrize("normalize", [False, True])
def test_losses_follow_model_scoring_and_allow_overrides(loader, embeddings, loss_class, reference_scorer, normalize):
    a, b = embeddings
    model = MultiVectorEncoder(
        modules=[Normalize()],
        device="cpu",
        similarity_fn_name="meanmaxsim" if normalize else "maxsim",
        kernel_config=scorer_config(),
    )
    features = [
        {"token_embeddings": value, "attention_mask": torch.ones(value.shape[:2], dtype=torch.bool)}
        for value in (a, b, b.flip(0))
    ]
    features[0]["attention_mask"][:, -1] = False
    features[1]["attention_mask"][:, :2] = False
    labels = torch.tensor([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
    if loss_class is MultiVectorMarginMSELoss:
        labels = labels[:, 0] - labels[:, 1]

    loss = loss_class(model)
    reference = loss_class(model, similarity_fct=partial(reference_scorer, length_normalize=normalize))
    before = reference(deepcopy(features), labels).detach()
    assert loss.get_config_dict()["similarity_fct"] is None

    def expected_scoring(*args, **kwargs):
        return 2 * reference_scorer(*args, **kwargs, length_normalize=normalize)

    expected = loss_class(model, similarity_fct=expected_scoring)(deepcopy(features), labels)
    torch.testing.assert_close(loss(deepcopy(features), labels), expected)
    torch.testing.assert_close(reference(deepcopy(features), labels), before)
    assert not torch.isclose(before, expected)

    model.similarity_fn_name = "maxsim"
    summed = loss_class(model, similarity_fct=lambda *args, **kwargs: 2 * reference_scorer(*args, **kwargs))(
        deepcopy(features), labels
    )
    torch.testing.assert_close(loss(deepcopy(features), labels), summed)


@pytest.mark.parametrize(
    "loss_class,reference_scorer",
    [
        (MultiVectorMultipleNegativesRankingLoss, colbert_scores),
        (CachedMultiVectorMultipleNegativesRankingLoss, colbert_scores),
        (MultiVectorDistillKLDivLoss, colbert_kd_scores),
        (MultiVectorMarginMSELoss, colbert_scores_pairwise),
    ],
)
def test_loss_gradients_and_cached_replay(loader, embeddings, loss_class, reference_scorer):
    model = MultiVectorEncoder(
        modules=[Dense(8, 8, module_input_name="token_embeddings")], device="cpu", kernel_config=scorer_config()
    )
    reference = deepcopy(model)
    features = [
        {"token_embeddings": value, "attention_mask": torch.ones(value.shape[:2], dtype=torch.bool)}
        for value in (*embeddings, embeddings[1].flip(0))
    ]
    labels = torch.tensor([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
    if loss_class is MultiVectorMarginMSELoss:
        labels = labels[:, 0] - labels[:, 1]

    def expected_scoring(*args, **kwargs):
        return 2 * reference_scorer(*args, **kwargs)

    reference_loss_class = (
        MultiVectorMultipleNegativesRankingLoss
        if loss_class is CachedMultiVectorMultipleNegativesRankingLoss
        else loss_class
    )
    expected = reference_loss_class(reference, similarity_fct=expected_scoring)(features, labels)
    loss = loss_class(model, mini_batch_size=2)
    actual = loss(features, labels)
    torch.testing.assert_close(actual, expected)
    expected.backward()
    actual.backward()
    for parameter, reference_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, reference_parameter.grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    optimizer.step()


@pytest.mark.parametrize(
    "adapter,mean_adapter,layout_adapter,pairwise",
    [
        (colbert_scores, mean_colbert_scores, _colbert_scores, False),
        (colbert_kd_scores, mean_colbert_kd_scores, _colbert_kd_scores, True),
        (colbert_scores_pairwise, mean_colbert_scores_pairwise, _colbert_scores_pairwise, True),
    ],
)
def test_shared_colbert_adapters_keep_masks_grouping_and_normalization(
    loader, embeddings, adapter, mean_adapter, layout_adapter, pairwise
):
    queries, documents = embeddings
    queries_mask = torch.tensor([[1, 0, 1, 1]]).expand(3, -1)
    documents_mask = torch.tensor([[1, 1, 0, 1, 0, 1]]).expand(3, -1)
    if adapter is not colbert_scores_pairwise:
        documents = torch.stack((documents, documents.flip(0)), dim=1)
        documents_mask = documents_mask[:, None].expand(-1, 2, -1)

    arguments = (queries, documents, queries_mask, documents_mask, 1)
    reference = adapter(*arguments)
    token_counts = queries_mask.sum(-1) if adapter is colbert_scores_pairwise else queries_mask.sum(-1, keepdim=True)
    selected = scorer()
    selected.length_normalize = True
    configured = partial(layout_adapter, selected.pairwise if pairwise else selected)
    normalized = 2 * reference / token_counts

    torch.testing.assert_close(configured(*arguments), normalized)
    torch.testing.assert_close(configured(*arguments), 2 * mean_adapter(*arguments))
    torch.testing.assert_close(configured(*arguments, False), 2 * reference)
    torch.testing.assert_close(adapter(*arguments), reference)

    with pytest.raises(TypeError, match="scorer"):
        adapter(*arguments, scorer=selected)

    selected.length_normalize = False
    torch.testing.assert_close(configured(*arguments), 2 * reference)


def test_shared_training_adapter_can_compile_and_round_trip(loader, embeddings):
    model = MultiVectorEncoder(modules=[Normalize()], device="cpu", kernel_config=scorer_config())
    queries, documents = embeddings
    documents = torch.stack((documents, documents.flip(0)), dim=1)
    configured = partial(_colbert_scores, model.similarity)
    expected = 2 * colbert_scores(queries, documents)
    torch.testing.assert_close(configured(queries, documents), expected)

    for restored in (deepcopy(configured), pickle.loads(pickle.dumps(configured))):
        torch.testing.assert_close(restored(queries, documents), expected)

    compiled = torch.compile(configured, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(queries, documents), colbert_scores(queries, documents))


def test_autograd_mode_selects_inference_only_provider(loader, embeddings):
    model = MultiVectorEncoder(modules=[Normalize()], device="cpu", kernel_config=config(STMaxSim="InferenceMaxSim"))
    a, b = (value.clone().requires_grad_() for value in embeddings)
    torch.testing.assert_close(model.similarity(a, b), maxsim(a, b))
    with torch.no_grad():
        torch.testing.assert_close(model.similarity(a, b), 3 * maxsim(a, b))
    torch.testing.assert_close(model.similarity(a, b), maxsim(a, b))
    model.similarity(a, b).sum().backward()
    assert a.grad is not None and b.grad is not None


def test_compiled_scoring_uses_reference(loader, embeddings):
    selected = scorer()
    compiled = torch.compile(selected, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(*embeddings), maxsim(*embeddings))
    assert not loader
    torch.testing.assert_close(selected(*embeddings), 2 * maxsim(*embeddings))


@pytest.mark.parametrize("provider", ["SingletonWard", "InferenceWard"])
def test_ward_batched_shapes_and_gradients(loader, provider):
    documents = [torch.randn(length, 8, requires_grad=True) for length in [0, 1, 2, 7] * 9]
    pooler = HierarchicalTokenPooling(2, normalize_embeddings=False, kernel_config=config(STWardClustering=provider))
    actual = pooler.pool(documents)
    expected = [
        torch.cat((value[:1], value[1:].mean(0, keepdim=True))) if len(value) > 1 else value for value in documents
    ]
    for pooled, reference in zip(actual, expected):
        torch.testing.assert_close(pooled, reference)
    for gradient in torch.autograd.grad(sum(value.sum() for value in actual), documents):
        torch.testing.assert_close(gradient, torch.ones_like(gradient))
    assert loader


def test_custom_ward_supports_inputs_beyond_default_provider_limit(loader):
    document = torch.ones(4098, 2, requires_grad=True)
    pooler = HierarchicalTokenPooling(
        2, normalize_embeddings=False, kernel_config=config(STWardClustering="SingletonWard")
    )
    actual = pooler.pool_one(document)
    expected = torch.cat((document[:1], document[1:].mean(0, keepdim=True)))
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(document.grad, torch.ones_like(document))
    assert loader


@pytest.mark.parametrize("pooling_options", [{"max_tokens": 4}, {"distance_threshold": 100.0}])
def test_ward_pooling_controls_keep_reference_behavior(loader, monkeypatch, pooling_options):
    from sentence_transformers.multi_vector_encoder.modules.token_pooling import _WardClustering

    documents = [torch.randn(length, 8).requires_grad_() for length in [0, 1, 2, 7, 11]]
    reference_clustering = _WardClustering(pooling_options.get("distance_threshold"))
    requested_counts = []

    def forward(self, distances, lengths, cluster_counts):
        assert self.distance_threshold == pooling_options.get("distance_threshold")
        requested_counts.append(cluster_counts.tolist())
        return reference_clustering(distances, lengths, cluster_counts)

    monkeypatch.setattr(SingletonWard, "forward", forward)
    reference = HierarchicalTokenPooling(**pooling_options).pool(documents)
    pooler = HierarchicalTokenPooling(**pooling_options, kernel_config=config(STWardClustering="SingletonWard"))
    actual = pooler.pool(documents)
    for pooled, expected in zip(actual, reference):
        torch.testing.assert_close(pooled, expected)
    for gradient, expected_gradient in zip(
        torch.autograd.grad(sum(value.sum() for value in actual), documents, retain_graph=True),
        torch.autograd.grad(sum(value.sum() for value in reference), documents),
    ):
        torch.testing.assert_close(gradient, expected_gradient)
    assert loader
    if "max_tokens" in pooling_options:
        assert requested_counts == [[3, 3, 1, 0, 0]]
    for pooled, restored in zip(actual, deepcopy(pooler).pool(documents)):
        torch.testing.assert_close(pooled, restored)


@pytest.mark.parametrize("round_trip", [deepcopy, lambda value: pickle.loads(pickle.dumps(value))])
def test_ward_round_trip_and_runtime_only_config(loader, tmp_path, round_trip, transformers_kernel_default):
    pooler = HierarchicalTokenPooling(
        2, normalize_embeddings=False, kernel_config=config(STWardClustering="SingletonWard")
    )
    document = torch.randn(8, 4)
    expected = torch.cat((document[:1], document[1:].mean(0, keepdim=True)))
    torch.testing.assert_close(pooler.pool_one(document), expected)
    restored = round_trip(pooler)
    torch.testing.assert_close(restored.pool_one(document), expected)
    pooler.save(str(tmp_path))
    plain = HierarchicalTokenPooling.load(str(tmp_path))
    assert plain.use_kernels is transformers_kernel_default
    assert plain.kernel_config is None
    assert "forward" not in plain.clustering.__dict__


def test_pipeline_and_per_call_pooling_keep_pooler_configuration(loader):
    pooler = HierarchicalTokenPooling(2, kernel_config=config(STWardClustering="SingletonWard"))
    model = MultiVectorEncoder("sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cpu")
    text = ["A document containing several words to pool together"]
    result = model.encode_document(text, token_pooling=pooler)
    assert result[0].shape[0] == 2
    model.add_module(str(len(model)), pooler)
    torch.testing.assert_close(model.encode_document(text)[0], result[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "options", [{}, {"use_kernels": False}, {"use_kernels": True}, {"kernel_config": KernelConfig()}]
)
def test_standalone_ward_kernel_selection(loader, options, transformers_kernel_default):
    document = torch.randn(12, 8, device="cuda")
    reference = HierarchicalTokenPooling(2, normalize_embeddings=False, use_kernels=False)
    expected = reference.pool_one(document)
    assert not loader

    pooler = HierarchicalTokenPooling(2, normalize_embeddings=False, **options)
    result = pooler.pool_one(document)
    enabled = options.get("use_kernels", transformers_kernel_default) or "kernel_config" in options
    if not enabled:
        torch.testing.assert_close(result, expected)
        assert not loader
        return
    assert result.shape == (2, 8)
    assert any(args == ("sentence-transformers/ward-clustering",) for args, _ in loader)
    assert all(kwargs["trust_remote_code"] == EXPECTED_TRUSTED_KERNEL_REPOS for _, kwargs in loader)
    torch.testing.assert_close(reference.pool_one(document), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("in_model", [False, True])
def test_threshold_pooling_follows_kernel_default(loader, in_model, transformers_kernel_default):
    pooler = HierarchicalTokenPooling(distance_threshold=0.5)
    if in_model:
        MultiVectorEncoder(modules=[pooler], device="cuda")
    pooler.pool_one(torch.nn.functional.normalize(torch.randn(16, 8, device="cuda")))
    assert bool(loader) is transformers_kernel_default


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_used_standalone_pooler_inherits_model_settings(loader):
    pooler = HierarchicalTokenPooling(2)
    document = torch.randn(12, 8, device="cuda")
    pooler.pool_one(document)

    MultiVectorEncoder(modules=[pooler], device="cuda", use_kernels=False)
    reference = HierarchicalTokenPooling(2, use_kernels=False).pool_one(document)
    torch.testing.assert_close(pooler.pool_one(document), reference)

    MultiVectorEncoder(modules=[pooler], device="cuda", kernel_config=config(STWardClustering="SingletonWard"))
    assert pooler.pool_one(document).shape == (2, 8)


@pytest.mark.parametrize("path", ["pipeline", "router", "default", "encode", "raw"])
@pytest.mark.parametrize("selection", ["inherit", "disabled", "defaults", "custom"])
def test_ward_model_inheritance_and_pooler_overrides(loader, path, selection):
    preferences = config("test/model", STWardClustering="SingletonWard")
    options = {
        "inherit": {},
        "disabled": {"use_kernels": False},
        "defaults": {"use_kernels": True},
        "custom": {
            "use_kernels": False,
            "kernel_config": config("test/pooler", STWardClustering="SingletonWard"),
        },
    }[selection]
    pooler = HierarchicalTokenPooling(2, **options)
    modules = None
    if path in {"pipeline", "router"}:
        backbone = MultiVectorEncoder("sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cpu")
        modules = [*backbone, pooler]
        if path == "router":
            modules = [Router({"document": modules}, default_route="document")]
    model = MultiVectorEncoder(
        None if modules else "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        modules=modules,
        device="cpu",
        kernel_config=preferences,
        token_pooling=pooler if path == "default" else None,
    )
    kwargs = {} if path in {"pipeline", "router", "default"} else {"token_pooling": pooler}
    text = ["A document containing many different words to cluster and pool together"]
    if path == "raw":
        result = model.encode_document(text, output_value=None, **kwargs)[0]["token_embeddings"]
    else:
        result = model.encode_document(text, **kwargs)[0]

    if selection in {"inherit", "custom"}:
        assert result.shape[0] == 2
        repository = "test/model" if selection == "inherit" else "test/pooler"
        assert [args for args, _ in loader] == [(repository,)]
        assert all(kwargs["trust_remote_code"] is False for _, kwargs in loader)
    else:
        assert result.shape[0] > 2
        assert not loader
    assert preferences.kernel_mapping == config("test/model", STWardClustering="SingletonWard").kernel_mapping
    if selection == "inherit":
        assert pooler.use_kernels is True
        assert pooler.kernel_config.kernel_mapping == preferences.kernel_mapping
        assert pooler.kernel_config is not model._token_pooling_kernel_config
        assert "forward" in pooler.clustering.__dict__
    if path == "pipeline":
        assert model[-1] is pooler


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("selection", ["inherit", "disabled", "defaults", "custom"])
def test_loss_ward_inheritance_and_pooler_overrides(loader, cached, selection):
    preferences = config("test/model", STWardClustering="SingletonWard")
    options = {
        "inherit": {},
        "disabled": {"use_kernels": False},
        "defaults": {"use_kernels": True},
        "custom": {"kernel_config": config(STWardClustering="SingletonWard")},
    }[selection]
    pooler = HierarchicalTokenPooling(2, **options)
    model = MultiVectorEncoder(
        modules=[Dense(8, 8, module_input_name="token_embeddings")], device="cpu", kernel_config=preferences
    )
    inner = (
        CachedMultiVectorMultipleNegativesRankingLoss(model, mini_batch_size=1, show_progress_bar=False)
        if cached
        else MultiVectorMultipleNegativesRankingLoss(model)
    )
    loss = MultiVectorTokenPoolingLoss(model, inner, token_poolings=[None, pooler])
    features = [
        {"token_embeddings": torch.randn(2, tokens, 8), "attention_mask": torch.ones(2, tokens)} for tokens in (4, 8)
    ]
    value = loss(features, None)
    assert torch.isfinite(value)
    value.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    if selection in {"inherit", "custom"}:
        repository = "test/model" if selection == "inherit" else "test/kernel"
        assert [args for args, _ in loader] == [(repository,)]
        assert pooler.use_kernels is True
        assert pooler.kernel_config is not model._token_pooling_kernel_config
    else:
        assert not loader
        assert pooler.use_kernels is (selection == "defaults")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("path", ["pipeline", "append", "replace", "encode", "raw"])
@pytest.mark.parametrize("model_enabled", [False, True])
@pytest.mark.parametrize("pooler_enabled", [None, False, True])
def test_ward_inherits_model_default_kernels(loader, path, model_enabled, pooler_enabled):
    pooler = HierarchicalTokenPooling(2, use_kernels=pooler_enabled)
    modules = None
    if path == "pipeline":
        backbone = MultiVectorEncoder("sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cuda")
        modules = [*backbone, pooler]
    model = MultiVectorEncoder(
        None if modules else "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        modules=modules,
        device="cuda",
        use_kernels=model_enabled,
    )
    enabled = model_enabled if pooler_enabled is None else pooler_enabled
    if path == "append":
        assert model.append(pooler) is model
    elif path == "replace":
        model.append(HierarchicalTokenPooling(3))
        model[-1] = pooler
    if path in {"append", "replace"}:
        assert pooler.use_kernels is enabled
    kwargs = {"token_pooling": pooler} if path in {"encode", "raw"} else {}
    if path == "raw":
        kwargs["output_value"] = None
    result = model.encode_document(["A document with plenty of words to pool into clusters"], **kwargs)[0]
    if path == "raw":
        result = result["token_embeddings"]
    assert (result.shape[0] == 2) == enabled
    assert any(args == ("sentence-transformers/ward-clustering",) for args, _ in loader) == enabled
    assert pooler.use_kernels is enabled


@pytest.mark.parametrize("path", ["pipeline", "encode"])
def test_ward_model_settings_configure_existing_pooler_once(loader, monkeypatch, path):
    import sentence_transformers.multi_vector_encoder.modules.token_pooling as token_pooling_module

    calls = []
    original = token_pooling_module._configure_kernel

    def configure(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(token_pooling_module, "_configure_kernel", configure)
    pooler = HierarchicalTokenPooling(2)
    clustering = pooler.clustering
    plain = MultiVectorEncoder("sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cpu")
    modules = [*plain, pooler] if path == "pipeline" else [*plain]
    configured = MultiVectorEncoder(
        modules=modules, device="cpu", kernel_config=config(STWardClustering="SingletonWard")
    )
    text = ["A document containing many different words to cluster and pool together"]
    kwargs = {} if path == "pipeline" else {"token_pooling": pooler}
    assert configured.encode_document(text, **kwargs)[0].shape[0] == 2
    plain_result = plain.encode_document(text, token_pooling=pooler)[0]
    unpooled = plain.encode_document(text)[0]
    assert plain_result.shape[0] == 2
    torch.testing.assert_close(pooler.pool_one(unpooled), plain_result)
    assert configured.encode_document(text, **kwargs)[0].shape[0] == 2
    assert pooler.use_kernels is True
    assert pooler.clustering is clustering
    assert len(calls) == 1


def test_pipeline_ward_inheritance_preserves_training_and_checkpoint_behavior(
    loader, tmp_path, transformers_kernel_default
):
    pooler = HierarchicalTokenPooling(2, normalize_embeddings=False)
    model = MultiVectorEncoder(
        modules=[Dense(8, 8, module_input_name="token_embeddings"), pooler],
        device="cpu",
        kernel_config=config(STWardClustering="InferenceWard"),
    )
    embeddings = torch.randn(2, 12, 8, requires_grad=True)

    def forward(selected):
        return selected(
            {"token_embeddings": embeddings, "attention_mask": torch.ones(2, 12, dtype=torch.bool)},
            task="document",
        )["token_embeddings"]

    result = forward(model)
    assert result.shape == (2, 2, 8)
    result[:, 1:].square().sum().backward()
    assert torch.isfinite(embeddings.grad).all()
    assert embeddings.grad[:, 1:].abs().sum() > 0
    assert model[0].linear.weight.grad.abs().sum() > 0

    model.save(str(tmp_path))
    plain = MultiVectorEncoder(str(tmp_path), device="cpu")
    assert plain[-1].use_kernels is transformers_kernel_default
    assert plain[-1].kernel_config is None
    assert forward(plain).shape[1] > 2
    configured = MultiVectorEncoder(str(tmp_path), device="cpu", kernel_config=model.kernel_config)
    torch.testing.assert_close(forward(configured), result)


@pytest.mark.parametrize("model_class", [SentenceTransformer, SparseEncoder, CrossEncoder, MultiVectorEncoder])
def test_backbone_settings_pass_through_model_kwargs(loader, embeddings, model_class):
    preferences = KernelConfig(inherit_mapping=False)
    options = {"kernel_config": scorer_config()} if model_class is MultiVectorEncoder else {}
    model = model_class(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        device="cpu",
        model_kwargs={"use_kernels": True, "kernel_config": preferences},
        **options,
    )
    assert model.transformers_model.use_kernels
    assert not model.transformers_model.kernel_config.inherit_mapping
    assert not model.transformers_model.kernel_config.kernel_mapping
    assert not preferences.registered_layer_names
    if model_class is MultiVectorEncoder:
        torch.testing.assert_close(model.similarity(*embeddings), 2 * maxsim(*embeddings))


@pytest.mark.parametrize("model_class", [SentenceTransformer, SparseEncoder, CrossEncoder, MultiVectorEncoder])
def test_model_kwargs_can_disable_backbone_with_top_level_config(loader, embeddings, model_class):
    preferences = scorer_config() if model_class is MultiVectorEncoder else KernelConfig()
    options = {"use_kernels": False}
    model = model_class(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        device="cpu",
        kernel_config=preferences,
        model_kwargs=options,
    )
    assert model.use_kernels
    assert not model.transformers_model.use_kernels
    assert options == {"use_kernels": False}
    if model_class is MultiVectorEncoder:
        torch.testing.assert_close(model.similarity(*embeddings), 2 * maxsim(*embeddings))


def test_custom_kernel_repositories_require_device_mappings(monkeypatch):
    monkeypatch.setattr("sentence_transformers.util.kernels._SUPPORTS_DEVICE_MAPPINGS", False)
    preferences = KernelConfig({"GeLU": {"cuda": ("test/kernel:Gelu", {"version": 1})}})
    with pytest.raises(ValueError, match="Upgrade Transformers"):
        SentenceTransformer(modules=[Normalize()], kernel_config=preferences)
    with pytest.raises(ValueError, match="Upgrade Transformers"):
        SentenceTransformer(modules=[Normalize()], model_kwargs={"kernel_config": preferences})
    with pytest.raises(ValueError, match="Upgrade Transformers"):
        MultiVectorEncoder(modules=[Normalize()], kernel_config=KernelConfig({"STMaxSim": "test/kernel:MaxSim"}))
    with pytest.raises(ValueError, match="Upgrade Transformers"):
        _MaxSimScorer(KernelConfig({"STMaxSim": "test/kernel:MaxSim"}))
    with pytest.raises(ValueError, match="Upgrade Transformers"):
        HierarchicalTokenPooling(2, kernel_config=KernelConfig({"STWardClustering": "test/kernel:WardClustering"}))


@pytest.mark.parametrize("model_class", [SentenceTransformer, SparseEncoder, CrossEncoder, MultiVectorEncoder])
@pytest.mark.parametrize("selection", ["disabled", "defaults", "config"])
def test_all_models_configure_existing_backbones(loader, model_class, selection):
    backbone_class = BertForSequenceClassification if model_class is CrossEncoder else BertModel
    backbone = backbone_class(
        BertConfig(hidden_size=8, intermediate_size=16, num_attention_heads=2, num_hidden_layers=1, vocab_size=32)
    )
    if model_class is CrossEncoder and selection == "disabled":
        backbone.bert.set_use_kernels(True)
        assert backbone.bert.use_kernels
    preferences = KernelConfig(inherit_mapping=False)
    options = {
        "disabled": {"use_kernels": False},
        "defaults": {"use_kernels": True},
        "config": {"use_kernels": False, "kernel_config": preferences},
    }[selection]

    model = model_class(modules=[backbone], device="cpu", **options)
    assert model.use_kernels is (selection != "disabled")
    assert backbone.use_kernels is model.use_kernels
    if model_class is CrossEncoder:
        assert not backbone.bert.use_kernels
    if selection == "config":
        assert not backbone.kernel_config.inherit_mapping
        assert model.kernel_config is not preferences
    else:
        assert model.kernel_config is None
    assert "use_kernels" not in model._get_model_config()
    assert "kernel_config" not in model._get_model_config()


@pytest.mark.parametrize("model_class", [SentenceTransformer, SparseEncoder, CrossEncoder, MultiVectorEncoder])
@pytest.mark.parametrize("options", [{}, {"use_kernels": False}, {"use_kernels": True}])
def test_loaded_backbone_kernel_selection(loader, model_class, options, transformers_kernel_default):
    model = model_class("sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cpu", **options)
    expected = options.get("use_kernels", transformers_kernel_default)
    assert model.use_kernels is expected
    assert model.transformers_model.use_kernels is expected
    assert model.kernel_config is None


@pytest.mark.parametrize("available", [True, False])
def test_backbone_default_delegates_when_kernels_are_available(loader, monkeypatch, available):
    monkeypatch.setattr("transformers.utils.is_kernels_available", lambda: available)
    with patch.object(BertModel, "from_pretrained", wraps=BertModel.from_pretrained) as load:
        SentenceTransformer("sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cpu")
    if available:
        assert "use_kernels" not in load.call_args.kwargs
    else:
        assert load.call_args.kwargs["use_kernels"] is False


@pytest.mark.parametrize("use_kernels", [None, False])
@pytest.mark.parametrize("inference_device", ["cpu", "cuda"], indirect=True)
def test_preconfigured_backbone_kernel_selection(loader, use_kernels, inference_device):
    provider = kernels.LayerRepository("test/kernel", layer_name="Gelu", version=1)
    with kernels.use_kernel_mapping({"GeLU": {inference_device: provider}}):
        backbone = BertModel.from_pretrained(
            "sentence-transformers-testing/stsb-bert-tiny-safetensors", device_map=inference_device, use_kernels=True
        )
        gelu = backbone.encoder.layer[0].intermediate.intermediate_act_fn
        assert gelu.forward.__func__ is ReferenceGelu.forward

    model = SentenceTransformer(modules=[backbone], device=inference_device, use_kernels=use_kernels)
    assert model.transformers_model is backbone
    assert model.transformers_model.use_kernels is (use_kernels is None)
    if use_kernels is False and hasattr(backbone, "reset_kernels"):
        assert gelu.forward.__func__ is type(gelu).forward
    else:
        # Older Transformers can clear the flag while keeping the installed forward.
        assert gelu.forward.__func__ is ReferenceGelu.forward


@pytest.mark.parametrize("backend", ["onnx", "openvino"])
def test_non_torch_backends_skip_default_kernels(backend):
    model = MultiVectorEncoder(modules=[Normalize()], backend=backend, device="cpu")
    assert not model.use_kernels


def test_wrapping_modules_preserves_backbone_opt_out(loader):
    source = SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors", model_kwargs={"use_kernels": False}, device="cpu"
    )
    wrapped = SentenceTransformer(modules=list(source), device="cpu")
    assert wrapped.transformers_model is source.transformers_model
    assert not source.transformers_model.use_kernels


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_offloaded_cross_encoder_kernel_selection(loader):
    device_map = {"bert.embeddings": "cpu", "bert.encoder": "cuda:0", "bert.pooler": "cuda:0", "classifier": "cuda:0"}
    model = CrossEncoder("cross-encoder-testing/reranker-bert-tiny-gooaq-bce", model_kwargs={"device_map": device_map})
    assert torch.isfinite(model.predict([("hello", "world")], convert_to_tensor=True)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_wrapping_offloaded_backbone_preserves_hook(loader):
    from accelerate import cpu_offload
    from transformers import LlamaConfig, LlamaModel

    backbone = LlamaModel(
        LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    )
    backbone.eval()
    backbone.set_use_kernels(True)
    cpu_offload(backbone, execution_device=torch.device("cuda:0"))
    norm = backbone.layers[0].input_layernorm
    forward = norm.forward
    ids = torch.tensor([[2, 3]], device="cuda")
    expected = backbone(ids).last_hidden_state
    wrapped = SentenceTransformer(modules=[backbone])
    assert norm.forward is forward
    torch.testing.assert_close(wrapped.transformers_model(ids).last_hidden_state, expected, rtol=0, atol=0)


@pytest.mark.parametrize("use_kernels", [None, False, True])
def test_global_kernel_opt_out(loader, monkeypatch, use_kernels):
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    pooler = HierarchicalTokenPooling(2)
    model = MultiVectorEncoder(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        device="cpu",
        use_kernels=use_kernels,
        token_pooling=pooler,
    )
    assert not model.use_kernels
    assert not model.transformers_model.use_kernels
    assert not pooler.use_kernels
    assert not loader


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("model_class", [SentenceTransformer, SparseEncoder, CrossEncoder, MultiVectorEncoder])
@pytest.mark.parametrize(
    "selection", ["defaults", "model_kwargs", "config", "model_kwargs_config", "model_kwargs_none"]
)
@pytest.mark.parametrize("device_map", [None, "cuda"])
def test_loaded_backbone_kernels_are_refreshed_after_device_placement(
    loader, monkeypatch, model_class, selection, device_map
):
    calls = []
    original = PreTrainedModel.set_use_kernels

    def configure(module, *args, **kwargs):
        calls.append(module.device.type)
        return original(module, *args, **kwargs)

    monkeypatch.setattr(PreTrainedModel, "set_use_kernels", configure)
    preferences = KernelConfig({"GeLU": {"cuda": "test/kernel:Gelu"}}, inherit_mapping=False)
    options = {
        "defaults": {"use_kernels": True},
        "model_kwargs": {"model_kwargs": {"use_kernels": True}},
        "config": {"kernel_config": preferences},
        "model_kwargs_config": {"model_kwargs": {"kernel_config": preferences}},
        "model_kwargs_none": {"model_kwargs": {"kernel_config": preferences, "use_kernels": None}},
    }[selection]
    if device_map is not None:
        options["model_kwargs"] = {**options.get("model_kwargs", {}), "device_map": device_map}
    name = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
    if not supports_dynamic_mapping and selection not in {"defaults", "model_kwargs"}:
        with pytest.raises(ValueError, match="Upgrade Transformers"):
            model_class(name, device="cuda", **options)
        return
    model = model_class(name, device="cuda", **options)
    assert model.transformers_model.device.type == "cuda"
    assert calls[0] == ("cpu" if device_map is None else "cuda")
    assert calls.count("cuda") == 1
    activations = [
        module for module in model.transformers_model.modules() if getattr(module, "kernel_layer_name", None) == "GeLU"
    ]
    assert activations
    assert all(module.forward.__func__ is ReferenceGelu.forward for module in activations)
    inputs = torch.tensor([[1, 2, 3]], device="cuda")
    with torch.no_grad():
        assert torch.isfinite(model.transformers_model(input_ids=inputs)[0]).all()
    assert preferences.kernel_mapping == {"GeLU": {"cuda": "test/kernel:Gelu"}}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_prebuilt_backbone_moved_to_cuda(loader):
    backbone = BertModel.from_pretrained(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors", use_kernels=True, device_map="cpu"
    )
    gelu = backbone.encoder.layer[0].intermediate.intermediate_act_fn
    assert gelu.forward.__func__ is type(gelu).forward

    model = SentenceTransformer(modules=[backbone], device="cuda")
    assert model.transformers_model.device.type == "cuda"
    assert gelu.forward.__func__ is ReferenceGelu.forward


@pytest.mark.skipif(
    "local_files_only" not in inspect.signature(PreTrainedModel.set_use_kernels).parameters,
    reason="This Transformers version cannot fall back to PyTorch for uncached kernels",
)
def test_local_files_only_on_prebuilt_backbone(loader):
    backbone = BertModel(
        BertConfig(hidden_size=8, intermediate_size=16, num_attention_heads=2, num_hidden_layers=1, vocab_size=32)
    )
    with (
        patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
        patch(
            "transformers.integrations.hub_kernels._kernels_kernelize",
            side_effect=[None, ValueError("uncached"), None],
        ),
    ):
        model = SentenceTransformer(modules=[backbone], device="cpu", use_kernels=True, local_files_only=True)
        assert backbone.use_kernels
        model.eval()
        assert not backbone.use_kernels


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("device_map", [None, "cpu", "cuda"])
def test_backbone_kernels_follow_device_moves(loader, device_map):
    options = {"use_kernels": True}
    if supports_dynamic_mapping:
        options = {"kernel_config": KernelConfig({"GeLU": {"cuda": "test/kernel:Gelu"}}, inherit_mapping=False)}
    model = SentenceTransformer(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        device="cuda" if device_map is None else None,
        use_kernels=False,
        model_kwargs={"device_map": device_map, **options},
    )
    assert not model.use_kernels and model.transformers_model.use_kernels
    gelu = model.transformers_model.encoder.layer[0].intermediate.intermediate_act_fn
    if device_map == "cpu":
        assert gelu.forward.__func__ is type(gelu).forward
        model.cuda()
    expected = model.encode_document("example", convert_to_tensor=True)
    assert gelu.forward.__func__ is ReferenceGelu.forward

    if device_map is not None:
        model.cpu()
    actual = model.encode_document("example", device="cpu", convert_to_tensor=True)
    assert gelu.forward.__func__ is type(gelu).forward
    torch.testing.assert_close(actual, expected.cpu(), atol=1e-5, rtol=1e-4)

    model.cuda()
    assert gelu.forward.__func__ is ReferenceGelu.forward
    torch.testing.assert_close(model.encode_document("example", convert_to_tensor=True), expected)


def test_loaded_model_kernel_settings_are_runtime_only(loader, tmp_path, embeddings, transformers_kernel_default):
    model = MultiVectorEncoder(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cpu", kernel_config=scorer_config()
    )
    torch.testing.assert_close(model.similarity(*embeddings), 2 * maxsim(*embeddings))
    model.save_pretrained(str(tmp_path), create_model_card=False)
    restored = MultiVectorEncoder(str(tmp_path), device="cpu")
    assert restored.use_kernels is transformers_kernel_default
    assert restored.kernel_config is None
    assert restored.transformers_model.use_kernels is transformers_kernel_default
    assert restored.transformers_model.kernel_config is None
    torch.testing.assert_close(restored.similarity(*embeddings), maxsim(*embeddings))
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


@pytest.mark.skipif(not supports_dynamic_mapping, reason="Custom kernel repositories require per-device mappings")
def test_model_config_routes_backbone_maxsim_and_ward_without_mutating_inputs(loader, embeddings):
    preferences = scorer_config()
    preferences.kernel_mapping["GeLU"] = {"cuda": "test/kernel:Gelu"}
    preferences.kernel_mapping["STWardClustering"] = "test/kernel:SingletonWard"
    original_mapping = deepcopy(preferences.kernel_mapping)
    model_kwargs = {"dtype": torch.float32}

    model = MultiVectorEncoder(
        "sentence-transformers-testing/stsb-bert-tiny-safetensors",
        device="cpu",
        kernel_config=preferences,
        model_kwargs=model_kwargs,
    )
    assert model.transformers_model.use_kernels
    assert not model.transformers_model.kernel_config.inherit_mapping
    assert model.transformers_model.kernel_config.kernel_mapping.keys() == {"GeLU"}
    assert model.kernel_config.kernel_mapping == original_mapping
    assert preferences.kernel_mapping == original_mapping
    assert model_kwargs == {"dtype": torch.float32}
    torch.testing.assert_close(model.similarity(*embeddings), 2 * maxsim(*embeddings))
    torch.testing.assert_close(model.similarity_pairwise(*embeddings), 2 * maxsim_pairwise(*embeddings))
    assert model._token_pooling_kernel_config.kernel_mapping == {"STWardClustering": "test/kernel:SingletonWard"}
    assert not model._token_pooling_kernel_config.inherit_mapping


@pytest.mark.parametrize("model_class", [SentenceTransformer, SparseEncoder, CrossEncoder, MultiVectorEncoder])
def test_model_kernel_options_require_torch_backend(model_class):
    with pytest.raises(ValueError, match="require the torch backend"):
        model_class(modules=[Normalize()], backend="onnx", use_kernels=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "options",
    [{}, {"local_files_only": True}, {"use_kernels": False}, {"use_kernels": True}, {"kernel_config": KernelConfig()}],
)
def test_model_default_cuda_providers(loader, embeddings, options, transformers_kernel_default):
    model = MultiVectorEncoder(modules=[Normalize()], device="cpu", **options)
    gpu = tuple(value.cuda() for value in embeddings)
    assert not loader
    enabled = options.get("use_kernels", transformers_kernel_default) or "kernel_config" in options
    scale = 2 if enabled else 1
    torch.testing.assert_close(model.similarity(*gpu), scale * maxsim(*gpu))
    torch.testing.assert_close(model.similarity_pairwise(*gpu), scale * maxsim_pairwise(*gpu))
    if not enabled:
        assert not loader
        return
    assert len(loader) == 2
    assert all(args == ("sentence-transformers/late-interaction-kernels",) for args, _ in loader)
    assert all(kwargs.get("version") == 0 or kwargs["revision"] == "v0" for _, kwargs in loader)
    assert all(kwargs["trust_remote_code"] == EXPECTED_TRUSTED_KERNEL_REPOS for _, kwargs in loader)


def test_missing_build_falls_back_and_other_errors_propagate(loader, monkeypatch, embeddings):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("no build")

    monkeypatch.setattr(kernel_layer, "get_kernel", unavailable)
    torch.testing.assert_close(scorer()(*embeddings), maxsim(*embeddings))
    pooler = HierarchicalTokenPooling(2, kernel_config=config(STWardClustering="SingletonWard"))
    torch.testing.assert_close(
        pooler.pool_one(embeddings[0][0]), HierarchicalTokenPooling(2).pool_one(embeddings[0][0])
    )

    def broken(*args, **kwargs):
        raise RuntimeError("broken provider")

    monkeypatch.setattr(kernel_layer, "get_kernel", broken)
    with pytest.raises(RuntimeError, match="broken provider"):
        scorer()(*embeddings)


@pytest.mark.parametrize("offline", [True, False])
def test_kernel_loading_value_error(loader, monkeypatch, embeddings, offline):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", offline)
    pooler = HierarchicalTokenPooling(2)
    model = MultiVectorEncoder(
        modules=[Normalize()],
        device="cpu",
        token_pooling=pooler,
        kernel_config=config(STMaxSim="ScaledMaxSim", STWardClustering="SingletonWard"),
        local_files_only=True,
    )
    a, b = embeddings
    with patch.object(kernel_layer, "get_kernel", side_effect=ValueError("uncached")) as load:
        if not offline:
            with pytest.raises(ValueError, match="uncached"):
                model.similarity(a, b)
            return
        torch.testing.assert_close(model.similarity(a, b), maxsim(a, b))
        expected = HierarchicalTokenPooling(2, use_kernels=False).pool_one(b[0])
        torch.testing.assert_close(pooler.pool_one(b[0]), expected)
        assert load.call_count == 2


def test_hub_error_resets_partially_loaded_maxsim(loader, monkeypatch, embeddings):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    first = SimpleNamespace(layers=SimpleNamespace(ScaledMaxSim=ScaledMaxSim))
    with patch.object(kernel_layer, "get_kernel", side_effect=[first, httpx.ConnectError("unavailable")]):
        selected = scorer()
        torch.testing.assert_close(selected(*embeddings), maxsim(*embeddings))
        torch.testing.assert_close(selected.pairwise(*embeddings), maxsim_pairwise(*embeddings))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_missing_ward_build_computes_reference_distances_on_cpu(loader, monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    def missing(*args, **kwargs):
        raise FileNotFoundError("No compatible build")

    monkeypatch.setattr(kernel_layer, "get_kernel", missing)
    devices = []

    class CheckDistances(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.bmm.default:
                devices.append(args[0].device.type)
            return func(*args, **(kwargs or {}))

    document = torch.nn.functional.normalize(torch.randn(32, 8, device="cuda"), dim=-1)
    expected = HierarchicalTokenPooling(2, use_kernels=False).pool_one(document)
    pooler = HierarchicalTokenPooling(2, kernel_config=config(STWardClustering="SingletonWard"))
    with CheckDistances():
        actual = pooler.pool_one(document)
    assert devices and set(devices) == {"cpu"}
    assert actual.device == document.device
    torch.testing.assert_close(actual, expected)


def test_unknown_target_and_global_disabling(loader, monkeypatch, embeddings):
    with pytest.raises(ValueError, match="Unknown kernel targets"):
        _MaxSimScorer(config(STWardClustering="SingletonWard"))(*embeddings)
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    torch.testing.assert_close(scorer()(*embeddings), maxsim(*embeddings))
    assert not loader


def test_native_mode_mappings_keep_gradient_calls_safe(loader, embeddings):
    from kernels import LayerRepository, Mode

    preferences = KernelConfig(
        {
            "STMaxSim": {
                "cpu": {
                    Mode.TRAINING: LayerRepository("test/kernel", layer_name="ScaledMaxSim", version=1),
                    Mode.INFERENCE: LayerRepository("test/kernel", layer_name="InferenceMaxSim", version=1),
                },
            },
        },
        inherit_mapping=False,
    )
    selected = _MaxSimScorer(preferences)
    torch.testing.assert_close(selected(*embeddings), 2 * maxsim(*embeddings))
    with torch.inference_mode():
        torch.testing.assert_close(selected(*embeddings), 3 * maxsim(*embeddings))
    torch.testing.assert_close(selected(*embeddings), 2 * maxsim(*embeddings))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(not supports_dynamic_mapping, reason="Custom kernel repositories require per-device mappings")
def test_scorer_and_pooler_select_for_actual_input_device(loader, embeddings):
    selected = _MaxSimScorer(KernelConfig({"STMaxSim": "test/kernel:ScaledMaxSim"}, inherit_mapping=False))
    torch.testing.assert_close(selected(*embeddings), maxsim(*embeddings))
    assert not loader
    gpu = tuple(value.cuda() for value in embeddings)
    torch.testing.assert_close(selected(*gpu), 2 * maxsim(*gpu))
    torch.testing.assert_close(selected(*embeddings, device="cuda"), 2 * maxsim(*embeddings, device="cuda"))
    assert selected(*embeddings, device="cuda").device.type == "cpu"
    preferences = KernelConfig({"STWardClustering": {"cuda": "test/kernel:SingletonWard"}})
    pooler = HierarchicalTokenPooling(2, kernel_config=preferences)
    assert pooler.pool_one(gpu[1][0]).shape[0] == 2
    expected = HierarchicalTokenPooling(2, use_kernels=False).pool_one(embeddings[1][0])
    torch.testing.assert_close(pooler.pool_one(embeddings[1][0]), expected)
