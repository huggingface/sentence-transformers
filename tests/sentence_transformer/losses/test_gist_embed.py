from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

import sentence_transformers.sentence_transformer.losses.gist_embed as ge
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.base.trainer import BaseTrainer
from sentence_transformers.sentence_transformer.losses import (
    AdaptiveLayerLoss,
    CachedGISTEmbedLoss,
    GISTEmbedLoss,
    Matryoshka2dLoss,
    MatryoshkaLoss,
)
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
from tests.sentence_transformer.losses.utils import assert_trained, gradients


def _make_loss(margin: float) -> GISTEmbedLoss:
    """Build a GISTEmbedLoss without loading real models.

    ``forward`` encodes via ``self.model`` / ``self.guide``. We replace both with a fake
    that returns precomputed embeddings carried on the feature dict, so no model is needed.
    """
    obj = GISTEmbedLoss.__new__(GISTEmbedLoss)
    torch.nn.Module.__init__(obj)
    obj.temperature = 0.01
    obj.similarity_fct = torch.nn.CosineSimilarity(dim=-1)
    obj.margin_strategy = "absolute"
    obj.margin = margin
    obj.contrast_anchors = True
    obj.contrast_positives = True
    obj.gather_across_devices = True
    obj.must_retokenize = False
    obj.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    fake = lambda sentence_feature: {"sentence_embedding": sentence_feature["sentence_embedding"]}
    obj.model = fake
    obj.guide = fake
    return obj


@pytest.fixture
def simulate_rank1_world2(monkeypatch):
    """Run the rank=1/world=2 gather path in a single process: ``all_gather_with_grad``
    prepends a deterministic rank-0 block, and the rank is reported as 1 (offset = batch_size).
    """
    per = 3

    def fake_gather(tensor: torch.Tensor) -> torch.Tensor:
        g = torch.Generator().manual_seed(1234)
        rank0_block = torch.randn(per, tensor.size(1), generator=g)
        return torch.cat([rank0_block, tensor], dim=0)

    monkeypatch.setattr(ge, "all_gather_with_grad", fake_gather)
    monkeypatch.setattr(ge, "get_rank", lambda: 1)
    return per


def _features(per: int, dim: int = 16, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    anchors = torch.randn(per, dim, generator=g)
    positives = torch.randn(per, dim, generator=g)
    return [{"sentence_embedding": anchors}, {"sentence_embedding": positives}]


def test_gather_rank1_positive_not_masked_with_margin(simulate_rank1_world2):
    """Regression for the rank>0 positive-mask offset bug in the non-cached GISTEmbedLoss.

    The old ``torch.eye(*shape)`` mask protects columns [0..batch-1], but on rank 1 each
    anchor's positive is at gathered column ``offset + row``. With ``margin > 0`` the unprotected
    positive is masked to -inf, the CE-target logit becomes -inf, and the loss is +inf. The
    offset-aware mask keeps it finite.
    """
    per = simulate_rank1_world2
    loss = _make_loss(margin=0.1)(_features(per), labels=None)
    assert torch.isfinite(loss), f"rank>0 loss must be finite, got {loss.item()}"


def test_gather_rank1_margin_zero_baseline(simulate_rank1_world2):
    """Sanity baseline: with margin=0 the positive equals its own threshold and is not
    suppressed regardless of the mask, so the loss is finite both before and after the fix.
    """
    per = simulate_rank1_world2
    loss = _make_loss(margin=0.0)(_features(per), labels=None)
    assert torch.isfinite(loss)


def test_positive_mask_protects_ce_target_column(simulate_rank1_world2):
    """Drive the real loss and assert it protects exactly the CE-target column.

    We capture the (masked) score matrix the loss feeds to cross-entropy and check that every
    anchor's CE-target logit survived suppression (is finite). With the old offset-unaware
    ``torch.eye`` mask, on rank 1 that column is set to -inf, so this fails on the pre-fix code.
    """
    per = simulate_rank1_world2
    loss_fn = _make_loss(margin=0.1)

    captured = []
    real_ce = loss_fn.cross_entropy_loss

    def capturing_ce(scores, labels):
        captured.append((scores, labels))
        return real_ce(scores, labels)

    # cross_entropy_loss is registered as an nn.Module child, so drop it before assigning a plain callable.
    del loss_fn.cross_entropy_loss
    loss_fn.cross_entropy_loss = capturing_ce

    loss = loss_fn(_features(per), labels=None)

    assert captured, "cross-entropy was never called"
    for scores, labels in captured:
        target_logits = scores[torch.arange(scores.size(0)), labels]
        assert torch.isfinite(target_logits).all(), (
            f"each anchor's CE-target logit must survive masking, got {target_logits.tolist()}"
        )
    assert torch.isfinite(loss)


@pytest.mark.parametrize("identical_pairs", [False, True])
def test_gather_rank1_matches_global_batch(simulate_rank1_world2, identical_pairs):
    per = simulate_rank1_world2
    features = _features(per)
    for feature, guide_feature in zip(features, _features(per, seed=13)):
        feature["guide_embedding"] = guide_feature["sentence_embedding"]
    if identical_pairs:
        features[1] = {key: value.clone() for key, value in features[0].items()}
    global_features = [{key: ge.all_gather_with_grad(value) for key, value in feature.items()} for feature in features]
    loss_fn = _make_loss(margin=0.0)
    loss_fn.guide = lambda feature: {"sentence_embedding": feature["guide_embedding"]}
    loss_fn.temperature = 1.0
    loss_fn.cross_entropy_loss = torch.nn.CrossEntropyLoss(reduction="none")

    gathered = loss_fn(features, labels=None)
    loss_fn.gather_across_devices = False
    reference = loss_fn(global_features, labels=None)[per:]

    torch.testing.assert_close(gathered, reference)


def _make_relative_loss(margin: float) -> GISTEmbedLoss:
    """relative-margin GISTEmbedLoss with no gather/contrast, fed precomputed embeddings (#3819)."""
    obj = GISTEmbedLoss.__new__(GISTEmbedLoss)
    torch.nn.Module.__init__(obj)
    obj.temperature = 0.01
    obj.similarity_fct = torch.nn.CosineSimilarity(dim=-1)
    obj.margin_strategy = "relative"
    obj.margin = margin
    obj.contrast_anchors = False
    obj.contrast_positives = False
    obj.gather_across_devices = False
    obj.must_retokenize = False
    obj.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    fake = lambda sentence_feature: {"sentence_embedding": sentence_feature["sentence_embedding"]}
    obj.model = fake
    obj.guide = fake
    return obj


def _negative_score_features():
    """anchor0's positive has a negative cosine (-0.50). A non-paired candidate (column 1) is
    *more* similar (-0.49). anchor1 is paired with that candidate (diagonal cosine 1.0)."""
    a0 = [1.0, 0.0, 0.0]
    p0 = [-0.50, math.sqrt(1 - 0.50**2), 0.0]  # cos(a0, p0) = -0.50
    p1 = [-0.49, 0.0, math.sqrt(1 - 0.49**2)]  # cos(a0, p1) = -0.49 (more similar than the positive)
    a1 = p1  # cos(a1, p1) = 1.0
    anchors = torch.tensor([a0, a1])
    positives = torch.tensor([p0, p1])
    return [{"sentence_embedding": anchors}, {"sentence_embedding": positives}]


def test_relative_margin_negative_positive_score_suppresses_closer_negative():
    """Regression for #3819 in GISTEmbedLoss: with ``margin_strategy="relative"`` and a negative
    positive-pair score, a candidate more similar to the anchor than the positive must still be
    suppressed. The old ``positive * (1 - margin)`` threshold rises for negative scores and lets
    it through, filtering less than ``margin=0``."""
    loss_fn = _make_relative_loss(margin=0.05)

    captured = []
    real_ce = loss_fn.cross_entropy_loss

    def capturing_ce(scores, labels):
        captured.append(scores)
        return real_ce(scores, labels)

    del loss_fn.cross_entropy_loss
    loss_fn.cross_entropy_loss = capturing_ce

    loss = loss_fn(_negative_score_features(), labels=None)

    assert captured, "cross-entropy was never called"
    scores = captured[0]
    # anchor0's closer-than-positive candidate (column 1) must be suppressed to -inf.
    assert scores[0, 1].item() == float("-inf"), f"closer negative must be masked, got {scores[0, 1].item()}"
    # the true positive (CE target) must survive masking, and the loss stays finite.
    assert torch.isfinite(scores[0, 0]) and torch.isfinite(loss)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_self_pairs_are_excluded_when_guide_scores_tie(loss_class, stsb_bert_tiny_model) -> None:
    model = stsb_bert_tiny_model.to("cpu").eval()
    loss_fn = loss_class(model, guide=model)
    features = [model.preprocess(["A man is playing a guitar."]) for _ in range(2)]

    loss = loss_fn(features, labels=None)
    loss.backward()

    assert loss.item() == 0.0


_TINY_ANCHORS = ["alpha beta", "gamma delta", "epsilon zeta", "eta theta"]
_TINY_POSITIVES = ["gamma epsilon", "alpha zeta", "beta theta", "delta eta"]


@pytest.fixture
def tiny_bert_dir(tmp_path: Path) -> Path:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "alpha": 4,
        "beta": 5,
        "gamma": 6,
        "delta": 7,
        "epsilon": 8,
        "zeta": 9,
        "eta": 10,
        "theta": 11,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model_dir = tmp_path / "tiny_bert"
    BertModel(config).save_pretrained(model_dir)
    fast_tokenizer.save_pretrained(model_dir)
    return model_dir


def _load_tiny_model(model_dir: Path) -> SentenceTransformer:
    torch.manual_seed(123)
    return SentenceTransformer(modules=[Transformer(str(model_dir)), Pooling(16)], device="cpu")


def _tiny_dataset() -> Dataset:
    return Dataset.from_dict({"anchor": _TINY_ANCHORS, "positive": _TINY_POSITIVES})


def _make_wrapper_loss(model: SentenceTransformer, guide: SentenceTransformer, case: str) -> torch.nn.Module:
    if case == "matryoshka":
        return MatryoshkaLoss(model, GISTEmbedLoss(model, guide=guide), [16, 8], [1.0, 0.5])
    if case == "matryoshka_truncated_only":
        return MatryoshkaLoss(model, GISTEmbedLoss(model, guide=guide), [8, 4], [1.0, 0.5])
    if case == "adaptive_kl":
        return AdaptiveLayerLoss(
            model,
            GISTEmbedLoss(model, guide=guide),
            n_layers_per_step=-1,
            last_layer_weight=0.0,
            prior_layers_weight=0.0,
            kl_div_weight=1.0,
        )
    if case == "adaptive_prior":
        return AdaptiveLayerLoss(
            model,
            GISTEmbedLoss(model, guide=guide, margin=0.05),
            n_layers_per_step=-1,
            kl_temperature=0.0,
        )
    if case == "matryoshka_2d":
        return Matryoshka2dLoss(
            model,
            GISTEmbedLoss(model, guide=guide),
            [16, 8],
            [1.0, 0.5],
            n_layers_per_step=-1,
            n_dims_per_step=-1,
        )
    raise ValueError(f"Unknown case: {case}")


class _FakeDDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class _StubTrainer:
    override_model_in_loss = BaseTrainer.override_model_in_loss


def _train_one_step(model_dir: Path, tmp_path: Path, case: str, self_guided: bool) -> tuple[float, list[torch.Tensor]]:
    model = _load_tiny_model(model_dir)
    guide = model if self_guided else copy.deepcopy(model)
    init_params = [param.detach().clone() for param in model.parameters()]
    dataset = _tiny_dataset()
    out_dir = tmp_path / f"{case}_{'self' if self_guided else 'copy'}"
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir),
        max_steps=1,
        per_device_train_batch_size=len(dataset),
        learning_rate=1e-2,
        optim="sgd",
        max_grad_norm=0.0,
        dataloader_drop_last=False,
        report_to="none",
        save_strategy="no",
        use_cpu=True,
        seed=123,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=_make_wrapper_loss(model, guide, case),
    )
    result = trainer.train()
    deltas = [param.detach() - init for param, init in zip(model.parameters(), init_params)]
    return result.training_loss, deltas


def _direct_loss_and_grads(
    model_dir: Path, case: str, self_guided: bool, wrapped_ddp: bool = False
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model = _load_tiny_model(model_dir).train()
    guide = model if self_guided else copy.deepcopy(model)
    loss_fn = _make_wrapper_loss(model, guide, case)
    if wrapped_ddp:
        _StubTrainer().override_model_in_loss(loss_fn, _FakeDDP(model))
    features = [model.preprocess(_TINY_ANCHORS), model.preprocess(_TINY_POSITIVES)]
    model.zero_grad(set_to_none=True)
    loss = loss_fn(features, labels=None)
    loss.backward()
    return loss.detach(), gradients(model)


@pytest.mark.parametrize("case", ["matryoshka", "adaptive_kl", "adaptive_prior", "matryoshka_2d"])
def test_self_guided_gist_matches_copied_guide_in_trainer(tiny_bert_dir: Path, tmp_path: Path, case: str) -> None:
    expected_loss, expected_deltas = _train_one_step(tiny_bert_dir, tmp_path, case, self_guided=False)
    actual_loss, actual_deltas = _train_one_step(tiny_bert_dir, tmp_path, case, self_guided=True)

    assert any(delta.abs().sum() > 0 for delta in expected_deltas)
    assert actual_loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    for actual, expected in zip(actual_deltas, expected_deltas):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "case",
    ["matryoshka_truncated_only", "adaptive_kl", "adaptive_prior", "matryoshka_2d"],
)
def test_self_guided_gist_matches_copied_guide_direct(tiny_bert_dir: Path, case: str) -> None:
    expected_loss, expected_grads = _direct_loss_and_grads(tiny_bert_dir, case, self_guided=False)
    actual_loss, actual_grads = _direct_loss_and_grads(tiny_bert_dir, case, self_guided=True)

    assert_trained(expected_grads)
    assert_trained(actual_grads)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-4, atol=1e-5)


def test_gist_guide_sharing_transformer_matches_copied_guide(tiny_bert_dir: Path) -> None:
    def run(share_transformer: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model = _load_tiny_model(tiny_bert_dir).train()
        guide = (
            SentenceTransformer(modules=[model[0], Pooling(16)], device="cpu")
            if share_transformer
            else copy.deepcopy(model)
        )
        loss_fn = AdaptiveLayerLoss(
            model,
            GISTEmbedLoss(model, guide=guide, margin=0.05),
            n_layers_per_step=-1,
            kl_temperature=0.0,
        )
        features = [model.preprocess(_TINY_ANCHORS), model.preprocess(_TINY_POSITIVES)]
        model.zero_grad(set_to_none=True)
        loss = loss_fn(features, labels=None)
        loss.backward()
        return loss.detach(), gradients(model)

    expected_loss, expected_grads = run(share_transformer=False)
    actual_loss, actual_grads = run(share_transformer=True)

    assert_trained(expected_grads)
    assert_trained(actual_grads)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("case", ["matryoshka", "matryoshka_2d"])
def test_self_guided_gist_in_eval_no_grad_keeps_decorators_active_for_model(tiny_bert_dir: Path, case: str) -> None:
    def eval_loss(self_guided: bool) -> torch.Tensor:
        model = _load_tiny_model(tiny_bert_dir).eval()
        guide = model if self_guided else copy.deepcopy(model)
        loss_fn = _make_wrapper_loss(model, guide, case)
        features = [model.preprocess(_TINY_ANCHORS), model.preprocess(_TINY_POSITIVES)]
        with torch.no_grad():
            return loss_fn(features, labels=None)

    base_model = _load_tiny_model(tiny_bert_dir).eval()
    base_loss_fn = GISTEmbedLoss(base_model, guide=copy.deepcopy(base_model))
    base_features = [base_model.preprocess(_TINY_ANCHORS), base_model.preprocess(_TINY_POSITIVES)]
    with torch.no_grad():
        base_loss = base_loss_fn(base_features, labels=None)

    expected_loss = eval_loss(self_guided=False)
    actual_loss = eval_loss(self_guided=True)

    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    assert not torch.isclose(actual_loss, base_loss)


@pytest.mark.parametrize("case", ["adaptive_kl", "adaptive_prior", "matryoshka_2d"])
def test_self_guided_gist_matches_copied_guide_under_ddp_wrapper(tiny_bert_dir: Path, case: str) -> None:
    expected_loss, expected_grads = _direct_loss_and_grads(tiny_bert_dir, case, self_guided=False, wrapped_ddp=True)
    actual_loss, actual_grads = _direct_loss_and_grads(tiny_bert_dir, case, self_guided=True, wrapped_ddp=True)

    assert_trained(expected_grads)
    assert_trained(actual_grads)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-4, atol=1e-5)
