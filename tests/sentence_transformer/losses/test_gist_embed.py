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
from sentence_transformers.sentence_transformer.losses import (
    AdaptiveLayerLoss,
    CachedGISTEmbedLoss,
    GISTEmbedLoss,
    Matryoshka2dLoss,
    MatryoshkaLoss,
)
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer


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


@pytest.fixture
def tiny_deterministic_bert_dir(tmp_path: Path) -> Path:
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
    transformer = Transformer(str(model_dir))
    return SentenceTransformer(modules=[transformer, Pooling(transformer.get_embedding_dimension())], device="cpu")


def _tiny_columns(model: SentenceTransformer, include_negative: bool = False) -> list[dict[str, torch.Tensor]]:
    columns = [
        ["alpha beta", "gamma delta", "epsilon zeta", "eta theta"],
        ["gamma epsilon", "alpha zeta", "beta theta", "delta eta"],
    ]
    if include_negative:
        columns.append(["theta alpha", "eta beta", "delta gamma", "zeta epsilon"])
    return [model.preprocess(texts) for texts in columns]


def _loss_and_grads(model_dir: Path, loss_factory, include_negative: bool = False) -> tuple[float, list[torch.Tensor]]:
    model = _load_tiny_model(model_dir)
    model.train()
    loss_fn = loss_factory(model)
    features = _tiny_columns(model, include_negative=include_negative)
    loss = loss_fn(features, labels=None)
    loss.backward()
    grads = [param.grad.detach().clone() for param in model.parameters() if param.grad is not None]
    return loss.item(), grads


@pytest.mark.parametrize("include_negative", [False, True], ids=["pairs", "triplets"])
def test_self_guided_gist_under_matryoshka_matches_copied_guide(
    tiny_deterministic_bert_dir: Path, include_negative: bool
) -> None:
    expected_loss, expected_grads = _loss_and_grads(
        tiny_deterministic_bert_dir,
        lambda m: MatryoshkaLoss(m, GISTEmbedLoss(m, guide=copy.deepcopy(m)), [16, 8], [1.0, 0.5]),
        include_negative=include_negative,
    )
    actual_loss, actual_grads = _loss_and_grads(
        tiny_deterministic_bert_dir,
        lambda m: MatryoshkaLoss(m, GISTEmbedLoss(m, guide=m), [16, 8], [1.0, 0.5]),
        include_negative=include_negative,
    )

    assert actual_loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    assert len(actual_grads) == len(expected_grads)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "adaptive_kwargs,gist_kwargs",
    [
        ({"last_layer_weight": 0.0, "prior_layers_weight": 0.0, "kl_div_weight": 1.0}, {}),
        ({"kl_temperature": 0.0}, {"margin": 0.05}),
        ({}, {"margin": 0.05}),
    ],
    ids=["kl_only", "prior_layers_only", "combined"],
)
def test_self_guided_gist_under_adaptive_layer_matches_copied_guide(
    tiny_deterministic_bert_dir: Path, adaptive_kwargs: dict, gist_kwargs: dict
) -> None:
    expected_loss, expected_grads = _loss_and_grads(
        tiny_deterministic_bert_dir,
        lambda m: AdaptiveLayerLoss(
            m,
            GISTEmbedLoss(m, guide=copy.deepcopy(m), **gist_kwargs),
            n_layers_per_step=-1,
            **adaptive_kwargs,
        ),
    )
    actual_loss, actual_grads = _loss_and_grads(
        tiny_deterministic_bert_dir,
        lambda m: AdaptiveLayerLoss(
            m,
            GISTEmbedLoss(m, guide=m, **gist_kwargs),
            n_layers_per_step=-1,
            **adaptive_kwargs,
        ),
    )

    assert actual_loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    assert len(actual_grads) == len(expected_grads)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_self_guided_gist_under_matryoshka_2d_matches_copied_guide(tiny_deterministic_bert_dir: Path) -> None:
    expected_loss, expected_grads = _loss_and_grads(
        tiny_deterministic_bert_dir,
        lambda m: Matryoshka2dLoss(
            m,
            GISTEmbedLoss(m, guide=copy.deepcopy(m)),
            matryoshka_dims=[16, 8],
            matryoshka_weights=[1.0, 0.5],
            n_layers_per_step=-1,
            n_dims_per_step=-1,
        ),
    )
    actual_loss, actual_grads = _loss_and_grads(
        tiny_deterministic_bert_dir,
        lambda m: Matryoshka2dLoss(
            m,
            GISTEmbedLoss(m, guide=m),
            matryoshka_dims=[16, 8],
            matryoshka_weights=[1.0, 0.5],
            n_layers_per_step=-1,
            n_dims_per_step=-1,
        ),
    )

    assert actual_loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    assert len(actual_grads) == len(expected_grads)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_self_guided_gist_eval_preserves_wrapper_decorators(tiny_deterministic_bert_dir: Path) -> None:
    model_ref = _load_tiny_model(tiny_deterministic_bert_dir).eval()
    model_self = _load_tiny_model(tiny_deterministic_bert_dir).eval()
    loss_ref = Matryoshka2dLoss(
        model_ref,
        GISTEmbedLoss(model_ref, guide=copy.deepcopy(model_ref)),
        matryoshka_dims=[16, 8],
        matryoshka_weights=[1.0, 0.5],
        n_layers_per_step=-1,
        n_dims_per_step=-1,
    )
    loss_self = Matryoshka2dLoss(
        model_self,
        GISTEmbedLoss(model_self, guide=model_self),
        matryoshka_dims=[16, 8],
        matryoshka_weights=[1.0, 0.5],
        n_layers_per_step=-1,
        n_dims_per_step=-1,
    )
    loss_matryoshka_self = MatryoshkaLoss(
        model_self,
        GISTEmbedLoss(model_self, guide=model_self),
        matryoshka_dims=[16, 8],
        matryoshka_weights=[1.0, 0.5],
    )
    loss_full_dim_only = GISTEmbedLoss(model_self, guide=model_self)

    with torch.no_grad():
        expected = loss_ref(_tiny_columns(model_ref), labels=None).item()
        actual = loss_self(_tiny_columns(model_self), labels=None).item()
        matryoshka_eval = loss_matryoshka_self(_tiny_columns(model_self), labels=None).item()
        unwrapped_scaled = 1.5 * loss_full_dim_only(_tiny_columns(model_self), labels=None).item()

    assert actual == pytest.approx(expected, rel=1e-5, abs=1e-6)
    assert matryoshka_eval != pytest.approx(unwrapped_scaled, rel=1e-3, abs=1e-4)


def test_self_guided_gist_matryoshka_2d_trainer_step_matches_copied_guide(
    tiny_deterministic_bert_dir: Path, tmp_path: Path
) -> None:
    dataset = Dataset.from_dict(
        {
            "anchor": ["alpha beta", "gamma delta", "epsilon zeta", "eta theta"],
            "positive": ["gamma epsilon", "alpha zeta", "beta theta", "delta eta"],
        }
    )

    def run_step(self_guided: bool, out_subdir: str) -> tuple[float, list[torch.Tensor]]:
        torch.manual_seed(123)
        model = _load_tiny_model(tiny_deterministic_bert_dir)
        guide = model if self_guided else copy.deepcopy(model)
        loss_fn = Matryoshka2dLoss(
            model,
            GISTEmbedLoss(model, guide=guide),
            matryoshka_dims=[16, 8],
            matryoshka_weights=[1.0, 0.5],
            n_layers_per_step=-1,
            n_dims_per_step=-1,
        )
        args = SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path / out_subdir),
            max_steps=1,
            per_device_train_batch_size=len(dataset),
            learning_rate=1e-2,
            optim="sgd",
            max_grad_norm=0.0,
            dataloader_drop_last=False,
            report_to="none",
            logging_steps=1,
            save_strategy="no",
            use_cpu=True,
            seed=123,
        )
        result = SentenceTransformerTrainer(model=model, args=args, train_dataset=dataset, loss=loss_fn).train()
        return result.training_loss, [param.detach().clone() for param in model.parameters()]

    expected_loss, expected_params = run_step(self_guided=False, out_subdir="copied")
    actual_loss, actual_params = run_step(self_guided=True, out_subdir="self_guided")

    assert actual_loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    for actual, expected in zip(actual_params, expected_params):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
