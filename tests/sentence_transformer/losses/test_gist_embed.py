from __future__ import annotations

import logging
import math
from typing import Literal

import pytest
import torch

import sentence_transformers.sentence_transformer.losses.gist_embed as ge
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import (
    CachedGISTEmbedLoss,
    GISTEmbedLoss,
    MultipleNegativesRankingLoss,
)
from tests.sentence_transformer.losses.utils import assert_trained, disable_dropout, gradients

HardnessMode = Literal["in_batch_negatives", "hard_negatives", "all_negatives"]


def _make_loss(
    margin: float,
    *,
    hardness_mode: HardnessMode | None = None,
    hardness_strength: float = 0.0,
) -> GISTEmbedLoss:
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
    obj.hardness_mode = hardness_mode
    obj.hardness_strength = hardness_strength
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
    obj.hardness_mode = None
    obj.hardness_strength = 0.0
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


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_hardness_param_validation_and_warnings(
    loss_class: type[GISTEmbedLoss] | type[CachedGISTEmbedLoss],
    stsb_bert_tiny_model: SentenceTransformer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = stsb_bert_tiny_model.to("cpu")

    for bad_mode in ("invalid", "all", "hard_only", "focal"):
        with pytest.raises(ValueError, match="hardness_mode must be one of"):
            loss_class(model, guide=model, hardness_mode=bad_mode)

    with pytest.raises(ValueError, match="hardness_strength must be non-negative."):
        loss_class(model, guide=model, hardness_strength=-0.1)

    with pytest.raises(ValueError, match="hardness_strength must be non-negative."):
        loss_class(model, guide=model, hardness_mode="hard_negatives", hardness_strength=-1.0)

    with caplog.at_level(logging.WARNING):
        loss_class(model, guide=model, hardness_mode="hard_negatives", hardness_strength=0.0)
    assert "hardness_mode='hard_negatives' is set but hardness_strength=0.0" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        loss_class(model, guide=model, hardness_mode=None, hardness_strength=5.0)
    assert caplog.text == ""


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_get_config_dict_includes_hardness_params(
    loss_class: type[GISTEmbedLoss] | type[CachedGISTEmbedLoss],
    stsb_bert_tiny_model: SentenceTransformer,
) -> None:
    model = stsb_bert_tiny_model.to("cpu")

    default_config = loss_class(model, guide=model).get_config_dict()
    configured = loss_class(
        model,
        guide=model,
        hardness_mode="hard_negatives",
        hardness_strength=3.0,
    ).get_config_dict()

    assert default_config["hardness_mode"] is None
    assert default_config["hardness_strength"] == 0.0
    assert configured["hardness_mode"] == "hard_negatives"
    assert configured["hardness_strength"] == 3.0


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
@pytest.mark.parametrize("num_columns", [2, 3])
@pytest.mark.parametrize(
    ("hardness_mode", "hardness_strength"),
    [
        (None, 5.0),
        ("hard_negatives", 0.0),
        ("in_batch_negatives", 0.0),
        ("all_negatives", 0.0),
    ],
)
def test_hardness_disabled_matches_baseline(
    loss_class: type[GISTEmbedLoss] | type[CachedGISTEmbedLoss],
    stsb_bert_tiny_model: SentenceTransformer,
    num_columns: int,
    hardness_mode: HardnessMode | None,
    hardness_strength: float,
) -> None:
    """Verify disabled hardness weighting matches the default baseline.

    When ``hardness_mode`` is ``None`` or ``hardness_strength`` is ``0.0``,
    the loss and gradients must be numerically identical to the default.
    """
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    columns = [
        ["anchor a", "anchor b", "anchor c", "anchor d"],
        ["positive a", "positive b", "positive c", "positive d"],
        ["negative a", "negative b", "negative c", "negative d"],
    ][:num_columns]
    labels = torch.zeros(4, dtype=torch.long)

    def run(
        mode: HardnessMode | None,
        strength: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad()
        kwargs = {"mini_batch_size": 2} if loss_class is CachedGISTEmbedLoss else {}
        loss_fn = loss_class(
            model,
            guide=model,
            hardness_mode=mode,
            hardness_strength=strength,
            **kwargs,
        )
        loss = loss_fn([model.preprocess(col) for col in columns], labels)
        loss.backward()
        return loss.detach(), gradients(model)

    base_loss, base_grads = run(mode=None, strength=0.0)
    disabled_loss, disabled_grads = run(mode=hardness_mode, strength=hardness_strength)

    assert torch.equal(disabled_loss, base_loss)
    for name, grad in disabled_grads.items():
        assert torch.equal(grad, base_grads[name]), name


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_hard_negatives_mode_on_pairs_only_matches_baseline(
    loss_class: type[GISTEmbedLoss] | type[CachedGISTEmbedLoss],
    stsb_bert_tiny_model: SentenceTransformer,
) -> None:
    """Verify ``hard_negatives`` mode is a no-op without explicit negatives."""
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    columns = [
        ["anchor a", "anchor b", "anchor c", "anchor d"],
        ["positive a", "positive b", "positive c", "positive d"],
    ]
    labels = torch.zeros(4, dtype=torch.long)

    def run(
        mode: HardnessMode | None,
        strength: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad()
        kwargs = {"mini_batch_size": 2} if loss_class is CachedGISTEmbedLoss else {}
        loss_fn = loss_class(
            model,
            guide=model,
            hardness_mode=mode,
            hardness_strength=strength,
            **kwargs,
        )
        loss = loss_fn([model.preprocess(col) for col in columns], labels)
        loss.backward()
        return loss.detach(), gradients(model)

    base_loss, base_grads = run(mode=None, strength=0.0)
    hard_loss, hard_grads = run(mode="hard_negatives", strength=5.0)

    assert torch.equal(hard_loss, base_loss)
    for name, grad in hard_grads.items():
        assert torch.equal(grad, base_grads[name]), name


@pytest.mark.parametrize("hardness_mode", ["hard_negatives", "in_batch_negatives", "all_negatives"])
def test_hardness_applied_after_guide_masking_and_stop_grad(hardness_mode: HardnessMode) -> None:
    """Verify exact logit and stop-grad semantics after guide masking.

    - True positives, guide-masked false negatives, and aa/pp contrasts stay
      untouched.
    - Only eligible, unmasked anchor-candidate negatives receive
      ``strength * stop_grad(cos)``.
    - Gradients flow only through ``cos / temperature``, not through the
      detached hardness term, and guide-masked entries produce finite zero
      gradients without NaNs.
    """
    temperature = 0.05
    strength = 4.0

    # Unit vectors in R^4 so cosine similarities are exact dot products.
    anchors = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    positives = torch.tensor(
        [
            # cos(a0, p0) = 0.8
            [0.8, 0.6, 0.0, 0.0],
            # cos(a1, p1) = 0.8
            [0.6, 0.8, 0.0, 0.0],
            # cos(a2, p2) = 0.8
            [0.0, 0.0, 0.8, 0.6],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    negatives = torch.tensor(
        [
            # Own hard negative for a0: cos = 0.7 (masked by guide).
            [0.7, 0.0, 0.0, math.sqrt(1 - 0.7**2)],
            # Own hard negative for a1: cos = 0.5 (unmasked).
            [0.2, 0.5, 0.0, math.sqrt(1 - 0.2**2 - 0.5**2)],
            # Own hard negative for a2: cos = 0.6 (unmasked).
            [0.1, 0.2, 0.6, math.sqrt(1 - 0.1**2 - 0.2**2 - 0.6**2)],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    # Guide embeddings engineered so that:
    # - For anchor 0: guide cos(a0, p0) = 0.6, guide cos(a0, p1) = 0.7 (> 0.6,
    #   so ap false negative is masked), and guide cos(a0, n0) = 0.95 (> 0.6,
    #   so own hard negative is masked).
    # - For anchors 1 & 2: guide cos(a1, p1) = 0.7 and cos(a2, p2) = 0.9; all
    #   negatives have lower guide similarity and remain unmasked.
    anchors_g = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    positives_g = torch.tensor(
        [
            # cos(a0, p0) = 0.6
            [0.6, 0.0, 0.0, 0.8],
            # cos(a0, p1) = 0.7 > 0.6 (masked), cos(a1, p1) = 0.7
            [0.7, 0.7, 0.0, math.sqrt(1 - 2 * 0.7**2)],
            # cos(a2, p2) = 0.9
            [0.0, 0.0, 0.9, math.sqrt(1 - 0.9**2)],
        ],
        dtype=torch.float64,
    )
    negatives_g = torch.tensor(
        [
            # cos(a0, n0) = 0.95 > 0.6 (masked)
            [0.95, 0.0, 0.0, math.sqrt(1 - 0.95**2)],
            # cos(a1, n1) = 0.4 < 0.7 (unmasked)
            [0.0, 0.4, 0.0, math.sqrt(1 - 0.4**2)],
            # cos(a2, n2) = 0.4 < 0.9 (unmasked)
            [0.0, 0.0, 0.4, math.sqrt(1 - 0.4**2)],
        ],
        dtype=torch.float64,
    )

    def build_loss(mode: HardnessMode | None, alpha: float) -> GISTEmbedLoss:
        loss_fn = _make_loss(margin=0.0, hardness_mode=mode, hardness_strength=alpha)
        loss_fn.temperature = temperature
        loss_fn.gather_across_devices = False
        loss_fn.guide = lambda feature: {"sentence_embedding": feature["guide_embedding"]}
        return loss_fn

    def capture_scores(
        loss_fn: GISTEmbedLoss,
        features: list[dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        captured: list[torch.Tensor] = []
        real_ce = loss_fn.cross_entropy_loss

        def spy_ce(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            captured.append(scores.detach().clone())
            return real_ce(scores, labels)

        del loss_fn.cross_entropy_loss
        loss_fn.cross_entropy_loss = spy_ce
        loss_value = loss_fn(features, labels=None)
        return loss_value, captured[0]

    features_base = [
        {"sentence_embedding": anchors.detach().clone(), "guide_embedding": anchors_g},
        {"sentence_embedding": positives.detach().clone(), "guide_embedding": positives_g},
        {"sentence_embedding": negatives.detach().clone(), "guide_embedding": negatives_g},
    ]
    _, base_scores = capture_scores(loss_fn=build_loss(mode=None, alpha=0.0), features=features_base)

    # Confirm the fixture masked both an in-batch positive (a0, p1) and an
    # explicit hard negative (a0, n0). Columns: [ap(0:3), aa(3:6), pp(6:9),
    # an(9:12)].
    assert base_scores[0, 1].item() == float("-inf")
    assert base_scores[0, 9].item() == float("-inf")
    assert torch.isfinite(base_scores[1, 10])
    assert torch.isfinite(base_scores[2, 11])

    features = [
        {"sentence_embedding": anchors, "guide_embedding": anchors_g},
        {"sentence_embedding": positives, "guide_embedding": positives_g},
        {"sentence_embedding": negatives, "guide_embedding": negatives_g},
    ]
    loss_value, weighted_scores = capture_scores(
        loss_fn=build_loss(mode=hardness_mode, alpha=strength),
        features=features,
    )
    loss_value.backward()

    # No NaNs in loss or any gradient, and guide-masked logits remain -inf.
    assert torch.isfinite(loss_value)
    assert torch.isfinite(anchors.grad).all()
    assert torch.isfinite(positives.grad).all()
    assert torch.isfinite(negatives.grad).all()
    assert torch.equal(torch.isinf(weighted_scores), torch.isinf(base_scores))
    assert weighted_scores[0, 1].item() == float("-inf")
    assert weighted_scores[0, 9].item() == float("-inf")

    # Compute exact expected score matrix from raw cosines and baseline masks.
    raw_ap = anchors.detach() @ positives.detach().T
    raw_an = anchors.detach() @ negatives.detach().T
    eye = torch.eye(3, dtype=torch.bool)

    expected = base_scores.clone()
    ap_finite = torch.isfinite(base_scores[:, 0:3])
    an_finite = torch.isfinite(base_scores[:, 9:12])
    if hardness_mode in ("in_batch_negatives", "all_negatives"):
        expected[:, 0:3] = torch.where(~eye & ap_finite, base_scores[:, 0:3] + strength * raw_ap, base_scores[:, 0:3])
    if hardness_mode == "hard_negatives":
        expected[:, 9:12] = torch.where(
            eye & an_finite, base_scores[:, 9:12] + strength * raw_an, base_scores[:, 9:12]
        )
    elif hardness_mode == "in_batch_negatives":
        expected[:, 9:12] = torch.where(
            ~eye & an_finite, base_scores[:, 9:12] + strength * raw_an, base_scores[:, 9:12]
        )
    elif hardness_mode == "all_negatives":
        expected[:, 9:12] = torch.where(an_finite, base_scores[:, 9:12] + strength * raw_an, base_scores[:, 9:12])

    # aa (3:6) and pp (6:9) blocks must remain identical to baseline.
    torch.testing.assert_close(weighted_scores[:, 3:9], base_scores[:, 3:9], equal_nan=False)
    torch.testing.assert_close(weighted_scores, expected, equal_nan=False)

    # Verify stop-grad: recompute CE with the same constant offset added to
    # base logits (strictly requires_grad=False); all gradients must match to
    # fp64 precision.
    a_ref = anchors.detach().clone().requires_grad_(True)
    p_ref = positives.detach().clone().requires_grad_(True)
    n_ref = negatives.detach().clone().requires_grad_(True)
    ref_fn = build_loss(mode=None, alpha=0.0)
    offset_penalty = torch.where(torch.isfinite(expected), expected - base_scores, torch.zeros_like(expected))
    real_ce = ref_fn.cross_entropy_loss

    def offset_ce(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return real_ce(scores + offset_penalty, labels)

    del ref_fn.cross_entropy_loss
    ref_fn.cross_entropy_loss = offset_ce
    ref_loss = ref_fn(
        [
            {"sentence_embedding": a_ref, "guide_embedding": anchors_g},
            {"sentence_embedding": p_ref, "guide_embedding": positives_g},
            {"sentence_embedding": n_ref, "guide_embedding": negatives_g},
        ],
        labels=None,
    )
    ref_loss.backward()

    torch.testing.assert_close(loss_value, ref_loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(anchors.grad, a_ref.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(positives.grad, p_ref.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(negatives.grad, n_ref.grad, rtol=1e-12, atol=1e-12)


def test_hardness_weighting_upweights_harder_negatives_and_zeros_masked_grad() -> None:
    """Verify harder negatives get more weight and masked ones get zero grad.

    Hardness weighting must increase relative logit and gradient emphasis on
    harder unmasked negatives compared to easier ones, while keeping
    guide-masked false negatives at exact zero gradient.
    """
    # Batch of 3 with contrast_anchors=False and contrast_positives=False so
    # only anchor-positive and anchor-negative scores enter softmax. For
    # anchor 0:
    # - p0 has cos = 0.8 (positive).
    # - p1 has cos = 0.6 (harder unmasked in-batch negative).
    # - p2 has cos = 0.1 (easier unmasked in-batch negative).
    # - n0 has cos = 0.7, but guide masks it (guide cos = 0.99 > 0.8).
    # - n1, n2 are orthogonal to a0 (cos = 0.0) and masked for a1, a2.
    anchors_data = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    positives_data = torch.tensor(
        [
            # cos(a0, p0) = 0.8
            [0.8, 0.0, 0.0, 0.6],
            # cos(a0, p1) = 0.6 (harder), cos(a1, p1) = 0.8
            [0.6, 0.8, 0.0, 0.0],
            # cos(a0, p2) = 0.1 (easier), cos(a2, p2) = 0.8
            [0.1, 0.0, 0.8, math.sqrt(1 - 0.1**2 - 0.8**2)],
        ],
        dtype=torch.float64,
    )
    negatives_data = torch.tensor(
        [
            [0.7, 0.0, 0.0, math.sqrt(1 - 0.7**2)],
            [0.0, 0.5, 0.0, math.sqrt(1 - 0.5**2)],
            [0.0, 0.0, 0.5, math.sqrt(1 - 0.5**2)],
        ],
        dtype=torch.float64,
    )
    # Guide masks each anchor's own hard negative (0.99 > 0.8) and leaves
    # p1 and p2 unmasked for anchor 0.
    guide_anchors = anchors_data.clone()
    guide_positives = torch.tensor(
        [
            [0.8, 0.0, 0.0, 0.6],
            [0.3, 0.9, 0.0, math.sqrt(1 - 0.3**2 - 0.9**2)],
            [0.1, 0.0, 0.9, math.sqrt(1 - 0.1**2 - 0.9**2)],
        ],
        dtype=torch.float64,
    )
    guide_negatives = torch.tensor(
        [
            # Masked for a0 (guide cos = 0.99 > 0.8).
            [0.99, 0.0, 0.0, math.sqrt(1 - 0.99**2)],
            # Masked for a1 (guide cos = 0.99 > 0.9).
            [0.0, 0.99, 0.0, math.sqrt(1 - 0.99**2)],
            # Masked for a2 (guide cos = 0.99 > 0.9).
            [0.0, 0.0, 0.99, math.sqrt(1 - 0.99**2)],
        ],
        dtype=torch.float64,
    )

    def run_ratio(strength: float) -> tuple[float, torch.Tensor]:
        a = anchors_data.clone().requires_grad_(True)
        p = positives_data.clone().requires_grad_(True)
        n = negatives_data.clone().requires_grad_(True)
        loss_fn = _make_loss(
            margin=0.0,
            hardness_mode="all_negatives" if strength > 0 else None,
            hardness_strength=strength,
        )
        loss_fn.temperature = 0.2
        loss_fn.contrast_anchors = False
        loss_fn.contrast_positives = False
        loss_fn.gather_across_devices = False
        loss_fn.guide = lambda feature: {"sentence_embedding": feature["guide_embedding"]}

        # Capture only anchor 0's loss by replacing CE with row-0 CE so
        # gradients reflect anchor 0 cleanly.
        real_ce = torch.nn.CrossEntropyLoss(reduction="none")
        captured: list[torch.Tensor] = []

        def row0_ce(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            captured.append(scores.detach().clone())
            return real_ce(scores, labels)[0]

        del loss_fn.cross_entropy_loss
        loss_fn.cross_entropy_loss = row0_ce

        loss = loss_fn(
            [
                {"sentence_embedding": a, "guide_embedding": guide_anchors},
                {"sentence_embedding": p, "guide_embedding": guide_positives},
                {"sentence_embedding": n, "guide_embedding": guide_negatives},
            ],
            labels=None,
        )
        loss.backward()
        assert captured[0][0, 3].item() == float("-inf")
        assert torch.all(n.grad[0] == 0.0)
        assert torch.isfinite(a.grad).all() and torch.isfinite(p.grad).all() and torch.isfinite(n.grad).all()
        # Ratio of gradient norm on harder negative p1 vs easier negative p2.
        ratio = (p.grad[1].norm() / p.grad[2].norm()).item()
        return ratio, captured[0]

    base_ratio, base_scores = run_ratio(strength=0.0)
    weighted_ratio, weighted_scores = run_ratio(strength=5.0)

    # Logit gap between harder (col 1) and easier (col 2) negative grows by
    # strength * (0.6 - 0.1) = 2.5.
    assert (weighted_scores[0, 1] - weighted_scores[0, 2]).item() == pytest.approx(
        (base_scores[0, 1] - base_scores[0, 2]).item() + 5.0 * (0.6 - 0.1)
    )
    assert weighted_ratio > base_ratio


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
@pytest.mark.parametrize("hardness_mode", ["hard_negatives", "in_batch_negatives", "all_negatives"])
def test_hardness_all_negatives_masked_has_no_nan(
    loss_class: type[GISTEmbedLoss] | type[CachedGISTEmbedLoss],
    stsb_bert_tiny_model: SentenceTransformer,
    hardness_mode: HardnessMode,
) -> None:
    """Verify masking every negative never yields NaN loss or gradients."""
    model = stsb_bert_tiny_model.to("cpu").eval()
    loss_fn = loss_class(model, guide=model, margin=0.05, hardness_mode=hardness_mode, hardness_strength=5.0)
    features = [model.preprocess(["A man is playing a guitar."]) for _ in range(3)]

    model.zero_grad()
    loss = loss_fn(features, labels=None)
    loss.backward()
    grads = gradients(model)

    assert loss.item() == 0.0
    assert all(torch.isfinite(grad).all() for grad in grads.values())


@pytest.mark.parametrize("hardness_mode", ["hard_negatives", "in_batch_negatives", "all_negatives"])
def test_gist_matches_mnrl_hardness_when_nothing_masked(
    stsb_bert_tiny_model: SentenceTransformer,
    hardness_mode: HardnessMode,
) -> None:
    """Verify unmasked GISTEmbedLoss matches MultipleNegativesRankingLoss.

    With ``contrast_anchors=False``, ``contrast_positives=False``, and a
    negative margin so the guide masks nothing, ``GISTEmbedLoss`` must
    reproduce ``MultipleNegativesRankingLoss`` loss and gradients for every
    ``hardness_mode``.
    """
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    columns = [
        ["anchor a", "anchor b", "anchor c", "anchor d"],
        ["positive a", "positive b", "positive c", "positive d"],
        ["negative a", "negative b", "negative c", "negative d"],
    ]
    labels = torch.zeros(4, dtype=torch.long)

    def run(loss_fn: torch.nn.Module) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad()
        loss = loss_fn([model.preprocess(col) for col in columns], labels)
        loss.backward()
        return loss.detach(), gradients(model)

    # Use margin=-10.0 so threshold = guided_sim + 10 > 1.0 masks nothing.
    gist_loss, gist_grads = run(
        loss_fn=GISTEmbedLoss(
            model,
            guide=model,
            temperature=0.05,
            margin_strategy="absolute",
            margin=-10.0,
            contrast_anchors=False,
            contrast_positives=False,
            hardness_mode=hardness_mode,
            hardness_strength=5.0,
        )
    )
    mnrl_loss, mnrl_grads = run(
        loss_fn=MultipleNegativesRankingLoss(
            model,
            scale=20.0,
            hardness_mode=hardness_mode,
            hardness_strength=5.0,
        )
    )

    assert_trained(gist_grads)
    assert gist_loss.item() == pytest.approx(mnrl_loss.item(), rel=1e-4, abs=1e-5)
    for name, grad in gist_grads.items():
        torch.testing.assert_close(grad, mnrl_grads[name], rtol=1e-4, atol=1e-5, msg=name)
