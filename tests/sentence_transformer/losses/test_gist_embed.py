from __future__ import annotations

import math

import pytest
import torch
from datasets import Dataset

import sentence_transformers.sentence_transformer.losses.gist_embed as ge
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.losses import CachedGISTEmbedLoss, GISTEmbedLoss
from sentence_transformers.sentence_transformer.modules import Router, StaticEmbedding
from sentence_transformers.util import batch_to_device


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


def test_static_embedding_model_is_guided_by_the_input_texts(
    static_embedding_model: SentenceTransformer, stsb_bert_tiny_model: SentenceTransformer
) -> None:
    """StaticEmbedding features are a flat token stream plus offsets. The guide must still see one text per
    row, including for empty texts, whose offset equals that of the next text."""
    columns = [
        ["what is a cat", "", "how do planes fly", "capital of france"],
        ["a cat is a small pet", "an empty query", "wings create lift", ""],
    ]
    model, guide = static_embedding_model, stsb_bert_tiny_model
    loss_fn = GISTEmbedLoss(model, guide)
    loss = loss_fn([batch_to_device(model.preprocess(column), model.device) for column in columns], labels=None)
    loss.backward()

    # The same loss, but with guide embeddings computed directly from the texts.
    reference_fn = _make_loss(margin=0.0)
    reference_fn.gather_across_devices = False
    reference_fn.guide = lambda feature: {"sentence_embedding": feature["guide_embedding"]}
    features = [
        {
            "sentence_embedding": model.encode(column, convert_to_tensor=True),
            "guide_embedding": guide.encode(column, convert_to_tensor=True),
        }
        for column in columns
    ]
    reference = reference_fn(features, labels=None)

    assert loss.item() == pytest.approx(reference.item(), rel=1e-4)
    assert model[0].embedding.weight.grad.abs().sum() > 0


def test_static_embedding_model_trains(
    static_embedding_model: SentenceTransformer, stsb_bert_tiny_model: SentenceTransformer, tmp_path
) -> None:
    model = static_embedding_model
    before = model[0].embedding.weight.detach().clone()
    dataset = Dataset.from_dict(
        {
            "anchor": ["what is a cat", "how do planes fly", "capital of france", "who wrote hamlet"],
            "positive": ["a cat is a small pet", "wings create lift", "paris", "william shakespeare"],
        }
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=4, report_to="none"
        ),
        train_dataset=dataset,
        loss=GISTEmbedLoss(model, guide=stsb_bert_tiny_model),
    )
    trainer.train()

    assert not torch.equal(before, model[0].embedding.weight.detach().to(before.device))


@pytest.mark.parametrize("static_route", ["query", "document"])
def test_rejects_static_embedding_behind_a_router(
    static_embedding: StaticEmbedding, stsb_bert_tiny_model: SentenceTransformer, static_route: str
) -> None:
    """The model's tokenizer comes from only one of the routes, so it cannot decode the features of both."""
    routes = {"query_modules": list(stsb_bert_tiny_model), "document_modules": list(stsb_bert_tiny_model)}
    routes[f"{static_route}_modules"] = [static_embedding]
    model = SentenceTransformer(modules=[Router.for_query_document(**routes)])
    with pytest.raises(ValueError, match="not compatible with a Router that contains a StaticEmbedding"):
        GISTEmbedLoss(model, guide=stsb_bert_tiny_model)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_self_pairs_are_excluded_when_guide_scores_tie(loss_class, stsb_bert_tiny_model) -> None:
    model = stsb_bert_tiny_model.to("cpu").eval()
    loss_fn = loss_class(model, guide=model)
    features = [model.preprocess(["A man is playing a guitar."]) for _ in range(2)]

    loss = loss_fn(features, labels=None)
    loss.backward()

    assert loss.item() == 0.0
