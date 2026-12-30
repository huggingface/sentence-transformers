from __future__ import annotations

import pytest
import torch
from datasets import Dataset

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.losses import RetroMAELoss
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

TINY_MODEL = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
TEXTS = [
    "the quick brown fox jumps over the lazy dog",
    "a masked auto encoder forces the sentence embedding to carry information",
    "short text",
    "retrieval oriented pre training with an aggressively masked decoder",
]


@pytest.fixture()
def cls_model() -> SentenceTransformer:
    transformer = Transformer(TINY_MODEL)
    pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[transformer, pooling], device="cpu")


def _features(model: SentenceTransformer) -> dict:
    return model.tokenize(TEXTS)


def test_returns_finite_loss_components(cls_model: SentenceTransformer) -> None:
    loss = RetroMAELoss(cls_model)
    out = loss([_features(cls_model)], None)
    assert set(out) == {"encoder_mlm", "decoder_mlm"}
    assert all(torch.isfinite(v) and v > 0 for v in out.values())

    dup = RetroMAELoss(cls_model, bow_loss_weight=0.5)
    assert set(dup([_features(cls_model)], None)) == {"encoder_mlm", "decoder_mlm", "bow"}


def test_gradients_reach_encoder_and_decoder(cls_model: SentenceTransformer) -> None:
    loss = RetroMAELoss(cls_model, bow_loss_weight=1.0)
    sum(loss([_features(cls_model)], None).values()).backward()
    encoder = cls_model.transformers_model
    assert encoder.encoder.layer[0].attention.self.query.weight.grad.abs().sum() > 0
    assert loss.decoder_layer.q_proj.weight.grad.abs().sum() > 0
    # the word embeddings are shared with the loss' MLM head and are not duplicated
    assert loss.mlm_head.embeddings is encoder.get_input_embeddings()
    assert sum(p.numel() for p in loss.parameters()) > 0


def test_encoder_masking_invariants(cls_model: SentenceTransformer) -> None:
    loss = RetroMAELoss(cls_model, encoder_mask_ratio=0.5)
    features = _features(cls_model)
    ids, attn = features["input_ids"], features["attention_mask"]
    special = loss._is_special(ids, attn)
    for _ in range(20):
        masked, labels = loss.mask_encoder_inputs(ids, special)
        chosen = labels != -100
        assert not (chosen & special).any(), "special/padding tokens must never be masked"
        assert chosen.any(dim=1).all(), "every text has at least one masked token"
        assert torch.equal(labels[chosen], ids[chosen])
        assert torch.equal(masked[~chosen], ids[~chosen])


def test_invalid_arguments(cls_model: SentenceTransformer) -> None:
    with pytest.raises(ValueError, match="encoder_mask_ratio"):
        RetroMAELoss(cls_model, encoder_mask_ratio=1.0)
    with pytest.raises(ValueError, match="decoder_mask_ratio"):
        RetroMAELoss(cls_model, decoder_mask_ratio=0.0)
    with pytest.raises(ValueError, match="bow_loss_weight"):
        RetroMAELoss(cls_model, bow_loss_weight=-1)


def test_too_long_sequence_raises(cls_model: SentenceTransformer) -> None:
    loss = RetroMAELoss(cls_model, max_decoder_length=4)
    with pytest.raises(ValueError, match="max_decoder_length"):
        loss([_features(cls_model)], None)


def test_trainer_reduces_loss(cls_model: SentenceTransformer, tmp_path) -> None:
    torch.manual_seed(0)
    loss = RetroMAELoss(cls_model)
    dataset = Dataset.from_dict({"text": TEXTS * 8})
    from sentence_transformers import SentenceTransformerTrainingArguments

    args = SentenceTransformerTrainingArguments(
        output_dir=str(tmp_path),
        num_train_epochs=8,
        per_device_train_batch_size=8,
        learning_rate=5e-4,
        report_to="none",
        logging_steps=1,
        use_cpu=True,
    )
    trainer = SentenceTransformerTrainer(model=cls_model, args=args, train_dataset=dataset, loss=loss)
    trainer.train()
    history = [h for h in trainer.state.log_history if "loss" in h]
    assert history[-1]["loss"] < history[0]["loss"]
    # Only the encoder is saved, and it can be reloaded
    cls_model.save(str(tmp_path / "model"))
    assert SentenceTransformer(str(tmp_path / "model"), device="cpu").encode(TEXTS).shape[0] == len(TEXTS)
