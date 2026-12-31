from __future__ import annotations

import math

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import KTupleLoss, MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.modules import BoW, Dense
from sentence_transformers.util import cos_sim, is_training_available, pairwise_dot_score


@pytest.mark.parametrize(("batch_size", "num_negatives"), [(1, 1), (4, 1), (4, 3)])
def test_k_tuple_matches_ranking_each_row_separately(batch_size: int, num_negatives: int) -> None:
    """A batch must give the same loss and gradients as ranking each query against its own candidates."""
    generator = torch.Generator().manual_seed(42)
    embeddings = [
        torch.randn(batch_size, 8, generator=generator, requires_grad=True) for _ in range(num_negatives + 2)
    ]
    loss = KTupleLoss(model=None, scale=2.0)
    reference = MultipleNegativesRankingLoss(model=None, scale=2.0)

    actual = loss.compute_loss_from_embeddings(embeddings, labels=None)
    expected = torch.stack(
        [
            reference.compute_loss_from_embeddings([column[i : i + 1] for column in embeddings], labels=None)
            for i in range(batch_size)
        ]
    ).mean()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, embeddings), torch.autograd.grad(expected, embeddings))


def test_k_tuple_requires_explicit_negatives() -> None:
    loss = KTupleLoss(model=None)
    with pytest.raises(ValueError, match="at least one negative"):
        loss.compute_loss_from_embeddings([torch.eye(2), torch.eye(2)], labels=None)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_k_tuple_rejects_invalid_scale(scale: float) -> None:
    with pytest.raises(ValueError, match="positive finite"):
        KTupleLoss(model=None, scale=scale)


def test_k_tuple_requires_pairwise_similarity() -> None:
    loss = KTupleLoss(model=None, similarity_fct=cos_sim)
    with pytest.raises(ValueError, match="one score per row"):
        loss.compute_loss_from_embeddings([torch.eye(2)] * 3, labels=None)


@pytest.mark.skipif(not is_training_available(), reason="Training requires datasets and accelerate")
def test_k_tuple_trainer_with_shared_positive(tmp_path) -> None:
    from datasets import Dataset

    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments

    # Both queries have the same correct answer. Each should see just the scores [1, 0, 0].
    dataset = Dataset.from_dict(
        {
            "query": ["red", "blue"],
            "positive": ["red blue", "red blue"],
            "negative_1": ["blue", "red"],
            "negative_2": ["green", "green"],
        }
    )
    projection = Dense(3, 3, bias=False, activation_function=None, init_weight=torch.eye(3))
    model = SentenceTransformer(modules=[BoW(["red", "blue", "green"]), projection], device="cpu")
    loss = KTupleLoss(model, scale=1.0, similarity_fct=pairwise_dot_score)
    trainer = SentenceTransformerTrainer(
        model=model,
        loss=loss,
        train_dataset=dataset,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path),
            max_steps=1,
            per_device_train_batch_size=2,
            use_cpu=True,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),
    )

    assert trainer.train().training_loss == pytest.approx(math.log1p(2 / math.e))
    assert not torch.equal(projection.linear.weight, torch.eye(3))
    assert loss.get_config_dict() == {"scale": 1.0, "similarity_fct": "pairwise_dot_score"}
