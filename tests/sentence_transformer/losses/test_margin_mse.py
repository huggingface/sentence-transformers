from __future__ import annotations

import pytest
import torch
from datasets import Dataset

from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.losses import MarginMSELoss
from sentence_transformers.sentence_transformer.modules import Pooling, WordEmbeddings
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer


def _tiny_model() -> SentenceTransformer:
    vocab = ["query", "pos", "neg", "neg2", "other"]
    word_embeddings = WordEmbeddings(
        tokenizer=WhitespaceTokenizer(vocab=vocab),
        embedding_weights=torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.8, 0.2, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.2, 0.8, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        ),
        update_embeddings=True,
    )
    pooling = Pooling(word_embeddings.get_embedding_dimension())
    return SentenceTransformer(modules=[word_embeddings, pooling], device="cpu")


@pytest.mark.parametrize(
    "label_dtype", [torch.int64, torch.uint8, torch.bool, torch.float64, torch.float32, torch.bfloat16]
)
@pytest.mark.parametrize("num_negs", [1, 2])
@pytest.mark.parametrize("raw_scores", [False, True])
def test_margin_mse_loss_casts_labels_before_subtraction(label_dtype, num_negs, raw_scores):
    """MarginMSELoss must cast labels to at least float32 before raw-score subtraction."""

    class DummyModel:
        pass

    loss_fn = MarginMSELoss(model=DummyModel())
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    pos = torch.tensor([[2.0, 0.0], [0.0, 3.0]], dtype=torch.float32)
    negs = [torch.tensor([[0.5, 0.0], [0.0, 1.0]], dtype=torch.float32)]
    if num_negs == 2:
        negs.append(torch.tensor([[1.0, 0.0], [0.0, 0.5]], dtype=torch.float32))

    if raw_scores:
        # Include a negative margin (1 - 3 = -2) to catch uint8 wrap-around (254) and bool subtraction error.
        if label_dtype is torch.bool:
            raw = [[False, True], [True, False]] if num_negs == 1 else [[False, True, True], [True, False, True]]
        else:
            raw = [[1, 3], [5, 2]] if num_negs == 1 else [[1, 3, 2], [5, 2, 1]]
        labels = torch.tensor(raw, dtype=label_dtype)
    else:
        if label_dtype is torch.bool:
            margin = [False, True] if num_negs == 1 else [[False, True], [True, False]]
        else:
            margin = [2, 4] if num_negs == 1 else [[2, 1], [4, 5]]
        labels = torch.tensor(margin, dtype=label_dtype)

    loss = loss_fn.compute_loss_from_embeddings([query, pos, *negs], labels)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)

    expected_loss = loss_fn.compute_loss_from_embeddings([query, pos, *negs], labels.to(torch.float32))
    assert torch.allclose(loss, expected_loss)


def test_margin_mse_loss_does_not_downcast_labels_for_bfloat16_similarity():
    """A custom similarity_fct returning bfloat16 must not downcast float32 teacher labels."""

    class DummyModel:
        pass

    def bf16_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a * b).sum(dim=-1).to(torch.bfloat16)

    loss_fn = MarginMSELoss(model=DummyModel(), similarity_fct=bf16_dot)
    query = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    pos = torch.tensor([[2.0, 0.0]], dtype=torch.float32)
    neg = torch.tensor([[0.5, 0.0]], dtype=torch.float32)
    labels = torch.tensor([1.00390625], dtype=torch.float32)

    loss = loss_fn.compute_loss_from_embeddings([query, pos, neg], labels)
    assert loss.dtype == torch.float32
    expected = torch.nn.functional.mse_loss(torch.tensor([[1.5]], dtype=torch.float32), labels.unsqueeze(1))
    assert torch.allclose(loss, expected)


def test_margin_mse_loss_preserves_float64_prediction_dtype():
    """When the student similarity scores are float64, MarginMSELoss keeps float64."""

    class DummyModel:
        pass

    loss_fn = MarginMSELoss(model=DummyModel())
    query = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    pos = torch.tensor([[2.0, 0.0]], dtype=torch.float64)
    neg = torch.tensor([[0.5, 0.0]], dtype=torch.float64)
    labels = torch.tensor([1.0], dtype=torch.float64)

    loss = loss_fn.compute_loss_from_embeddings([query, pos, neg], labels)
    assert loss.dtype == torch.float64


def test_margin_mse_loss_trainer_with_float64_labels(tmp_path):
    """SentenceTransformerTrainer with float64 labels must keep MarginMSELoss in float32."""
    model = _tiny_model()
    dataset = Dataset.from_dict(
        {
            "query": ["query", "query"],
            "pos": ["pos", "pos"],
            "neg": ["neg", "neg2"],
            "label": [4.0, 2.0],
        }
    ).with_format("torch")
    dataset = dataset.map(lambda row: {"label": row["label"].to(torch.float64)})

    observed_dtypes = []
    loss_fn = MarginMSELoss(model)
    orig_forward = loss_fn.forward

    def spy_forward(sentence_features, labels):
        out = orig_forward(sentence_features, labels)
        observed_dtypes.append((labels.dtype, out.dtype))
        return out

    loss_fn.forward = spy_forward

    args = SentenceTransformerTrainingArguments(
        output_dir=str(tmp_path),
        num_train_epochs=1,
        per_device_train_batch_size=2,
        report_to="none",
        use_cpu=True,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=loss_fn,
    )
    output = trainer.train()
    assert observed_dtypes
    assert all(out_dt == torch.float32 for _, out_dt in observed_dtypes)
    assert torch.isfinite(torch.tensor(output.training_loss))
