from __future__ import annotations

import pytest
import torch
from datasets import Dataset

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder import SparseEncoderTrainer, SparseEncoderTrainingArguments
from sentence_transformers.sparse_encoder.losses import SparseMSELoss, SpladeLoss


@pytest.mark.parametrize("per_column", [False, True], ids=["broadcast", "per_column"])
def test_splade_sparse_mse_matches_teacher(splade_bert_tiny_model: SparseEncoder, per_column: bool, tmp_path) -> None:
    model = splade_bert_tiny_model.cpu()
    first = ["A cat sleeps.", "The old car."]
    second = ["A kitten naps.", "An old vehicle."] if per_column else first
    labels = model.encode(first, convert_to_sparse_tensor=False)
    if per_column:
        labels = torch.stack([labels, model.encode(second, convert_to_sparse_tensor=False)], dim=1)

    trainer = SparseEncoderTrainer(
        model=model,
        args=SparseEncoderTrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none"),
        eval_dataset=Dataset.from_dict({"first": first, "second": second, "label": labels.tolist()}),
        loss=SpladeLoss(model, SparseMSELoss(model), document_regularizer_weight=0.0, query_regularizer_weight=0.0),
    )
    assert trainer.evaluate()["eval_loss"] == pytest.approx(0.0, abs=1e-8)


def test_sparse_mse_load_projection(splade_bert_tiny_model: SparseEncoder, tmp_path) -> None:
    """SparseMSELoss inherits load_projection, which must size the projection from the SparseEncoder's dimension."""
    student_dim = splade_bert_tiny_model.get_embedding_dimension()
    source = SparseMSELoss(splade_bert_tiny_model)
    source.projection = torch.nn.Linear(student_dim, 8, device=splade_bert_tiny_model.device)
    source.save_projection(tmp_path / "proj.safetensors")

    loss = SparseMSELoss(splade_bert_tiny_model)
    loss.load_projection(tmp_path / "proj.safetensors")

    torch.testing.assert_close(loss.projection.state_dict(), source.projection.state_dict(), rtol=0, atol=0)
