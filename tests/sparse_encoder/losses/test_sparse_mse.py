from __future__ import annotations

import pytest
import torch

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.losses import CachedSpladeLoss, CSRLoss, SparseMSELoss, SpladeLoss


class _EmbeddingTable(torch.nn.Module):
    def __init__(self, embeddings: torch.Tensor) -> None:
        super().__init__()
        self.embeddings = torch.nn.Parameter(embeddings)

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
        embeddings = self.embeddings[features["input_ids"].squeeze(1)]
        # Give CSRLoss a perfect reconstruction so its loss and gradients come from distillation.
        return {
            "sentence_embedding": embeddings,
            "sentence_embedding_backbone": embeddings,
            "decoded_embedding_k": embeddings,
            "decoded_embedding_4k": embeddings,
            "decoded_embedding_aux": None,
            "decoded_embedding_k_pre_bias": embeddings,
        }


@pytest.mark.parametrize(
    ("wrapper_class", "wrapper_kwargs"),
    [
        pytest.param(SpladeLoss, {"document_regularizer_weight": 0.0, "query_regularizer_weight": 0.0}, id="splade"),
        pytest.param(
            CachedSpladeLoss,
            {"document_regularizer_weight": 0.0, "query_regularizer_weight": 0.0, "mini_batch_size": 2},
            id="cached_splade",
        ),
        pytest.param(CSRLoss, {"gamma": 1.0}, id="csr"),
    ],
)
@pytest.mark.parametrize("per_column", [False, True], ids=["broadcast_labels", "per_column_labels"])
@pytest.mark.parametrize("match", [False, True], ids=["different_embeddings", "equal_embeddings"])
def test_sparse_mse_wrappers_match_standalone(
    wrapper_class: type[SpladeLoss] | type[CSRLoss],
    wrapper_kwargs: dict[str, float | int],
    per_column: bool,
    match: bool,
) -> None:
    shared_targets = torch.tensor([[0.0, 2.0], [3.0, 0.0], [0.0, 5.0], [7.0, 0.0]], dtype=torch.float32)
    second_targets = shared_targets.flip(dims=(1,)) if per_column else shared_targets
    column_targets = torch.stack((shared_targets, second_targets), dim=1)
    labels = column_targets if per_column else shared_targets
    errors = (
        torch.zeros_like(column_targets)
        if match
        else torch.arange(1.0, 17.0, dtype=column_targets.dtype).reshape_as(column_targets)
    )
    model = _EmbeddingTable((column_targets + errors).reshape(8, 2))
    features = [{"input_ids": column} for column in torch.arange(8).reshape(4, 2).split(1, dim=1)]
    labels.requires_grad_()

    standalone = SparseMSELoss(model)
    reference = standalone(features, labels)
    reference.backward()
    reference_gradient = model.embeddings.grad.clone()
    model.zero_grad()

    wrapped = wrapper_class(model, SparseMSELoss(model), **wrapper_kwargs)
    components = wrapped(features, labels)
    total = sum(components.values())
    total.backward()

    # Mean of the squares of 1 through 16, or zero when embeddings match exactly.
    expected = shared_targets.new_tensor(0.0 if match else 93.5)
    torch.testing.assert_close(components["base_loss"], expected, rtol=0, atol=0)
    torch.testing.assert_close(total, reference, rtol=0, atol=0)
    torch.testing.assert_close(model.embeddings.grad, reference_gradient, rtol=0, atol=0)
    torch.testing.assert_close(model.embeddings.grad, errors.reshape_as(model.embeddings) / 8, rtol=0, atol=0)
    assert labels.grad is None


def test_sparse_mse_load_projection(splade_bert_tiny_model: SparseEncoder, tmp_path) -> None:
    """SparseMSELoss inherits load_projection, which must size the projection from the SparseEncoder's dimension."""
    student_dim = splade_bert_tiny_model.get_embedding_dimension()
    source = SparseMSELoss(splade_bert_tiny_model)
    source.projection = torch.nn.Linear(student_dim, 8, device=splade_bert_tiny_model.device)
    source.save_projection(tmp_path / "proj.safetensors")

    loss = SparseMSELoss(splade_bert_tiny_model)
    loss.load_projection(tmp_path / "proj.safetensors")

    torch.testing.assert_close(loss.projection.state_dict(), source.projection.state_dict(), rtol=0, atol=0)
