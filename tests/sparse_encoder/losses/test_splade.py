from __future__ import annotations

import logging

import pytest

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.losses import SparseMultipleNegativesRankingLoss, SpladeLoss


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "query_regularizer_weight is None"),
        (
            {"query_regularizer_weight": 5e-5, "use_document_regularizer_only": True},
            "query_regularizer_weight will be ignored",
        ),
    ],
    ids=["no_query_regularizer", "document_regularizer_only"],
)
def test_splade_loss_warns_through_the_module_logger(
    splade_bert_tiny_model: SparseEncoder, caplog: pytest.LogCaptureFixture, kwargs: dict, message: str
) -> None:
    """``logging.warning`` would install a handler on the root logger, turning a later ``logging.basicConfig``
    in the training script into a no-op, and ignore the level set on the ``sentence_transformers`` logger."""
    model = splade_bert_tiny_model
    with caplog.at_level(logging.WARNING):
        SpladeLoss(model, SparseMultipleNegativesRankingLoss(model), document_regularizer_weight=3e-5, **kwargs)

    records = [record for record in caplog.records if message in record.getMessage()]
    assert [record.name for record in records] == ["sentence_transformers.sparse_encoder.losses.splade"]
