from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor

from sentence_transformers import util
from sentence_transformers.base.losses.gradcache import CachedLossMixin
from sentence_transformers.sentence_transformer.losses.cosent import CoSENTLoss
from sentence_transformers.sentence_transformer.model import SentenceTransformer


class CachedCoSENTLoss(CachedLossMixin, CoSENTLoss):
    def __init__(
        self,
        model: SentenceTransformer,
        scale: float = 20.0,
        similarity_fct=util.pairwise_cos_sim,
        mini_batch_size: int = 32,
    ) -> None:
        """
        Train with :class:`CoSENTLoss` when the full batch of sentence pairs does not fit in memory.
        Gradient caching encodes each column in mini-batches and replays them during backward,
        trading an extra forward pass for lower activation memory. All pairs in the original
        batch still participate in the same ranking loss, including pairs in different mini-batches.

        Args:
            model: Sentence Transformer to train.
            scale: Multiplier for the similarity scores.
            similarity_fct: Function returning one similarity score per sentence pair.
            mini_batch_size: Maximum number of sentences per encoder forward pass.
        """
        super().__init__(model, scale, similarity_fct)
        if mini_batch_size < 1:
            raise ValueError("mini_batch_size must be positive.")
        self.mini_batch_size = mini_batch_size

    def forward(self, sentence_features: Iterable[dict[str, Tensor]], labels: Tensor) -> Tensor:
        return self.forward_cached(sentence_features, labels)

    def calculate_loss(
        self, reps: list[list[Tensor]], labels: Tensor | None = None, *, with_backward: bool = False
    ) -> Tensor:
        if labels is None:
            raise ValueError("CachedCoSENTLoss requires a similarity label for each pair.")
        loss = self.compute_loss_from_embeddings([torch.cat(column) for column in reps], labels)
        if with_backward:
            loss.backward()
            return loss.detach()
        return loss

    def get_config_dict(self) -> dict[str, Any]:
        return {**super().get_config_dict(), "mini_batch_size": self.mini_batch_size}
