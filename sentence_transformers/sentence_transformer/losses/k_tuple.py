from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sentence_transformers.base.losses.merged_forward import embed_columns
from sentence_transformers.sentence_transformer.model import SentenceTransformer
from sentence_transformers.util import pairwise_cos_sim, similarity_fct_name


class KTupleLoss(nn.Module):
    def __init__(
        self,
        model: SentenceTransformer,
        scale: float = 20.0,
        similarity_fct: Callable[[Tensor, Tensor], Tensor] = pairwise_cos_sim,
    ) -> None:
        """
        Rank each anchor's positive above its explicit negatives without using in-batch negatives.
        This is useful when several queries can share a correct answer. For each row, the loss
        applies cross entropy to the scaled similarities between the anchor and the candidates
        in that row, with the positive as the first candidate.

        Supply one column per negative, with the same number of negatives in every row.
        For training with in-batch negatives, see :class:`MultipleNegativesRankingLoss`.

        Args:
            model: The SentenceTransformer model to train.
            scale: Multiplier for the similarity scores, equal to the inverse temperature.
            similarity_fct: Pairwise similarity function that returns one score per row. Defaults
                to cosine similarity. For dot products, use ``util.pairwise_dot_score`` with ``scale=1.0``.

        Inputs:
            +-------------------------------------------------+--------+
            | Inputs                                          | Labels |
            +=================================================+========+
            | (anchor, positive, negative)                    | none   |
            +-------------------------------------------------+--------+
            | (anchor, positive, negative_1, ..., negative_k) | none   |
            +-------------------------------------------------+--------+

        Example:
            ::

                from datasets import Dataset
                from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
                from sentence_transformers.sentence_transformer.losses import KTupleLoss

                model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                train_dataset = Dataset.from_dict({
                    "query": ["I forgot my password.", "How do I reset my password?"],
                    "positive": ["Use the password reset link.", "Use the password reset link."],
                    "negative_1": ["Change your username.", "Update your email address."],
                    "negative_2": ["Delete your account.", "Sign out of all devices."],
                })
                trainer = SentenceTransformerTrainer(model=model, train_dataset=train_dataset, loss=KTupleLoss(model))
                trainer.train()
        """
        super().__init__()
        if not 0 < scale < math.inf:
            raise ValueError(f"scale must be a positive finite number, got {scale}.")
        self.model = model
        self.scale = scale
        self.similarity_fct = similarity_fct

    def forward(self, sentence_features: Iterable[dict[str, Tensor]], labels: Tensor | None = None) -> Tensor:
        embeddings = embed_columns(self.model, sentence_features)
        return self.compute_loss_from_embeddings(embeddings, labels)

    def compute_loss_from_embeddings(self, embeddings: list[Tensor], labels: Tensor | None = None) -> Tensor:
        if len(embeddings) < 3:
            raise ValueError("KTupleLoss requires an anchor, a positive and at least one negative per row.")

        anchor = embeddings[0]
        scores = torch.stack([self.similarity_fct(anchor, candidate) for candidate in embeddings[1:]], dim=1)
        if scores.shape != (anchor.size(0), len(embeddings) - 1):
            raise ValueError(
                "similarity_fct must return one score per row. Use a pairwise function like pairwise_cos_sim."
            )

        # Each row's positive is in column zero, regardless of its position in the batch.
        targets = torch.zeros(anchor.size(0), dtype=torch.long, device=scores.device)
        return F.cross_entropy(scores * self.scale, targets)

    def get_config_dict(self) -> dict[str, Any]:
        return {"scale": self.scale, "similarity_fct": similarity_fct_name(self.similarity_fct)}
