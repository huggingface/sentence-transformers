from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any, Literal

import torch
from torch import Tensor, nn
from transformers import PreTrainedTokenizerBase

from sentence_transformers.base.losses.merged_forward import embed_columns
from sentence_transformers.sentence_transformer.model import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import StaticEmbedding
from sentence_transformers.util import all_gather_with_grad, batch_to_device, get_rank

logger = logging.getLogger(__name__)

_VALID_HARDNESS_MODES = {None, "in_batch_negatives", "hard_negatives", "all_negatives"}


def _validate_hardness_params(
    hardness_mode: Literal["in_batch_negatives", "hard_negatives", "all_negatives"] | None,
    hardness_strength: float,
    log: logging.Logger,
) -> None:
    """Validate ``hardness_mode`` and ``hardness_strength`` parameters."""
    if hardness_mode not in _VALID_HARDNESS_MODES:
        raise ValueError(f"hardness_mode must be one of {_VALID_HARDNESS_MODES}, got {hardness_mode!r}")
    if hardness_strength < 0.0:
        raise ValueError("hardness_strength must be non-negative.")
    if hardness_mode is not None and hardness_strength == 0.0:
        log.warning(
            "hardness_mode=%r is set but hardness_strength=0.0, so hardness weighting has no "
            "effect. Set hardness_strength to a positive value to enable hardness weighting.",
            hardness_mode,
        )


def _hardness_penalty(sim_mat: Tensor, eligible_mask: Tensor | None, hardness_strength: float) -> Tensor:
    # Zero out ineligible and guide-masked (-inf) entries before scaling so
    # masked false negatives stay -inf and never produce NaN via 0 * -inf.
    active_mask = torch.isfinite(sim_mat) if eligible_mask is None else (eligible_mask & torch.isfinite(sim_mat))
    return torch.where(active_mask, sim_mat.detach(), sim_mat.new_zeros(())) * hardness_strength


def _scale_and_apply_hardness(
    score_blocks: list[Tensor],
    *,
    temperature: float,
    hardness_mode: Literal["in_batch_negatives", "hard_negatives", "all_negatives"] | None,
    hardness_strength: float,
    positive_mask: Tensor,
    num_negatives: int,
) -> Tensor:
    """Scale GIST score blocks and optionally add stop-grad hardness penalties.

    ``score_blocks`` is ordered as
    ``[ap_sim, (aa_sim?), (pp_sim?), an_sim_1, ..., an_sim_k]``, where false
    negatives are already masked to ``-inf`` by the guide model. Hardness
    penalties apply only to unmasked anchor-candidate negatives (``ap_sim``
    and ``an_sim_*``), leaving the true positive, guide-masked entries, and
    same-side contrasts (``aa_sim``, ``pp_sim``) untouched, matching
    :class:`MultipleNegativesRankingLoss`.
    """
    if hardness_mode is None or hardness_strength == 0.0 or (hardness_mode == "hard_negatives" and num_negatives == 0):
        return torch.cat(score_blocks, dim=1) / temperature

    scaled_blocks = [block / temperature for block in score_blocks]

    # Block 0 is always anchor-positive (ap_sim); off-diagonal entries are
    # in-batch negatives.
    if hardness_mode in ("in_batch_negatives", "all_negatives"):
        scaled_blocks[0] = scaled_blocks[0] + _hardness_penalty(
            sim_mat=score_blocks[0],
            eligible_mask=~positive_mask,
            hardness_strength=hardness_strength,
        )

    # Trailing ``num_negatives`` blocks are anchor-negative (an_sim) matrices.
    if num_negatives > 0:
        if hardness_mode == "hard_negatives":
            an_eligible_mask: Tensor | None = positive_mask
        elif hardness_mode == "in_batch_negatives":
            an_eligible_mask = ~positive_mask
        else:
            # "all_negatives": every unmasked anchor-negative is eligible.
            an_eligible_mask = None

        an_start = len(score_blocks) - num_negatives
        for idx in range(an_start, len(score_blocks)):
            scaled_blocks[idx] = scaled_blocks[idx] + _hardness_penalty(
                sim_mat=score_blocks[idx],
                eligible_mask=an_eligible_mask,
                hardness_strength=hardness_strength,
            )

    return torch.cat(scaled_blocks, dim=1)


class GISTEmbedLoss(nn.Module):
    def __init__(
        self,
        model: SentenceTransformer,
        guide: SentenceTransformer,
        temperature: float = 0.01,
        margin_strategy: Literal["absolute", "relative"] = "absolute",
        margin: float = 0.0,
        contrast_anchors: bool = True,
        contrast_positives: bool = True,
        gather_across_devices: bool = False,
        hardness_mode: Literal["in_batch_negatives", "hard_negatives", "all_negatives"] | None = None,
        hardness_strength: float = 0.0,
    ) -> None:
        """
        This loss is used to train a SentenceTransformer model using the GISTEmbed algorithm.
        It takes a model and a guide model as input, and uses the guide model to guide the
        in-batch negative sample selection. The cosine similarity is used to compute the loss
        and the temperature parameter is used to scale the cosine similarities.

        You can apply different false-negative filtering strategies to discard hard negatives that are too similar to
        the positive. Two strategies are supported:

            - "absolute": Discards negatives whose similarity score is greater than ``positive_score - margin``.
            - "relative": Discards negatives whose similarity score is greater than ``positive_score - abs(positive_score) * margin``.

        Args:
            model: SentenceTransformer model based on a `transformers` model.
            guide: SentenceTransformer model to guide the in-batch negative sample selection.
                Its parameters are frozen unless shared with ``model``.
            temperature: Temperature parameter to scale the cosine similarities. Inverse of the ``scale`` parameter
                in :class:`MultipleNegativesRankingLoss`.
            margin_strategy: Strategy used for false negative filtering. One of {"absolute", "relative"}.
            margin: The margin value for filtering negatives. Defaults to 0.0, together with the "absolute" strategy,
                this only removes negatives that are more similar to the query than the positive is to the query.
            contrast_anchors: If True, include anchor-anchor pairs in the loss computation, resulting in the embeddings
                of the anchors being pushed further apart. Defaults to True, following the original GISTEmbed paper.
            contrast_positives: If True, include positive-positive pairs in the loss computation, resulting in the embeddings
                of the positives being pushed further apart. Defaults to True, following the original GISTEmbed paper,
                but setting to False may yield better results in some retrieval tasks.
            gather_across_devices: If True, gather the embeddings across all devices before computing the loss.
                Recommended when training on multiple GPUs, as it allows for larger batch sizes, but it may slow down
                training due to communication overhead, and can potentially lead to out-of-memory errors.
            hardness_mode: Strategy for applying hardness weighting. ``None``
                (default) disables hardness weighting entirely. Options:

                - ``"in_batch_negatives"``: Adds
                  ``hardness_strength * stop_grad(cos_sim)`` to every in-batch
                  negative logit inside the softmax; see
                  `Lan et al. 2025 <https://huggingface.co/papers/2503.04812>`_
                  (Eq. 5). In-batch negatives are all positives and hard
                  negatives from other samples in the batch. Works with all
                  data formats including pairs-only.
                - ``"hard_negatives"``: Applies
                  ``hardness_strength * stop_grad(cos_sim)`` only to the logits
                  of explicit hard negatives, leaving in-batch negatives
                  unpenalized. Only active when explicit negatives are
                  provided. As used in
                  `Schechter Vera et al. 2025 <https://huggingface.co/papers/2509.20354>`_
                  (EmbeddingGemma).
                - ``"all_negatives"``: Applies
                  ``hardness_strength * stop_grad(cos_sim)`` to every negative
                  logit, both in-batch negatives and explicit hard negatives,
                  leaving only the positive unpenalized. Combines the effect of
                  ``"in_batch_negatives"`` and ``"hard_negatives"``.

                Applied after the guide model masks false negatives, so
                guide-masked entries remain ``-inf``; anchor-anchor and
                positive-positive contrasts (``contrast_anchors``,
                ``contrast_positives``) are left unpenalized, matching
                :class:`MultipleNegativesRankingLoss`.
            hardness_strength: Strength of the hardness weighting. The meaning
                depends on ``hardness_mode``:

                - For ``"in_batch_negatives"``: acts as ``alpha`` in the
                  hardness penalty;
                  `Lan et al. 2025 <https://huggingface.co/papers/2503.04812>`_
                  uses 9.
                - For ``"hard_negatives"``: acts as ``alpha`` in the hardness
                  penalty;
                  `Schechter Vera et al. 2025 <https://huggingface.co/papers/2509.20354>`_
                  uses 5.

                Must be non-negative. Ignored when ``hardness_mode`` is
                ``None``.

        References:
            - For further details, see: https://huggingface.co/papers/2402.16829

        Requirements:
            1. (anchor, positive, negative) triplets
            2. (anchor, positive) pairs

        Inputs:
            +---------------------------------------+--------+
            | Inputs                                | Labels |
            +=======================================+========+
            | (anchor, positive, negative) triplets | none   |
            +---------------------------------------+--------+
            | (anchor, positive) pairs              | none   |
            +---------------------------------------+--------+

        Recommendations:
            - Use ``BatchSamplers.NO_DUPLICATES`` (:class:`docs <sentence_transformers.base.sampler.BatchSamplers>`) to
              ensure that no in-batch negatives are duplicates of the anchor or positive samples.

        Relations:
            - :class:`MultipleNegativesRankingLoss` is similar to this loss, but it does not use
              a guide model to guide the in-batch negative sample selection. `GISTEmbedLoss` yields
              a stronger training signal at the cost of some training overhead.

        Example:
            ::

                from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
                from sentence_transformers.sentence_transformer.losses import GISTEmbedLoss
                from datasets import Dataset

                model = SentenceTransformer("microsoft/mpnet-base")
                guide = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                train_dataset = Dataset.from_dict({
                    "anchor": ["It's nice weather outside today.", "He drove to work."],
                    "positive": ["It's so sunny.", "He took the car to the office."],
                })
                loss = GISTEmbedLoss(model, guide)

                trainer = SentenceTransformerTrainer(
                    model=model,
                    train_dataset=train_dataset,
                    loss=loss,
                )
                trainer.train()
        """
        super().__init__()
        self.model = model
        self.guide = guide
        self.temperature = temperature
        self.similarity_fct = nn.CosineSimilarity(dim=-1)
        if not hasattr(model, "tokenizer") or not hasattr(guide, "tokenizer"):
            raise ValueError("Both the training model and the guiding model must have a tokenizer attribute.")
        if not isinstance(model.tokenizer, PreTrainedTokenizerBase) or not isinstance(
            guide.tokenizer, PreTrainedTokenizerBase
        ):
            raise ValueError(
                "Both the training model and the guiding model must use a PreTrainedTokenizer from transformers."
            )
        self.must_retokenize = (
            model.tokenizer.get_vocab() != guide.tokenizer.get_vocab() or guide.max_seq_length < model.max_seq_length
        )
        if self.must_retokenize:
            self.tokenizer = self.model.tokenizer

            if isinstance(self.model[0], StaticEmbedding):
                raise ValueError(
                    "If we must retokenize because the guide model has a different tokenizer, "
                    "then the Sentence Transformer model must not be based on a StaticEmbedding."
                )

        if margin_strategy not in ("absolute", "relative"):
            raise ValueError("margin_strategy must be 'absolute' or 'relative'.")
        self.margin_strategy = margin_strategy
        self.margin = margin
        self.contrast_anchors = contrast_anchors
        self.contrast_positives = contrast_positives
        self.gather_across_devices = gather_across_devices
        _validate_hardness_params(
            hardness_mode=hardness_mode,
            hardness_strength=hardness_strength,
            log=logger,
        )
        self.hardness_mode = hardness_mode
        self.hardness_strength = hardness_strength
        self.cross_entropy_loss = nn.CrossEntropyLoss()

        model_parameters = {id(parameter) for parameter in model.parameters()}
        for parameter in guide.parameters():
            if id(parameter) not in model_parameters:
                parameter.requires_grad_(False)

    def sim_matrix(self, embed1: Tensor, embed2: Tensor) -> Tensor:
        return self.similarity_fct(embed1.unsqueeze(1), embed2.unsqueeze(0))

    def forward(self, sentence_features: Iterable[dict[str, Tensor]], labels: Tensor) -> Tensor:
        sentence_features = list(sentence_features)
        # Run the guide on shallow copies: it writes its outputs into the features it is given, and
        # loss decorators like MatryoshkaLoss reuse the dicts the model filled.
        guide_features = [dict(sentence_feature) for sentence_feature in sentence_features]
        embeddings = embed_columns(self.model, sentence_features)
        with torch.no_grad():
            if self.must_retokenize:
                guide_features = []
                for sentence_feature in sentence_features:
                    input_ids = sentence_feature["input_ids"]
                    if "cu_seq_lens_q" in sentence_feature:
                        flat_input_ids = input_ids[0].tolist()
                        cu_seq_lens = sentence_feature["cu_seq_lens_q"].tolist()
                        input_ids = [
                            flat_input_ids[start:end] for start, end in zip(cu_seq_lens[:-1], cu_seq_lens[1:])
                        ]
                    decoded = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)
                    guide_features.append(batch_to_device(self.guide.preprocess(decoded), self.guide.device))

            guide_embeddings = embed_columns(self.guide, guide_features)

        negative = None
        negative_guide = None

        if len(embeddings) == 2:
            anchor, positive = embeddings
            anchor_guide, positive_guide = guide_embeddings
        elif len(embeddings) == 3:
            anchor, positive, negative = embeddings
            anchor_guide, positive_guide, negative_guide = guide_embeddings
        else:
            raise ValueError(f"Expected 2 or 3 embeddings, got {len(embeddings)}")
        batch_size = anchor.size(0)
        offset = 0
        all_anchor, all_anchor_guide = anchor, anchor_guide

        if self.gather_across_devices:
            # Compute loss only for local anchors against candidates gathered from all devices.
            # Gradients for the gathered candidates flow back to their original devices.
            if self.contrast_anchors:
                all_anchor = all_gather_with_grad(anchor)
                all_anchor_guide = all_gather_with_grad(anchor_guide)
            positive = all_gather_with_grad(positive)
            positive_guide = all_gather_with_grad(positive_guide)
            if negative is not None:
                negative = all_gather_with_grad(negative)
                negative_guide = all_gather_with_grad(negative_guide)
            # All have this shape: (batch_size * world_size * (1 + num_negatives), embedding_dim)

            # get_rank() returns 0 when not running distributed, so offset stays 0 in that case.
            offset = get_rank() * batch_size

        # Compute the similarities given the training and guide embeddings.
        ap_sim = self.sim_matrix(anchor, positive)
        guided_ap_sim = self.sim_matrix(anchor_guide, positive_guide)

        # Define the anchor threshold
        guided_sim = guided_ap_sim.diagonal(offset=offset).view(-1, 1)

        # This uses guided (teacher) similarity as a dynamic threshold to identify and suppress false negatives
        def mask_false_negatives(guided_sim_mat, sim_mat, positive_mask: Tensor | None = None):
            if self.margin_strategy == "absolute":
                # Remove samples whose guided similarity is higher than (positive_sim - margin)
                mask = guided_sim_mat > (guided_sim - self.margin)
            elif self.margin_strategy == "relative":
                # Remove samples whose guided similarity is higher than (positive_sim - |positive_sim| * margin)
                mask = guided_sim_mat > (guided_sim - guided_sim.abs() * self.margin)

            if positive_mask is not None:
                # Ensure true positive pairs are not masked out
                mask = mask & ~positive_mask
            sim_mat[mask] = -torch.inf
            return sim_mat

        # Protect each anchor's true positive from false-negative suppression using the same
        # gathered column index as the CE target.
        positive_mask = torch.zeros_like(guided_ap_sim, dtype=torch.bool)
        rows = torch.arange(guided_ap_sim.size(0), device=guided_ap_sim.device)
        positive_mask[rows, offset + rows] = True

        # Apply false negative suppression to each similarity matrix using guided similarity as anchor
        ap_sim = mask_false_negatives(guided_ap_sim, ap_sim, positive_mask=positive_mask)  # anchor-positive
        scores = [ap_sim]

        if self.contrast_anchors:
            aa_sim = self.sim_matrix(anchor, all_anchor)
            guided_aa_sim = self.sim_matrix(anchor_guide, all_anchor_guide)
            aa_sim = mask_false_negatives(guided_aa_sim, aa_sim)  # anchor-anchor
            aa_sim[rows, offset + rows] = -torch.inf  # No self-negative
            scores.append(aa_sim)

        if self.contrast_positives:
            pp_sim = self.sim_matrix(positive[offset : offset + batch_size], positive)
            guided_pp_sim = self.sim_matrix(positive_guide[offset : offset + batch_size], positive_guide)
            pp_sim = mask_false_negatives(guided_pp_sim, pp_sim)  # positive-positive
            pp_sim[rows, offset + rows] = -torch.inf  # No self-negative
            scores.append(pp_sim)

        # Handle the case where we have a negative sample
        if negative is not None:
            an_sim = self.sim_matrix(anchor, negative)
            guided_an_sim = self.sim_matrix(anchor_guide, negative_guide)
            an_sim = mask_false_negatives(guided_an_sim, an_sim)  # anchor-negative
            scores.append(an_sim)

        scores = _scale_and_apply_hardness(
            score_blocks=scores,
            temperature=self.temperature,
            hardness_mode=self.hardness_mode,
            hardness_strength=self.hardness_strength,
            positive_mask=positive_mask,
            num_negatives=1 if negative is not None else 0,
        )

        # anchor[i] should be most similar to candidates[i], as that is the paired positive,
        # so the label for anchor[i] is i. This means that we can just use arange
        range_labels = torch.arange(offset, offset + batch_size, device=anchor.device)

        return self.cross_entropy_loss(scores, range_labels)

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "guide": self.guide,
            "temperature": self.temperature,
            "margin_strategy": self.margin_strategy,
            "margin": self.margin,
            "contrast_anchors": self.contrast_anchors,
            "contrast_positives": self.contrast_positives,
            "gather_across_devices": self.gather_across_devices,
            "hardness_mode": self.hardness_mode,
            "hardness_strength": self.hardness_strength,
        }

    @property
    def citation(self) -> str:
        return """
@misc{solatorio2024gistembed,
    title={GISTEmbed: Guided In-sample Selection of Training Negatives for Text Embedding Fine-tuning},
    author={Aivin V. Solatorio},
    year={2024},
    eprint={2402.16829},
    archivePrefix={arXiv},
    primaryClass={cs.LG}
}
"""
