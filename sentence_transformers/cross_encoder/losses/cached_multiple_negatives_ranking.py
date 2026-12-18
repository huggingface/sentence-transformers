from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from functools import partial
from typing import Any

import torch
import tqdm
from torch import Tensor, nn

from sentence_transformers.base.losses.gradcache import (
    RandContext,
    _backward_hook,
    _create_minibatch,
    _validate_mini_batch_num_tokens,
)
from sentence_transformers.cross_encoder.losses.multiple_negatives_ranking import MultipleNegativesRankingLoss
from sentence_transformers.cross_encoder.losses.pair_scoring import concatenate_logits, sort_pairs
from sentence_transformers.cross_encoder.model import CrossEncoder
from sentence_transformers.util import batch_to_device


class CachedMultipleNegativesRankingLoss(MultipleNegativesRankingLoss):
    # Back-propagates from a hook on the returned loss (see `gradcache.uses_gradient_cache`).
    uses_gradient_cache = True

    def __init__(
        self,
        model: CrossEncoder,
        num_negatives: int | None = 4,
        scale: float = 10.0,
        activation_fn: nn.Module | None = nn.Sigmoid(),
        mini_batch_size: int = 32,
        mini_batch_num_tokens: int | None = None,
        show_progress_bar: bool = False,
    ) -> None:
        """
        Boosted version of :class:`~sentence_transformers.cross_encoder.losses.MultipleNegativesRankingLoss` that
        caches the gradients of the logits wrt. the loss. This allows for much higher batch sizes without extra
        memory usage. However, it is slightly slower.

        In detail:

            (1) It first does a quick prediction step without gradients/computation graphs to get all the logits.
            (2) Calculate the loss, backward up to the logits and cache the gradients wrt. to the logits.
            (3) A 2nd prediction step with gradients/computation graphs and connect the cached gradients into the backward chain.

        Notes: All steps are done with mini-batches. In the original implementation of GradCache, (2) is not done in
        mini-batches and requires a lot memory when the batch size is large. The gradient caching will sacrifice around
        20% computation time according to the paper.

        Given a list of (anchor, positive) pairs or (anchor, positive, negative) triplets, this loss optimizes the following:

        * Given an anchor (e.g. a question), assign the highest similarity to the corresponding positive (i.e. answer)
          out of every single positive and negative (e.g. all answers) in the batch.

        If you provide the optional negatives, they will all be used as extra options from which the model must pick the
        correct positive. Within reason, the harder this "picking" is, the stronger the model will become. Because of
        this, a higher batch size results in more in-batch negatives, which then increases performance (to a point).

        This loss function works great to train embeddings for retrieval setups where you have positive pairs
        (e.g. (query, answer)) as it will sample in each batch ``n-1`` negative docs randomly.

        This loss is also known as InfoNCE loss with GradCache.

        Args:
            model (:class:`~sentence_transformers.cross_encoder.model.CrossEncoder`): A CrossEncoder model to be trained.
            num_negatives (int, optional): Number of in-batch negatives to sample for each anchor. Defaults to 4.
            scale (int, optional): Output of similarity function is multiplied by scale value. Defaults to 10.0.
            activation_fn (:class:`~torch.nn.Module`): Activation function applied to the logits before computing the loss. Defaults to :class:`~torch.nn.Sigmoid`.
            mini_batch_size (int, optional): Mini-batch size for the forward pass. Pairs are grouped by length
                to reduce padding across mini-batches unless the inputs are flattened. Defaults to 32.
            mini_batch_num_tokens (int, optional): For text pairs only. If set, replaces ``mini_batch_size``
                with a token budget per mini-batch, including padding. A pair exceeding the budget is
                processed alone. All pairs are tokenized together on the CPU, which can increase host
                memory usage. Left padding is preserved to keep token positions unchanged. Defaults to None.
            show_progress_bar (bool, optional): Whether to show a progress bar during the forward pass. Defaults to False.

        .. note::

            The current default values are subject to change in the future. Experimentation is encouraged.

        References:
            - Efficient Natural Language Response Suggestion for Smart Reply, Section 4.4: https://huggingface.co/papers/1705.00652
            - Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup: https://huggingface.co/papers/2101.06983
            - `Cross Encoder > Training Examples > MS MARCO <../../../examples/cross_encoder/training/ms_marco/README.html>`_
            - `Cross Encoder > Training Examples > Rerankers <../../../examples/cross_encoder/training/rerankers/README.html>`_

        Requirements:
            1. Your model must be initialized with `num_labels = 1` (a.k.a. the default) to predict one class.
            2. Should be used with large `per_device_train_batch_size` and low `mini_batch_size` for superior performance,
               but slower training time than :class:`MultipleNegativesRankingLoss`.

        Inputs:
            +-------------------------------------------------+--------+-------------------------------+
            | Inputs                                          | Labels | Number of Model Output Labels |
            +=================================================+========+===============================+
            | (anchor, positive) pairs                        | none   | 1                             |
            +-------------------------------------------------+--------+-------------------------------+
            | (anchor, positive, negative) triplets           | none   | 1                             |
            +-------------------------------------------------+--------+-------------------------------+
            | (anchor, positive, negative_1, ..., negative_n) | none   | 1                             |
            +-------------------------------------------------+--------+-------------------------------+

        Recommendations:
            - Use ``BatchSamplers.NO_DUPLICATES`` (:class:`docs <sentence_transformers.base.sampler.BatchSamplers>`) to
              ensure that no in-batch negatives are duplicates of the anchor or positive samples.
            - Use :class:`~sentence_transformers.util.hard_negatives.mine_hard_negatives` with ``output_format="n-tuple"`` or
              ``output_format="triplet"`` to convert question-answer pairs to triplets with hard negatives.

        Relations:
            - Equivalent to :class:`~sentence_transformers.cross_encoder.losses.MultipleNegativesRankingLoss`, but with
              caching that allows for much higher batch sizes (and thus better performance) without extra memory usage.
              This loss also trains slower than :class:`~sentence_transformers.cross_encoder.losses.MultipleNegativesRankingLoss`.

        Example:
            ::

                from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer
                from sentence_transformers.cross_encoder.losses import CachedMultipleNegativesRankingLoss
                from datasets import Dataset

                model = CrossEncoder("microsoft/mpnet-base")
                train_dataset = Dataset.from_dict({
                    "query": ["What are pandas?", "What is the capital of France?"],
                    "answer": ["Pandas are a kind of bear.", "The capital of France is Paris."],
                })
                loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=32)

                trainer = CrossEncoderTrainer(
                    model=model,
                    train_dataset=train_dataset,
                    loss=loss,
                )
                trainer.train()
        """
        super().__init__(model, num_negatives=num_negatives, scale=scale, activation_fn=activation_fn)
        _validate_mini_batch_num_tokens(mini_batch_num_tokens)
        self.mini_batch_size = mini_batch_size
        self.mini_batch_num_tokens = mini_batch_num_tokens
        self.show_progress_bar = show_progress_bar

    def _tokenize_pairs(
        self, pairs: list[tuple[str, str]], prompt: str | None, task: str | None
    ) -> tuple[dict[str, Any], Tensor, list[tuple[int, int]]]:
        """Sort pairs by padded width and pack each mini-batch up to the token budget."""
        features = dict(self.model.preprocess(pairs, prompt=prompt, task=task))
        mask = features.get("attention_mask")
        if mask is None or any(isinstance(v, Tensor) and v.shape != mask.shape for v in features.values()):
            raise ValueError("mini_batch_num_tokens only supports text pairs. Use mini_batch_size instead.")

        widths = mask.sum(dim=1)
        widths[mask[:, 0] == 0] = mask.size(1)  # GradCache preserves left padding.
        widths, order = widths.sort(descending=True, stable=True)
        for key, value in features.items():
            if isinstance(value, Tensor):
                features[key] = value[order]

        widths = widths.tolist()
        ranges = []
        begin = 0
        while begin < len(pairs):
            size = max(1, self.mini_batch_num_tokens // widths[begin])
            end = min(begin + size, len(pairs))
            ranges.append((begin, end))
            begin = end
        return features, order.to(self.model.device), ranges

    def predict_minibatch(
        self,
        pairs: list[tuple[str, str]] | dict[str, Any],
        with_grad: bool,
        copy_random_state: bool,
        random_state: RandContext | None = None,
        prompt: str | None = None,
        task: str | None = None,
    ) -> tuple[Tensor, RandContext | None]:
        """Do forward pass on a minibatch of the input features and return corresponding logits.

        Pairs are tokenized and moved to the device before the RNG snapshot: RandContext only captures
        state for devices it sees tensors for. Snapshotting the raw strings caught no device state, so on
        CUDA the backward re-prediction drew different dropout masks than the cached gradients belonged to.
        """
        grad_context = nullcontext if with_grad else torch.no_grad
        random_state_context = nullcontext() if random_state is None else random_state
        features = pairs if isinstance(pairs, dict) else self.model.preprocess(pairs, prompt=prompt, task=task)
        features = batch_to_device(features, self.model.device)
        with random_state_context:
            with grad_context():
                random_state = RandContext(*features.values()) if copy_random_state else None
                logits = self.model(features)["scores"].squeeze(1)
        return logits, random_state

    def predict_minibatch_iter(
        self,
        pairs: list[tuple[str, str]] | dict[str, Any],
        with_grad: bool,
        copy_random_state: bool,
        random_states: list[RandContext] | None = None,
        prompt: str | None = None,
        task: str | None = None,
        ranges: list[tuple[int, int]] | None = None,
    ) -> Iterator[tuple[Tensor, RandContext | None]]:
        """Predict raw or pre-tokenized pairs in mini-batches."""
        if ranges is None:
            count = len(pairs["attention_mask"]) if isinstance(pairs, dict) else len(pairs)
            ranges = [(i, i + self.mini_batch_size) for i in range(0, count, self.mini_batch_size)]
        for i, (begin, end) in enumerate(
            tqdm.tqdm(ranges, desc="Predict mini-batches", disable=not self.show_progress_bar)
        ):
            batch = _create_minibatch(pairs, begin, end) if isinstance(pairs, dict) else pairs[begin:end]
            yield self.predict_minibatch(
                pairs=batch,
                with_grad=with_grad,
                copy_random_state=copy_random_state,
                random_state=None if random_states is None else random_states[i],
                prompt=prompt,
                task=task,
            )

    def embed_minibatch_iter(
        self,
        sentence_feature: dict[str, Any],
        with_grad: bool,
        copy_random_state: bool,
        random_states: list[RandContext] | None = None,
        ranges: list[tuple[int, int]] | None = None,
    ) -> Iterator[tuple[Tensor, RandContext | None]]:
        """Adapt raw pairs or tokenized features to the shared GradCache backward hook."""
        if ranges is not None:
            sentence_feature = {"pairs": sentence_feature, "ranges": ranges}
        yield from self.predict_minibatch_iter(
            **sentence_feature,
            with_grad=with_grad,
            copy_random_state=copy_random_state,
            random_states=random_states,
        )

    def calculate_loss_and_cache_gradients(
        self, logits: list[Tensor], batch_size: int, order: Tensor | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        """Calculate the cross-entropy loss and return it alongside the gradients wrt. the logits."""
        loss = self.calculate_loss(concatenate_logits(logits, order), batch_size)
        loss.backward()
        loss = loss.detach().requires_grad_()
        cache = [logit.grad for logit in logits]
        return loss, cache

    def forward(
        self, inputs: list[list[str]], labels: Tensor | None = None, prompt: str | None = None, task: str | None = None
    ) -> Tensor:
        # Step (1): A quick prediction step without gradients/computation graphs to get all the logits
        batch_size = len(inputs[0])
        pairs = self._get_pairs(inputs)
        if self.mini_batch_num_tokens is None:
            pairs, order = sort_pairs(self.model, pairs, self.mini_batch_size)
            sentence_feature, ranges = {"pairs": pairs, "prompt": prompt, "task": task}, None
        else:
            sentence_feature, order, ranges = self._tokenize_pairs(pairs, prompt, task)
        grad_enabled = torch.is_grad_enabled()

        chunks = []
        random_states = []
        for minibatch_logits, random_state in self.embed_minibatch_iter(
            sentence_feature,
            with_grad=False,
            # Only the backward hook replays them, so don't pay for RNG snapshots during evaluation.
            copy_random_state=grad_enabled,
            ranges=ranges,
        ):
            chunks.append(minibatch_logits.detach().requires_grad_(grad_enabled))
            random_states.append(random_state)

        if not grad_enabled:
            return self.calculate_loss(concatenate_logits(chunks, order), batch_size)

        # Step (2): Calculate the loss, backward up to the logits and cache the gradients wrt. to the logits
        loss, cache = self.calculate_loss_and_cache_gradients(chunks, batch_size, order)

        # Step (3): a 2nd prediction step with gradients, connecting the cached gradients into
        # the backward chain. The hook gets this pass's cache, so another forward cannot clobber it.
        loss.register_hook(
            partial(
                _backward_hook,
                sentence_features=[sentence_feature],
                loss_obj=self,
                cache=[cache],
                random_states=[random_states],
                ranges=[ranges],
            )
        )
        return loss

    def get_config_dict(self):
        return {
            **super().get_config_dict(),
            "mini_batch_size": self.mini_batch_size,
            "mini_batch_num_tokens": self.mini_batch_num_tokens,
        }
