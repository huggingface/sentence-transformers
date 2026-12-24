from __future__ import annotations

import math
import random
import warnings
from collections.abc import Callable, Iterable
from typing import Any, Literal
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from sentence_transformers.base.losses.gradcache import uses_gradient_cache
from sentence_transformers.base.losses.merged_forward import column_merging_disabled
from sentence_transformers.base.model import BaseModel
from sentence_transformers.base.modules import Transformer
from sentence_transformers.sentence_transformer.model import SentenceTransformer


class TransformerDecorator:
    """
    Decorator that caches the embeddings of all layers of the transformer.
    When `layer_idx` is set, it returns the cached embeddings of that layer instead.

    This is meant to override the forward function of the Transformer.
    """

    def __init__(self, transformer: Transformer, original_forward) -> None:
        self.transformer = transformer
        self.original_forward = original_forward
        self.layer_idx = None

    def set_layer_idx(self, layer_idx) -> None:
        self.layer_idx = layer_idx

    def __call__(self, features) -> dict[str, Tensor]:
        if self.layer_idx is None:
            return self.call_grow_cache(features)
        return self.call_use_cache(features)

    def call_grow_cache(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        """
        Temporarily sets the output_hidden_states to True, runs the model, and then restores the original setting.
        Use the all_layer_embeddings to get the embeddings of all layers.
        """
        original_output_hidden_states = self.transformer.auto_model.config.output_hidden_states
        try:
            self.transformer.auto_model.config.output_hidden_states = True
            output = self.original_forward(features)
            self.num_layers = len(output["all_layer_embeddings"])
        finally:
            # Restore original setting
            self.transformer.auto_model.config.output_hidden_states = original_output_hidden_states

        return output

    def call_use_cache(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        return {**features, "token_embeddings": features["all_layer_embeddings"][self.layer_idx]}


class _DataParallelTransformerDecorator(TransformerDecorator):
    """Cache gathered embeddings outside the individual DataParallel replicas."""

    def __call__(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.layer_idx is None:
            output = self.call_grow_cache(features)
            # Replicas only update their own copies of the input dictionary.
            features["all_layer_embeddings"] = output["all_layer_embeddings"]
            return output

        # Skip the encoder on each replica when pooling an earlier layer.
        with patch.object(self.transformer, "forward", self.call_use_cache):
            return self.original_forward(features)


class ForwardDecorator:
    """
    Decorator that caches the embeddings after all modules (e.g. pooling) of the model.
    Required to get the embeddings after all modules for the KL-divergence loss.

    This is meant to override the forward function of the SentenceTransformer.
    """

    def __init__(self, fn) -> None:
        self.fn = fn
        self.embeddings = []

    def __call__(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        output = self.fn(features)
        self.embeddings.append(output["sentence_embedding"])
        return output

    def get_embeddings(self) -> Tensor:
        embeddings = torch.concat(self.embeddings, dim=0)
        self.embeddings = []
        return embeddings


class AdaptiveLayerLoss(nn.Module):
    def __init__(
        self,
        model: SentenceTransformer,
        loss: nn.Module,
        n_layers_per_step: int = 1,
        last_layer_weight: float = 1.0,
        prior_layers_weight: float = 1.0,
        kl_div_weight: float = 1.0,
        kl_temperature: float = 0.3,
        layer_weighting: Literal["uniform", "log", "linear"] | Callable[[int], float] = "uniform",
    ) -> None:
        """
        The AdaptiveLayerLoss can be seen as a loss *modifier* that allows you to use other loss functions at non-final
        layers of the Sentence Transformer model. This is useful for when you want to train a model where users have
        the option to lower the number of layers used to improve their inference speed and memory usage.

        Args:
            model: SentenceTransformer model
            loss: The loss function to be used, e.g.
                :class:`MultipleNegativesRankingLoss`,
                :class:`CoSENTLoss`, etc.
            n_layers_per_step: The number of layers to use per step. If
                -1, then all layers are used. If > 0, then a random
                sample of `n_layers_per_step` layers are used per step,
                separate from the final layer, which is always used. The
                2DMSE paper uses `n_layers_per_step=1`. The default
                value is 1.
            last_layer_weight: The weight to use for the loss of the
                final layer. Increase this to focus more on the
                performance when using all layers. The default value is
                1.0.
            prior_layers_weight: The weight to use for the loss of the
                prior layers. Increase this to focus more on the
                performance when using fewer layers. The default value
                is 1.0.
            kl_div_weight: The weight to use for the KL-divergence loss
                that is used to make the prior layers match that of the
                last layer. Increase this to focus more on the
                performance when using fewer layers. The default value
                is 1.0.
            kl_temperature: The temperature to use for the KL-divergence
                loss. If 0, then the KL-divergence loss is not used. The
                default value is 0.3.
            layer_weighting: The weighting scheme for the prior layer
                losses. One of "uniform", "log", "linear", or a callable
                that maps a layer index to a weight. "uniform" weights
                all prior layers equally, matching the 2DMSE and
                Starbucks papers. "log" weights layer ``i`` by
                ``1 / (1 + ln(1 + i))``, matching the ESE paper.
                "linear" weights layer ``i`` by ``1 / (1 + i)``, the
                behaviour of this loss before this option existed. Layer
                index 0 is the embedding layer output. The prior layer
                losses are always averaged over the number of sampled
                layers and scaled by ``prior_layers_weight``. The
                default value is "uniform".

        References:
            - The concept was inspired by the 2DMSE paper: https://huggingface.co/papers/2402.14776
            - The "log" layer weighting follows the ESE paper: https://arxiv.org/abs/2402.14776v2
            - The "uniform" layer weighting also matches the Starbucks paper: https://huggingface.co/papers/2410.13230
            - `Adaptive Layers <../../../examples/sentence_transformer/training/adaptive_layer/README.html>`_

        Requirements:
            1. The base loss cannot be one that back-propagates from a hook, i.e.
               :class:`CachedMultipleNegativesRankingLoss`, :class:`CachedMultipleNegativesSymmetricRankingLoss`,
               :class:`CachedGISTEmbedLoss`, or :class:`MegaBatchMarginLoss` with its default
               ``use_mini_batched_version=True``.

        Inputs:
            +---------------------------------------+--------+
            | Inputs                                | Labels |
            +=======================================+========+
            | any                                   | any    |
            +---------------------------------------+--------+

        Relations:
            - :class:`Matryoshka2dLoss` uses this loss in combination with :class:`MatryoshkaLoss` which allows for
                output dimensionality reduction for faster downstream tasks (e.g. retrieval).

        Example:
            ::

                from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
                from sentence_transformers.sentence_transformer.losses import (
                    AdaptiveLayerLoss,
                    MultipleNegativesRankingLoss,
                )
                from datasets import Dataset

                model = SentenceTransformer("microsoft/mpnet-base")
                train_dataset = Dataset.from_dict({
                    "anchor": ["It's nice weather outside today.", "He drove to work."],
                    "positive": ["It's so sunny.", "He took the car to the office."],
                })
                loss = MultipleNegativesRankingLoss(model=model)
                loss = AdaptiveLayerLoss(model, loss)

                trainer = SentenceTransformerTrainer(
                    model=model,
                    train_dataset=train_dataset,
                    loss=loss,
                )
                trainer.train()
        """
        super().__init__()
        self.model = model
        self.loss = loss
        self.n_layers_per_step = n_layers_per_step
        self.last_layer_weight = last_layer_weight
        self.prior_layers_weight = prior_layers_weight
        self.kl_div_weight = kl_div_weight
        self.kl_temperature = kl_temperature
        self.layer_weighting = layer_weighting
        if not callable(layer_weighting) and layer_weighting not in ("uniform", "log", "linear"):
            raise ValueError(
                f'layer_weighting must be "uniform", "log", "linear", or a callable, but got {layer_weighting!r}.'
            )
        assert isinstance(self.model[0], Transformer)
        if uses_gradient_cache(loss):
            # These losses back-propagate from a hook that fires after the TransformerDecorator is
            # removed, and they cache one batch of gradients while this loss runs once per layer.
            warnings.warn(f"AdaptiveLayerLoss is not compatible with {loss.__class__.__name__}.", stacklevel=2)

    def get_layer_weight(self, layer_idx: int) -> float:
        if not isinstance(self.layer_weighting, str):
            return self.layer_weighting(layer_idx)
        if self.layer_weighting == "log":
            return 1.0 / (1.0 + math.log(1 + layer_idx))
        if self.layer_weighting == "linear":
            return 1.0 / (1 + layer_idx)
        return 1.0

    def forward(self, sentence_features: Iterable[dict[str, Tensor]], labels: Tensor) -> Tensor | dict[str, Tensor]:
        # Unwrap DDP (`.module`) / torch.compile (`_orig_mod`) wrappers so `self.model[0]`
        # decoration still works under multi-GPU or compiled training.
        unwrapped_model = self.model
        while not isinstance(unwrapped_model, BaseModel):
            if hasattr(unwrapped_model, "_orig_mod"):
                unwrapped_model = unwrapped_model._orig_mod
            elif hasattr(unwrapped_model, "module"):
                unwrapped_model = unwrapped_model.module
            else:
                raise TypeError(
                    f"AdaptiveLayerLoss could not unwrap {type(self.model).__name__} to a BaseModel "
                    f"(stopped at {type(unwrapped_model).__name__}). "
                    "Expected DistributedDataParallel, torch.compile's OptimizedModule, or a BaseModel."
                )

        # DataParallel replicates the module on each forward. A decorated bound method
        # on the source module would run every replica's inputs on the first GPU.
        parallel = isinstance(self.model, nn.DataParallel)
        model = self.model if parallel else unwrapped_model
        original_forward = model.forward
        if parallel:
            # Transformers lazily registers hidden-state hooks. Register on the source
            # before replication, or replicas add hooks to the same shared dictionaries.
            try:
                from transformers.utils.output_capturing import maybe_install_capturing_hooks
            except ImportError:  # Older Transformers versions do not use these hooks.
                pass
            else:
                maybe_install_capturing_hooks(unwrapped_model[0].auto_model)
            transformer_decorator = _DataParallelTransformerDecorator(unwrapped_model[0], original_forward)
            forward_decorator = ForwardDecorator(transformer_decorator)
        else:
            original_transformer_forward = unwrapped_model[0].forward
            transformer_decorator = TransformerDecorator(unwrapped_model[0], original_transformer_forward)
            unwrapped_model[0].forward = transformer_decorator
            forward_decorator = ForwardDecorator(original_forward)
        model.forward = forward_decorator

        try:
            # The TransformerDecorator hands layer embeddings between loss calls through the feature dicts.
            with column_merging_disabled():
                # Run the loss normally: i.e. the final layer, but 1) use the transformers decorator to cache
                # the embeddings of all layers and 2) use the forward decorator to get the embeddings after all modules
                # for the KL-divergence loss
                loss = self.loss(sentence_features, labels)
                if isinstance(loss, dict):
                    loss = {key: value * self.last_layer_weight for key, value in loss.items()}
                else:
                    loss = loss * self.last_layer_weight
                if self.kl_temperature > 0:
                    final_embeddings = forward_decorator.get_embeddings()
                    # The final layer is the self-distillation teacher, so keep it out of the KL gradient (#3757)
                    final_embeddings = F.softmax(final_embeddings / self.kl_temperature, dim=-1).detach()

                num_layers = transformer_decorator.num_layers
                layer_indices = range(num_layers - 1)
                if self.n_layers_per_step > 0 and self.n_layers_per_step < num_layers - 1:
                    layer_indices = random.sample(layer_indices, self.n_layers_per_step)

                if not layer_indices:
                    return loss

                # This loop is over `num_layer - 1` layers because we already computed the loss over the final layer
                for layer_idx in layer_indices:
                    # Add regular loss for each layer by using the cached embeddings of that layer
                    transformer_decorator.set_layer_idx(layer_idx)
                    layer_loss = self.loss(sentence_features, labels)
                    layer_weight = self.get_layer_weight(layer_idx)
                    if isinstance(layer_loss, dict):
                        for key, value in layer_loss.items():
                            loss[key] = (
                                loss.get(key, 0.0)
                                + value * layer_weight / len(layer_indices) * self.prior_layers_weight
                            )
                    else:
                        loss = loss + layer_loss * layer_weight / len(layer_indices) * self.prior_layers_weight

                    # and KL-divergence loss between the current layer and the final layer
                    # Note: we use "batchmean" reduction as that aligns with the mathematical definition
                    if self.kl_temperature > 0:
                        embeddings = forward_decorator.get_embeddings()
                        kl_div_loss = F.kl_div(
                            F.log_softmax(embeddings / self.kl_temperature, dim=-1),
                            final_embeddings,
                            reduction="batchmean",
                        )
                        kl_div_loss = kl_div_loss * self.kl_temperature * self.kl_div_weight
                        if isinstance(loss, dict):
                            loss["kl_div_loss"] = loss.get("kl_div_loss", 0.0) + kl_div_loss
                        else:
                            loss = loss + kl_div_loss
        finally:
            if not parallel:
                unwrapped_model[0].forward = original_transformer_forward
            model.forward = original_forward

        return loss

    def get_config_dict(self) -> dict[str, Any]:
        if isinstance(self.layer_weighting, str):
            layer_weighting = self.layer_weighting
        else:
            layer_weighting = getattr(self.layer_weighting, "__name__", "custom")
        return {
            "loss": self.loss.__class__.__name__,
            "n_layers_per_step": self.n_layers_per_step,
            "last_layer_weight": self.last_layer_weight,
            "prior_layers_weight": self.prior_layers_weight,
            "kl_div_weight": self.kl_div_weight,
            "kl_temperature": self.kl_temperature,
            "layer_weighting": layer_weighting,
        }

    @property
    def citation(self) -> str:
        return """
@misc{li20242d,
    title={2D Matryoshka Sentence Embeddings},
    author={Xianming Li and Zongxi Li and Jing Li and Haoran Xie and Qing Li},
    year={2024},
    eprint={2402.14776},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
"""
