from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from sentence_transformers.base.losses.gradcache import _create_minibatch, _minibatch_ranges
from sentence_transformers.cross_encoder.model import CrossEncoder
from sentence_transformers.util import batch_to_device


def sort_pairs(
    model: CrossEncoder, pairs: list[tuple[str, str]], mini_batch_size: int
) -> tuple[list[tuple[str, str]], Tensor | None]:
    if not 1 < mini_batch_size < len(pairs) or model._can_flatten_inputs():
        return pairs, None

    # Process the longest pairs first unless they fit in a smaller final mini-batch.
    order = sorted(
        range(len(pairs)),
        key=lambda i: CrossEncoder._input_length(pairs[i]),
        reverse=len(pairs) % mini_batch_size == 0,
    )
    return [pairs[i] for i in order], torch.tensor(order, device=model.device)


def split_by_token_budget(lengths: list[int], num_tokens: int) -> list[tuple[int, int]]:
    """Split pairs, sorted from long to short, into mini-batches of at most ``num_tokens`` tokens including padding."""
    ranges = []
    begin = 0
    while begin < len(lengths):
        # The first pair is the longest one, so it sets the padded width
        size = max(1, int(num_tokens // max(1, lengths[begin])))
        ranges.append((begin, min(begin + size, len(lengths))))
        begin += size
    return ranges


def tokenize_by_token_budget(
    model: CrossEncoder, pairs: list[tuple[str, str]], num_tokens: int, prompt: str | None, task: str | None
) -> tuple[dict[str, Any], Tensor | None, list[tuple[int, int]]]:
    """Tokenize all pairs at once and split them into mini-batches of at most ``num_tokens`` tokens.

    Padded inputs are sorted from long to short, and a mini-batch counts its padding too. Flattened inputs have no
    padding, so they keep their order and a mini-batch counts its real tokens. Returns the features, the order of
    the pairs in them (None if unchanged), and the mini-batch ranges.
    """
    features = model.preprocess(pairs, prompt=prompt, task=task)
    if "cu_seq_lens_q" in features:
        # Flattened inputs have no padding, so the token count of a mini-batch doesn't depend on the order
        return features, None, _minibatch_ranges(features, len(pairs), num_tokens)

    attention_mask = features.get("attention_mask")
    if attention_mask is None or any(
        isinstance(value, Tensor) and value.shape != attention_mask.shape for value in features.values()
    ):
        raise ValueError("mini_batch_num_tokens only supports text pairs. Use mini_batch_size instead.")

    lengths, order = attention_mask.sum(dim=1).sort(descending=True, stable=True)
    features = {key: value[order] if isinstance(value, Tensor) else value for key, value in features.items()}
    return features, order.to(model.device), split_by_token_budget(lengths.tolist(), num_tokens)


def slice_features(features: dict[str, Any], begin: int, end: int) -> dict[str, Any]:
    """Take a mini-batch out of the features from :func:`tokenize_by_token_budget`, without its shared padding.

    All padding is removed, including any added by ``pad_to_multiple_of`` or ``padding="max_length"``.
    """
    if "cu_seq_lens_q" in features:
        return _create_minibatch(features, begin, end)
    # `_create_minibatch` only trims padding on the right, while causal models are padded on the left
    columns = features["attention_mask"][begin:end].any(dim=0).nonzero()
    # There are no columns if all pairs are empty
    first, last = (int(columns[0]), int(columns[-1]) + 1) if len(columns) else (0, 1)
    return {
        key: value[begin:end, first:last] if isinstance(value, Tensor) else value for key, value in features.items()
    }


def concatenate_logits(chunks: list[Tensor], order: Tensor | None) -> Tensor:
    """Combine mini-batch logits in the original pair order."""
    logits = torch.cat(chunks)
    if order is None:
        return logits

    restored = torch.empty_like(logits)
    restored[order] = logits
    return restored


def score_pairs(
    model: CrossEncoder, pairs: list[tuple[str, str]], mini_batch_size: int, prompt: str | None, task: str | None
) -> Tensor:
    """Score pairs in mini-batches and return logits in the original order.

    Sorting pairs by length reduces padding within each mini-batch, which can speed up
    processing and reduce memory usage.
    """
    if mini_batch_size <= 0:
        mini_batch_size = len(pairs)
    pairs, order = sort_pairs(model, pairs, mini_batch_size)
    chunks = []
    for i in range(0, len(pairs), mini_batch_size):
        tokens = model.preprocess(pairs[i : i + mini_batch_size], prompt=prompt, task=task)
        tokens = batch_to_device(tokens, model.device)
        chunks.append(model(tokens)["scores"].view(-1))

    return concatenate_logits(chunks, order)
