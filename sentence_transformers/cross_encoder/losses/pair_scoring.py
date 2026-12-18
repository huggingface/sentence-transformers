from __future__ import annotations

import torch
from torch import Tensor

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
