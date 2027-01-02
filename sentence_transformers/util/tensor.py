from __future__ import annotations

import operator
from typing import Any, overload

import numpy as np
import torch
from scipy.sparse import coo_matrix
from torch import Tensor


def _wrap_numpy(a: np.ndarray) -> Tensor:
    """View a numpy array as a tensor without copying its buffer, which on a corpus of embeddings
    costs as much as the scoring it feeds. Two kinds of array cannot be viewed and are copied with
    :func:`torch.tensor` instead: read-only buffers (memmaps, broadcast views), and dtypes with no
    torch equivalent. Arrays with a negative stride are rejected outright by both routes.

    The returned tensor aliases the caller's array, so consumers must write only into fresh outputs.
    """
    if a.flags.writeable:
        try:
            return torch.from_numpy(a)
        except TypeError:
            pass
    return torch.tensor(a)


def _convert_to_tensor(a: list | np.ndarray | Tensor) -> Tensor:
    """
    Converts the input `a` to a PyTorch tensor if it is not already a tensor. Lists are stacked into
    one tensor: a list of sparse tensors keeps its sparsity, and a list of numpy arrays is viewed
    rather than read element by element (see :func:`_wrap_numpy`).

    Args:
        a (Union[list, np.ndarray, Tensor]): The input array or tensor.

    Returns:
        Tensor: The converted tensor.
    """
    if isinstance(a, list):
        # Check if list contains sparse tensors
        if a and all(isinstance(x, Tensor) and x.is_sparse for x in a):
            # Stack sparse tensors while preserving sparsity
            return torch.stack([x.coalesce().to(dtype=torch.float32) for x in a])
        elif a and all(isinstance(x, Tensor) for x in a):
            return torch.stack(a)
        elif a and all(isinstance(x, np.ndarray) for x in a):
            # torch.tensor reads a list of arrays one element at a time, two orders of magnitude
            # slower than viewing each and stacking once. Ragged lists fail either way.
            a = torch.stack([_wrap_numpy(x) for x in a])
        else:
            a = torch.tensor(a)
    elif isinstance(a, np.ndarray):
        a = _wrap_numpy(a)
    elif not isinstance(a, Tensor):
        a = torch.tensor(a)
    if a.is_sparse:
        return a.to(dtype=torch.float32)
    return a


def _convert_to_float_tensor(a: list | np.ndarray | Tensor) -> Tensor:
    """
    Converts like :func:`_convert_to_tensor`, then upcasts sub-float32 floats (fp8, float16,
    bfloat16) to float32: matmul rounds its output to the input dtype, bucketing nearby similarity
    scores into spurious ties. The multi-vector scoring path instead accumulates in float32 and
    keeps :func:`_convert_to_tensor`.

    Args:
        a (Union[list, np.ndarray, Tensor]): The input array or tensor.

    Returns:
        Tensor: The converted tensor, in float32 for any sub-float32 floating input.
    """
    a = _convert_to_tensor(a)
    if torch.is_floating_point(a) and torch.finfo(a.dtype).bits < 32:
        a = a.to(torch.float32)
    return a


def _convert_to_batch(a: Tensor) -> Tensor:
    """
    If the tensor `a` is 1-dimensional, it is unsqueezed to add a batch dimension.

    Args:
        a (Tensor): The input tensor.

    Returns:
        Tensor: The tensor with a batch dimension.
    """
    if a.dim() == 1:
        a = a.unsqueeze(0)
    return a


def _convert_to_batch_tensor(a: list | np.ndarray | Tensor) -> Tensor:
    """
    Converts the input data to a tensor with a batch dimension, stacking lists as
    :func:`_convert_to_tensor` does.

    Args:
        a (Union[list, np.ndarray, Tensor]): The input data to be converted.

    Returns:
        Tensor: The converted tensor with a batch dimension, in float32 for any sub-float32
        floating input (see :func:`_convert_to_float_tensor`).
    """
    a = _convert_to_float_tensor(a)
    if a.dim() == 1:
        a = a.unsqueeze(0)
    return a


def _tensor_to_numpy(tensor: Tensor) -> np.ndarray:
    """Convert a tensor to NumPy, upcasting bfloat16 to the supported float32 dtype."""
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    return tensor.cpu().numpy()


def normalize_embeddings(embeddings: Tensor) -> Tensor:
    """
    Normalizes the embeddings matrix, so that each sentence embedding has unit length.

    Args:
        embeddings (Tensor): A dense or sparse embedding vector or embeddings matrix.

    Returns:
        Tensor: The normalized embeddings, with the same shape as the input.
    """
    # The default eps of 1e-12 rounds to zero in float16.
    eps = 2**-24 if embeddings.dtype == torch.float16 else 1e-12
    if not embeddings.is_sparse:
        return torch.nn.functional.normalize(embeddings, p=2, dim=-1, eps=eps)

    embeddings = embeddings.coalesce()
    indices, values = embeddings.indices(), embeddings.values()

    if embeddings.dim() == 1:
        normalized_values = torch.nn.functional.normalize(values, p=2, dim=0, eps=eps)
        return torch.sparse_coo_tensor(indices, normalized_values, embeddings.size(), is_coalesced=True)

    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()

    rows = indices[0]
    row_norms_sq = values.new_zeros(embeddings.size(0))
    row_norms_sq.index_add_(0, rows, values.square())
    # Use 1 for all-zero rows to avoid the infinite gradient of sqrt at zero.
    row_norms = torch.where(row_norms_sq > 0, row_norms_sq, 1.0).sqrt()
    normalized_values = values / row_norms.index_select(0, rows)

    return torch.sparse_coo_tensor(
        indices, normalized_values.to(embeddings.dtype), embeddings.size(), is_coalesced=True
    )


def _validate_truncate_dim(truncate_dim: int | None) -> int | None:
    if truncate_dim is None:
        return None
    truncate_dim = operator.index(truncate_dim)
    if truncate_dim <= 0:
        raise ValueError(f"truncate_dim must be a positive integer or None, got {truncate_dim}.")
    return truncate_dim


@overload
def truncate_embeddings(embeddings: np.ndarray, truncate_dim: int | None) -> np.ndarray: ...


@overload
def truncate_embeddings(embeddings: torch.Tensor, truncate_dim: int | None) -> torch.Tensor: ...


def truncate_embeddings(embeddings: np.ndarray | torch.Tensor, truncate_dim: int | None) -> np.ndarray | torch.Tensor:
    """
    Truncates the embeddings matrix.

    Args:
        embeddings (Union[np.ndarray, torch.Tensor]): Embeddings to truncate.
        truncate_dim (Optional[int]): Maximum number of embedding dimensions to keep. Must be positive.
            `None` keeps all dimensions.

    Example:
        >>> from sentence_transformers import SentenceTransformer
        >>> from sentence_transformers.util import truncate_embeddings
        >>> model = SentenceTransformer("tomaarsen/mpnet-base-nli-matryoshka")
        >>> embeddings = model.encode(["It's so nice outside!", "Today is a beautiful day.", "He drove to work earlier"])
        >>> embeddings.shape
        (3, 768)
        >>> model.similarity(embeddings, embeddings)
        tensor([[1.0000, 0.8100, 0.1426],
                [0.8100, 1.0000, 0.2121],
                [0.1426, 0.2121, 1.0000]])
        >>> truncated_embeddings = truncate_embeddings(embeddings, 128)
        >>> truncated_embeddings.shape
        >>> model.similarity(truncated_embeddings, truncated_embeddings)
        tensor([[1.0000, 0.8092, 0.1987],
                [0.8092, 1.0000, 0.2716],
                [0.1987, 0.2716, 1.0000]])

    Returns:
        Union[np.ndarray, torch.Tensor]: Truncated embeddings.
    """
    truncate_dim = _validate_truncate_dim(truncate_dim)
    return embeddings[..., :truncate_dim]


@overload
def select_max_active_dims(embeddings: np.ndarray | torch.Tensor, max_active_dims: int) -> torch.Tensor: ...


@overload
def select_max_active_dims(embeddings: np.ndarray, max_active_dims: None) -> np.ndarray: ...


@overload
def select_max_active_dims(embeddings: torch.Tensor, max_active_dims: None) -> torch.Tensor: ...


def select_max_active_dims(
    embeddings: np.ndarray | torch.Tensor, max_active_dims: int | None
) -> np.ndarray | torch.Tensor:
    """
    Returns a new tensor with only the top-k values (in absolute terms) of each embedding, all others set to zero.

    The input embeddings are never modified in place.

    Args:
        embeddings (Union[np.ndarray, torch.Tensor]): Embeddings to sparsify by keeping only the largest values.
        max_active_dims (Optional[int]): Number of values to keep as non-zeros per embedding. `None` keeps all
            values, returning the embeddings as-is.

    Raises:
        ValueError: If `max_active_dims` is 0 or negative.

    Returns:
        Union[np.ndarray, torch.Tensor]: A new dense tensor of the same shape, with all but the top-k values per
            embedding set to zero. If `max_active_dims` is `None`, the embeddings are returned unchanged.
    """
    if max_active_dims is None:
        return embeddings
    if max_active_dims <= 0:
        raise ValueError(f"max_active_dims must be a positive integer, got {max_active_dims}.")

    embeddings = _convert_to_tensor(embeddings)

    if embeddings.is_sparse:
        embeddings = embeddings.coalesce()
        indices, values = embeddings.indices(), embeddings.values()
        if embeddings.dim() == 1:
            if values.numel() <= max_active_dims:
                return torch.sparse_coo_tensor(indices, values.clone(), embeddings.size()).coalesce()
            _, top_idx = torch.topk(torch.abs(values), k=max_active_dims)
            return torch.sparse_coo_tensor(indices[:, top_idx], values[top_idx], embeddings.size()).coalesce()
        if embeddings.dim() == 2:
            if values.numel() == 0:
                return torch.sparse_coo_tensor(indices, values.clone(), embeddings.size()).coalesce()
            _, counts = torch.unique_consecutive(indices[0], return_counts=True)
            kept = []
            offset = 0
            for count in counts.tolist():
                if count <= max_active_dims:
                    kept.append(torch.arange(offset, offset + count, device=indices.device))
                else:
                    _, top_idx = torch.topk(torch.abs(values[offset : offset + count]), k=max_active_dims)
                    kept.append(offset + top_idx)
                offset += count
            keep = torch.cat(kept)
            return torch.sparse_coo_tensor(indices[:, keep], values[keep], embeddings.size()).coalesce()
        raise ValueError(f"Sparse embeddings with {embeddings.dim()} dimensions are not supported.")

    embedding_dim = embeddings.shape[-1]

    # Get the top-k indices for each embedding (by absolute value)
    _, top_indices = torch.topk(torch.abs(embeddings), k=min(max_active_dims, embedding_dim), dim=-1)

    # topk ran on absolute values, so gather the original (signed) values at those indices
    selected = torch.zeros_like(embeddings)
    selected.scatter_(-1, top_indices, embeddings.gather(-1, top_indices))

    return selected


def repad_flattened_features(features: dict[str, Any]) -> dict[str, Any]:
    """Reverse FA2 input flattening on a features dict, in place.

    When :class:`Transformer` runs with FA2 unpadding, ``DataCollatorWithFlattening`` flattens the
    batch into ``token_embeddings: (1, sum_lens, D)`` / ``input_ids: (1, sum_lens)``, drops
    ``attention_mask``, and writes ``cu_seq_lens_q`` to mark sequence boundaries. This function
    reverses that: pad ``token_embeddings`` and ``input_ids`` back to ``(B, T_max, ...)``, rebuild
    ``attention_mask`` from the cumulative lengths, and drop the FA2-specific keys. Caller is
    responsible for gating on ``cu_seq_lens_q in features``.

    Args:
        features: Features dict containing flat FA2 outputs. Mutated in place.

    Returns:
        The same ``features`` dict, with the standard ``(B, T_max, ...)`` shape restored.
    """
    cu = features["cu_seq_lens_q"].tolist()
    flat_emb = features["token_embeddings"][0]
    flat_ids = features["input_ids"][0]
    features["token_embeddings"] = torch.nn.utils.rnn.pad_sequence(
        [flat_emb[s:e] for s, e in zip(cu[:-1], cu[1:])], batch_first=True, padding_value=0.0
    )
    features["input_ids"] = torch.nn.utils.rnn.pad_sequence(
        [flat_ids[s:e] for s, e in zip(cu[:-1], cu[1:])], batch_first=True, padding_value=0
    )
    lengths = torch.tensor([e - s for s, e in zip(cu[:-1], cu[1:])], device=flat_emb.device)
    T_max = features["input_ids"].shape[1]
    features["attention_mask"] = torch.arange(T_max, device=flat_emb.device).unsqueeze(0) < lengths.unsqueeze(1)
    for key in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "seq_idx", "position_ids"):
        features.pop(key, None)
    return features


def _unpad_token_embeddings(features: dict[str, Any]) -> list[Tensor]:
    embeddings = features["token_embeddings"]
    mask = features.get("attention_mask")
    if mask is not None:
        keep = mask.bool()
        tokens = embeddings[keep]
        if len(embeddings) == 1:
            return [tokens]
        lengths = keep.sum(dim=1).tolist()
        return list(torch.split_with_sizes_copy(tokens, lengths))
    if "cu_seq_lens_q" in features:
        return list(embeddings.squeeze(0).split(features["cu_seq_lens_q"].diff().tolist()))
    return list(embeddings.unbind())


def stack_padded_token_embeddings(embeddings: list[Tensor], masks: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Stack a list of ``(B, T_i, D)`` token embeddings and their ``(B, T_i)`` masks along
    ``dim=1``, padding each column up to the batch-wide max token count.

    Used by multi-vector / late-interaction losses to assemble a ``(B, N, T_max, D)`` document
    tensor plus matching ``(B, N, T_max)`` mask. ``F.pad``'s tail-axis padding handles the token
    dimension (the embedding and batch dims are left alone). Padded positions must be excluded
    downstream via the returned mask (MaxSim already honours it).

    Skips the pad and does a plain stack when every column already shares ``T`` (e.g. a single
    document column). Pads when columns differ, as with independently-padded text columns
    (different per-column batch-longest) or ragged-token-count VLMs (Qwen2-VL family).
    """
    T_max = max(e.size(1) for e in embeddings)
    if any(e.size(1) != T_max for e in embeddings):
        embeddings = [torch.nn.functional.pad(e, (0, 0, 0, T_max - e.size(1))) for e in embeddings]
        masks = [torch.nn.functional.pad(m, (0, T_max - m.size(1))) for m in masks]
    return torch.stack(embeddings, dim=1), torch.stack(masks, dim=1)


def cat_padded_token_embeddings(embeddings: list[Tensor], masks: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Concatenate ``(B_i, T_i, D)`` token-embedding chunks and ``(B_i, T_i)`` mask chunks along
    ``dim=0``, padding each chunk up to the chunk-wide max token count.

    Used by GradCache-style multi-vector losses where each mini-batch is encoded independently
    and the resulting per-mini-batch chunks must be assembled into a single
    ``(sum(B_i), T_max, D)`` tensor + ``(sum(B_i), T_max)`` mask. Native-resolution VLMs
    (Qwen2-VL family) may emit a different ``T`` per mini-batch within the same column.

    Skips the pad entirely when all chunks already share the same ``T`` (text and fixed-resolution
    VLMs), paying a pad only for ragged-token-count VLMs.
    """
    T_max = max(e.size(1) for e in embeddings)
    if any(e.size(1) != T_max for e in embeddings):
        embeddings = [torch.nn.functional.pad(e, (0, 0, 0, T_max - e.size(1))) for e in embeddings]
        masks = [torch.nn.functional.pad(m, (0, T_max - m.size(1))) for m in masks]
    return torch.cat(embeddings, dim=0), torch.cat(masks, dim=0)


def batch_to_device(batch: dict[str, Any], target_device: str | torch.device) -> dict[str, Any]:
    """
    Move the tensors in a batch to a device, including tensors nested in lists, tuples, and dictionaries.

    Args:
        batch: The batch to update in place.
        target_device: The target device (e.g. "cpu", "cuda", "mps").

    Returns:
        The same batch with its tensors on the target device.
    """
    for key, value in batch.items():
        batch[key] = _move_tensors_to_device(value, target_device)
    return batch


def _move_tensors_to_device(value: Any, target_device: str | torch.device) -> Any:
    """Move nested tensors to a device, preserving lists, tuples, dictionaries, and non-tensor values."""
    if isinstance(value, Tensor):
        if torch.device(target_device).type == "cpu":
            return value.cpu() if value.device.type != "cpu" else value
        return value.to(target_device)
    if isinstance(value, dict):
        return {key: _move_tensors_to_device(item, target_device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_tensors_to_device(item, target_device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_tensors_to_device(item, target_device) for item in value)
    return value


def _move_tensors_to_cpu(value: Any) -> Any:
    """Move every tensor inside ``value`` to CPU, keeping the surrounding structure.

    Results leaving a multi-process worker have to make this trip. A tensor still on an accelerator
    crosses the queue as a shared handle, so it stops being readable once
    ``stop_multi_process_pool`` tears the producing worker down. Which shape a chunk comes back as
    depends on the ``encode`` or ``predict`` arguments, so every container has to be walked.
    """
    return _move_tensors_to_device(value, "cpu")


def to_scipy_coo(x: Tensor) -> coo_matrix:
    """
    Converts a sparse PyTorch tensor to a SciPy COO sparse matrix.

    Args:
        x (torch.Tensor): A 2-dimensional sparse PyTorch tensor in COO layout.

    Example:
        >>> import torch
        >>> from sentence_transformers.util import to_scipy_coo
        >>> x = torch.sparse_coo_tensor([[0, 1], [1, 0]], [1.0, 2.0], (3, 3))
        >>> to_scipy_coo(x).toarray()
        array([[0., 1., 0.],
               [2., 0., 0.],
               [0., 0., 0.]], dtype=float32)

    Returns:
        scipy.sparse.coo_matrix: A SciPy COO matrix with the same shape, indices and values as the input tensor.
        Floating-point values with fewer than 32 bits are promoted to float32.
    """
    x = x.coalesce()
    indices = x.indices().cpu().numpy()
    values = _convert_to_float_tensor(x.values().cpu()).numpy()
    return coo_matrix((values, (indices[0], indices[1])), shape=x.shape)


def compute_count_vector(embeddings: torch.Tensor) -> torch.Tensor:
    """
    Compute count vector from sparse embeddings indicating how many samples have non-zero values in each dimension.

    Args:
        embeddings: Sparse tensor of shape (batch_size, vocab_size) or (vocab_size,)

    Returns:
        Count vector of shape (vocab_size,)
    """
    if not embeddings.is_sparse:
        embeddings = embeddings.to_sparse()

    # Coalesce to ensure indices are sorted and unique
    embeddings = embeddings.coalesce()

    count_vector = torch.zeros(embeddings.size(-1), device=embeddings.device, dtype=torch.int32)
    if embeddings.dim() == 1:
        # Single embedding case
        count_vector[embeddings.indices().squeeze()] = 1
        return count_vector
    elif embeddings.dim() == 2:
        # Batch case
        if embeddings.values().numel() > 0:
            indices = embeddings.indices()
            # Count how many samples have non-zero values in each dimension
            unique_dims, counts = torch.unique(indices[1], return_counts=True)
            count_vector[unique_dims] = counts.int()

        return count_vector
    else:
        raise ValueError(f"Expected 1D or 2D tensor, got {embeddings.dim()}D")
