from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Literal

import numpy as np
from torch import Tensor

from .tensor import _tensor_to_numpy

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    import faiss
    import usearch


def _as_embedding_batch(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.ndim == 1 and embeddings.size:
        return embeddings[None, :]
    if embeddings.ndim != 2:
        raise ValueError(f"Expected a nonempty vector or a matrix of embeddings, got shape {embeddings.shape}.")
    return embeddings


def semantic_search_faiss(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray | None = None,
    corpus_index: faiss.Index | None = None,
    corpus_precision: Literal["float32", "uint8", "ubinary"] = "float32",
    top_k: int = 10,
    ranges: np.ndarray | None = None,
    calibration_embeddings: np.ndarray | None = None,
    rescore: bool = True,
    rescore_multiplier: int = 2,
    exact: bool = True,
    output_index: bool = False,
    rescore_corpus_embeddings: np.ndarray | None = None,
) -> tuple[list[list[dict[str, int | float]]], float, faiss.Index]:
    """
    Performs semantic search using the FAISS library.

    Rescoring will be performed if:
    1. `rescore` is True
    2. The query embeddings are not quantized
    3. The corpus is quantized, i.e. the corpus precision is not float32
    Only if these conditions are true, will we search for `top_k * rescore_multiplier` samples and then rescore to only
    keep `top_k`.

    Scalar-quantized candidates are dequantized before rescoring. Use the same `ranges` or
    `calibration_embeddings` that were used to quantize the corpus.

    Args:
        query_embeddings: Embeddings of the query sentences. Ideally not
            quantized to allow for rescoring.
        corpus_embeddings: Embeddings of the corpus sentences. Either
            `corpus_embeddings` or `corpus_index` should be used, not
            both. The embeddings can be quantized to "uint8" or
            "ubinary" for more efficient search.
        corpus_index: FAISS index for the corpus sentences. Either
            `corpus_embeddings` or `corpus_index` should be used, not
            both.
        corpus_precision: Precision of the corpus embeddings. The
            options are "float32", "uint8", or "ubinary". Default is
            "float32".
        top_k: Number of top results to retrieve. Default is 10.
        ranges: Ranges for scalar quantization and rescoring. The ranges refer to the
            minimum and maximum values for each dimension. So, it's a 2D
            array with shape (2, embedding_dim). Default is None, which
            means that the ranges will be calculated from the
            calibration embeddings.
        calibration_embeddings: Embeddings used for calibration during
            scalar quantization. The calibration embeddings can be used to compute ranges,
            i.e. the minimum and maximum values for each dimension.
            If neither calibration source is given, uint8 search falls back
            to the query embeddings (not recommended). This fallback is
            not used for `rescore_corpus_embeddings`.
        rescore: Whether to perform rescoring. Note that rescoring still
            will only be used if the query embeddings are not quantized
            and the corpus is quantized, i.e. the corpus precision is
            not "float32". Default is True.
        rescore_multiplier: Oversampling factor for rescoring. The code
            will now search `top_k * rescore_multiplier` samples and
            then rescore to only keep `top_k`. Default is 2.
        exact: Whether to use exact search or approximate search.
            Default is True.
        output_index: Whether to output the FAISS index used for the
            search. Default is False.
        rescore_corpus_embeddings: Optional int8 or uint8 matrix for rescoring an
            ``"ubinary"`` shortlist instead of scoring the unpacked bits. Requires
            float queries, ``rescore=True`` and the ``ranges`` or ``calibration_embeddings``
            used to quantize this matrix. Its shape must be ``(num_documents, embedding_dim)``
            and FAISS IDs must be row numbers in this matrix. A memory-mapped array
            can be used to load only the shortlisted rows for each query.

    Returns:
        A tuple containing a list of search results and the time taken
        for the search. If `output_index` is True, the tuple will also
        contain the FAISS index used for the search.

    Raises:
        ValueError: If both `corpus_embeddings` and `corpus_index` are
            provided or if neither is provided.
        ValueError: If `corpus_precision` is not "float32", "uint8", or
            "ubinary".
        ValueError: If `rescore_corpus_embeddings` is incompatible with the search or lacks calibration.

    The list of search results is in the format: [[{"corpus_id": int, "score": float}, ...], ...]
    Each query yields at most `top_k` results, and fewer when the index holds fewer matches.
    The time taken for the search is a float value.
    """
    import faiss

    if corpus_embeddings is not None and corpus_index is not None:
        raise ValueError("Only corpus_embeddings or corpus_index should be used, not both.")
    if corpus_embeddings is None and corpus_index is None:
        raise ValueError("Either corpus_embeddings or corpus_index should be used.")
    if corpus_precision not in ["float32", "uint8", "ubinary"]:
        raise ValueError('corpus_precision must be "float32", "uint8", or "ubinary" for faiss')

    query_embeddings = _as_embedding_batch(query_embeddings)
    if corpus_embeddings is not None:
        corpus_embeddings = _as_embedding_batch(corpus_embeddings)

    if rescore_corpus_embeddings is not None:
        if not rescore or corpus_precision != "ubinary" or not np.issubdtype(query_embeddings.dtype, np.floating):
            raise ValueError(
                'rescore_corpus_embeddings requires rescore=True, corpus_precision="ubinary" and float queries.'
            )
        if rescore_corpus_embeddings.dtype not in (np.int8, np.uint8):
            raise ValueError("rescore_corpus_embeddings must contain int8 or uint8 codes.")
        rescore_precision = rescore_corpus_embeddings.dtype.name
        num_docs = len(corpus_embeddings) if corpus_embeddings is not None else corpus_index.ntotal
        dim = query_embeddings.shape[-1]
        if rescore_corpus_embeddings.shape != (num_docs, dim):
            raise ValueError(f"rescore_corpus_embeddings must have shape ({num_docs}, {dim}).")
        if ranges is None:
            if calibration_embeddings is None:
                raise ValueError("Provide the ranges or calibration_embeddings used for rescore_corpus_embeddings.")
            ranges = _get_quantization_ranges(query_embeddings, rescore_precision, calibration_embeddings)
        if ranges.shape != (2, dim):
            raise ValueError(f"Rescoring ranges must have shape (2, {dim}).")

    if corpus_embeddings is not None:
        if corpus_precision in ("float32", "uint8"):
            if exact:
                corpus_index = faiss.IndexFlatIP(corpus_embeddings.shape[1])
            else:
                corpus_index = faiss.IndexHNSWFlat(corpus_embeddings.shape[1], 16, faiss.METRIC_INNER_PRODUCT)

        elif corpus_precision == "ubinary":
            if exact:
                corpus_index = faiss.IndexBinaryFlat(corpus_embeddings.shape[1] * 8)
            else:
                corpus_index = faiss.IndexBinaryHNSW(corpus_embeddings.shape[1] * 8, 16)

        corpus_index.add(corpus_embeddings)

    # If rescoring is enabled and the query embeddings are in float32, we need to quantize them
    # to the same precision as the corpus embeddings. Also update the top_k value to account for the
    # rescore_multiplier
    rescore_embeddings = None
    k = top_k
    if query_embeddings.dtype not in (np.uint8, np.int8):
        if rescore:
            if corpus_precision != "float32":
                rescore_embeddings = query_embeddings
                k *= rescore_multiplier
            else:
                logger.warning(
                    "Rescoring is enabled but the corpus is not quantized. Either pass `rescore=False` or "
                    'quantize the corpus embeddings with `quantize_embeddings(embeddings, precision="...") `'
                    'and pass `corpus_precision="..."` to `semantic_search_faiss`.'
                )

        if rescore_embeddings is not None and corpus_precision == "uint8" and ranges is None:
            ranges = _get_quantization_ranges(query_embeddings, corpus_precision, calibration_embeddings)
        query_embeddings = quantize_embeddings(
            query_embeddings,
            precision=corpus_precision,
            ranges=ranges,
            calibration_embeddings=calibration_embeddings,
        )
    elif rescore:
        logger.warning(
            "Rescoring is enabled but the query embeddings are quantized. Either pass `rescore=False` or don't quantize the query embeddings."
        )

    # Perform the search using the FAISS index
    start_t = time.time()
    scores, indices = corpus_index.search(query_embeddings, k)

    # If rescoring is enabled, we need to rescore the results using the rescore_embeddings
    if rescore_embeddings is not None:
        if rescore_corpus_embeddings is not None and (
            np.any(indices < -1) or np.any(indices >= len(rescore_corpus_embeddings))
        ):
            raise ValueError("FAISS IDs must be row numbers in rescore_corpus_embeddings.")
        # FAISS pads short result sets with index -1, and reconstruct(-1) reads out of bounds
        # (or segfaults on an empty index), so the padding slots get a zero placeholder instead
        if corpus_precision == "ubinary":
            zero_embedding = np.zeros(corpus_index.d // 8, dtype=np.uint8)
        else:
            zero_embedding = np.zeros(corpus_index.d, dtype=np.float32)
        rescored_scores = np.empty(indices.shape, dtype=np.float64)
        for i, query_indices in enumerate(indices):
            if rescore_corpus_embeddings is not None:
                # Never read a padding ID as the last row of a memory-mapped corpus.
                valid = query_indices != -1
                candidates = rescore_corpus_embeddings[query_indices[valid]]
                rescored_scores[i, valid] = _rescore_candidates(
                    rescore_embeddings[i], candidates, rescore_precision, ranges
                )
                continue
            candidates = np.array(
                [corpus_index.reconstruct(idx.item()) if idx != -1 else zero_embedding for idx in query_indices]
            )
            rescored_scores[i] = _rescore_candidates(rescore_embeddings[i], candidates, corpus_precision, ranges)
        # Disqualify the padding slots so their placeholder scores cannot outrank real candidates
        rescored_scores[indices == -1] = -np.inf
        rescored_indices = np.argsort(-rescored_scores)[:, :top_k]
        indices = indices[np.arange(len(query_embeddings))[:, None], rescored_indices]
        scores = rescored_scores[np.arange(len(query_embeddings))[:, None], rescored_indices]

    delta_t = time.time() - start_t

    # FAISS pads short result sets with index -1, which would otherwise resolve to the last corpus entry
    outputs = (
        [
            [
                {"corpus_id": int(neighbor), "score": float(score)}
                for score, neighbor in zip(scores[query_id], indices[query_id])
                if neighbor != -1
            ]
            for query_id in range(len(query_embeddings))
        ],
        delta_t,
    )
    if output_index:
        outputs = (*outputs, corpus_index)
    return outputs


def semantic_search_usearch(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray | None = None,
    corpus_index: usearch.index.Index | None = None,
    corpus_precision: Literal["float32", "int8", "ubinary", "binary"] = "float32",
    top_k: int = 10,
    ranges: np.ndarray | None = None,
    calibration_embeddings: np.ndarray | None = None,
    rescore: bool = True,
    rescore_multiplier: int = 2,
    exact: bool = True,
    output_index: bool = False,
) -> tuple[list[list[dict[str, int | float]]], float, usearch.index.Index]:
    """
    Performs semantic search using the usearch library.

    Rescoring will be performed if:
    1. `rescore` is True
    2. The query embeddings are not quantized
    3. The corpus is quantized, i.e. the corpus precision is not float32
    Only if these conditions are true, will we search for `top_k * rescore_multiplier` samples and then rescore to only
    keep `top_k`.

    Scalar-quantized candidates are dequantized before rescoring. Use the same `ranges` or
    `calibration_embeddings` that were used to quantize the corpus.

    Args:
        query_embeddings: Embeddings of the query sentences. Ideally not
            quantized to allow for rescoring.
        corpus_embeddings: Embeddings of the corpus sentences. Either
            `corpus_embeddings` or `corpus_index` should be used, not
            both. The embeddings can be quantized to "int8", "ubinary",
            or "binary" for more efficient search.
        corpus_index: usearch index for the corpus sentences. Either
            `corpus_embeddings` or `corpus_index` should be used, not
            both.
        corpus_precision: Precision of the corpus embeddings. The
            options are "float32", "int8", "ubinary", or "binary".
            Default is "float32". Use "float32" for floating-point embeddings,
            even if a supplied index stores them as float16 or bfloat16.
        top_k: Number of top results to retrieve. Default is 10.
        ranges: Ranges for quantization of embeddings. This is only used
            for int8 quantization, where the ranges refer to the
            minimum and maximum values for each dimension. So, it's a 2D
            array with shape (2, embedding_dim). Default is None, which
            means that the ranges will be calculated from the
            calibration embeddings.
        calibration_embeddings: Embeddings used for calibration during
            quantization. This is only used for int8 quantization, where
            the calibration embeddings can be used to compute ranges,
            i.e. the minimum and maximum values for each dimension.
            Default is None, which means that the ranges will be
            calculated from the query embeddings. This is not
            recommended.
        rescore: Whether to perform rescoring. Note that rescoring still
            will only be used if the query embeddings are not quantized
            and the corpus is quantized, i.e. the corpus precision is
            not "float32". Default is True.
        rescore_multiplier: Oversampling factor for rescoring. The code
            will now search `top_k * rescore_multiplier` samples and
            then rescore to only keep `top_k`. Default is 2.
        exact: Whether to use exact search or approximate search.
            Default is True.
        output_index: Whether to output the usearch index used for the
            search. Default is False.

    Returns:
        A tuple containing a list of search results and the time taken
        for the search. If `output_index` is True, the tuple will also
        contain the usearch index used for the search.

    Raises:
        ValueError: If both `corpus_embeddings` and `corpus_index` are
            provided or if neither is provided.
        ValueError: If `corpus_precision` is not "float32", "int8",
            "ubinary", or "binary".

    The list of search results is in the format: [[{"corpus_id": int, "score": float}, ...], ...]
    Each query yields at most `top_k` results, and fewer when the index holds fewer matches.
    The time taken for the search is a float value.
    """
    from usearch.index import Index

    if corpus_embeddings is not None and corpus_index is not None:
        raise ValueError("Only corpus_embeddings or corpus_index should be used, not both.")
    if corpus_embeddings is None and corpus_index is None:
        raise ValueError("Either corpus_embeddings or corpus_index should be used.")
    if corpus_precision not in ["float32", "int8", "ubinary", "binary"]:
        raise ValueError('corpus_precision must be "float32", "int8", "ubinary", or "binary" for usearch')

    query_embeddings = _as_embedding_batch(query_embeddings)
    if corpus_embeddings is not None:
        corpus_embeddings = _as_embedding_batch(corpus_embeddings)
        if corpus_precision == "float32":
            corpus_index = Index(
                ndim=corpus_embeddings.shape[1],
                metric="cos",
                dtype="f32",
            )
        elif corpus_precision == "int8":
            corpus_index = Index(
                ndim=corpus_embeddings.shape[1],
                metric="ip",
                dtype="i8",
            )
        elif corpus_precision in ("binary", "ubinary"):
            corpus_index = Index(
                ndim=corpus_embeddings.shape[1] * 8,
                metric="hamming",
                dtype="b1",
            )
            if corpus_precision == "binary":
                # A b1 index reads raw bytes, so undo the -128 offset that `quantize_embeddings` applied
                corpus_embeddings = corpus_embeddings.view(np.uint8) ^ 0x80
        corpus_index.add(np.arange(len(corpus_embeddings)), corpus_embeddings)

    # If rescoring is enabled and the query embeddings are in float32, we need to quantize them
    # to the same precision as the corpus embeddings. Also update the top_k value to account for the
    # rescore_multiplier
    rescore_embeddings = None
    k = top_k
    if query_embeddings.dtype not in (np.uint8, np.int8):
        if rescore:
            if corpus_precision != "float32":
                rescore_embeddings = query_embeddings
                k *= rescore_multiplier
            else:
                logger.warning(
                    "Rescoring is enabled but the corpus is not quantized. Either pass `rescore=False` or "
                    'quantize the corpus embeddings with `quantize_embeddings(embeddings, precision="...") `'
                    'and pass `corpus_precision="..."` to `semantic_search_usearch`.'
                )

        if rescore_embeddings is not None and corpus_precision == "int8" and ranges is None:
            ranges = _get_quantization_ranges(query_embeddings, corpus_precision, calibration_embeddings)
        query_embeddings = quantize_embeddings(
            query_embeddings,
            precision=corpus_precision,
            ranges=ranges,
            calibration_embeddings=calibration_embeddings,
        )
    elif rescore:
        logger.warning(
            "Rescoring is enabled but the query embeddings are quantized. Either pass `rescore=False` or don't quantize the query embeddings."
        )

    # Perform the search using the usearch index
    start_t = time.time()
    if corpus_precision == "binary":
        query_embeddings = query_embeddings.view(np.uint8) ^ 0x80
    matches = corpus_index.search(query_embeddings, count=k, exact=exact)
    scores = matches.distances
    indices = matches.keys

    if scores.ndim < 2:
        scores = np.atleast_2d(scores)
    if indices.ndim < 2:
        indices = np.atleast_2d(indices)

    # usearch pads short result sets and reports the real match count in `counts`, so validity is
    # tracked beside the keys rather than in them. A single query returns `Matches`, which has neither.
    counts = np.reshape(getattr(matches, "counts", indices.shape[1]), (-1, 1))
    valid = np.arange(indices.shape[1]) < counts

    # If rescoring is enabled, we need to rescore the results using the rescore_embeddings
    if rescore_embeddings is not None and valid.any():
        # get() has no key for the padding slots, so look up any real key there as a placeholder and
        # disqualify its score below
        safe_indices = np.where(valid, indices, indices[valid][0])
        rescored_scores = np.empty(indices.shape, dtype=np.float64)
        for i, query_indices in enumerate(safe_indices):
            candidates = np.asarray(corpus_index.get(query_indices))
            rescored_scores[i] = _rescore_candidates(rescore_embeddings[i], candidates, corpus_precision, ranges)
        # Disqualify the padding slots so their placeholder scores cannot outrank real candidates
        rescored_scores[~valid] = -np.inf
        query_ids = np.arange(len(query_embeddings))[:, None]
        rescored_indices = np.argsort(-rescored_scores)[:, :top_k]
        indices = indices[query_ids, rescored_indices]
        scores = rescored_scores[query_ids, rescored_indices]
        valid = valid[query_ids, rescored_indices]

    delta_t = time.time() - start_t

    # Drop the padding slots (marked invalid above) so short result sets don't surface duplicated corpus
    # entries with meaningless (NaN or -inf) scores.
    outputs = (
        [
            [
                {"corpus_id": int(neighbor), "score": float(score)}
                for score, neighbor, is_valid in zip(scores[query_id], indices[query_id], valid[query_id])
                if is_valid
            ]
            for query_id in range(len(query_embeddings))
        ],
        delta_t,
    )
    if output_index:
        outputs = (*outputs, corpus_index)
    return outputs


def _rescore_candidates(
    query: np.ndarray, candidates: np.ndarray, precision: str, ranges: np.ndarray | None
) -> np.ndarray:
    """Expand one query's candidate vectors and return their dot products."""
    if precision in ("binary", "ubinary"):
        # A packed vector can have padding bits in its last byte.
        candidates = np.unpackbits(candidates.astype(np.uint8, copy=False), axis=-1)[..., : query.shape[-1]]
    candidates = candidates.astype(int)
    if precision in ("int8", "uint8"):
        candidates = _dequantize_embeddings(candidates, precision, ranges)
    return np.einsum("j,kj->k", query, candidates)


def _get_quantization_ranges(
    embeddings: np.ndarray,
    precision: Literal["int8", "uint8"],
    calibration_embeddings: np.ndarray | None,
) -> np.ndarray:
    if calibration_embeddings is None:
        if embeddings.ndim == 1 or embeddings.shape[0] == 1:
            raise ValueError(
                f"Cannot compute {precision} quantization ranges from a single embedding. "
                "Call `quantize_embeddings` with `ranges` or `calibration_embeddings` "
                "from a representative set of embeddings instead."
            )
        if embeddings.shape[0] < 100:
            logger.warning(
                f"Computing {precision} quantization buckets based on {len(embeddings)} embeddings."
                f" {precision} quantization is more stable with `ranges` calculated from more embeddings "
                "or a `calibration_embeddings` that can be used to calculate the buckets."
            )
        calibration_embeddings = embeddings
    return np.vstack((np.min(calibration_embeddings, axis=0), np.max(calibration_embeddings, axis=0)))


def _dequantize_embeddings(
    embeddings: np.ndarray,
    precision: Literal["int8", "uint8"],
    ranges: np.ndarray,
) -> np.ndarray:
    """Restore scalar-quantized candidates to the coordinate system of the float query."""
    ranges = ranges.astype(np.float32, copy=False)
    steps = (ranges[1] - ranges[0]) / 255
    steps = np.where(steps == 0, 1, steps)
    # Convert before undoing the signed offset to avoid overflowing int8.
    embeddings = embeddings.astype(np.float64)
    if precision == "int8":
        embeddings += 128
    return embeddings * steps + ranges[0]


def quantize_embeddings(
    embeddings: Tensor | np.ndarray | list[Tensor] | list[np.ndarray],
    precision: Literal["float32", "int8", "uint8", "binary", "ubinary"],
    ranges: np.ndarray | None = None,
    calibration_embeddings: np.ndarray | None = None,
) -> np.ndarray | list[np.ndarray]:
    """
    Quantizes embeddings to a lower precision. This can be used to reduce the memory footprint and increase the
    speed of similarity search. The supported precisions are "float32", "int8", "uint8", "binary", and "ubinary".

    Args:
        embeddings: Unquantized (e.g. float) embeddings to quantize
            to a given precision.
        precision: The precision to convert to. Options are "float32",
            "int8", "uint8", "binary", "ubinary".
        ranges (Optional[np.ndarray]): Ranges for quantization of
            embeddings. This is only used for int8 and uint8 quantization,
            where the ranges refer to the minimum and maximum values for each
            dimension. So, it's a 2D array with shape (2,
            embedding_dim). Default is None, which means that the ranges
            will be calculated from the calibration embeddings.
        calibration_embeddings (Optional[np.ndarray]): Embeddings used
            for calibration during quantization. This is only used for
            int8 and uint8 quantization, where the calibration embeddings
            can be used to compute ranges, i.e. the minimum and maximum
            values for each dimension. Default is None, which means that
            the ranges will be calculated from the embeddings. This is
            not recommended.

    Returns:
        Quantized embeddings with the specified precision. For a list of multi-vector matrices (variable-length
        ``(num_tokens, dim)`` arrays), returns a list of quantized matrices with shared per-dimension buckets.

    Raises:
        ValueError: If int8 or uint8 ranges would have to be inferred from a single embedding without
            explicit `ranges` or `calibration_embeddings`.
    """
    if isinstance(embeddings, Tensor):
        embeddings = _tensor_to_numpy(embeddings)
    elif isinstance(embeddings, list):
        if not embeddings:
            return []
        if isinstance(embeddings[0], Tensor):
            embeddings = [_tensor_to_numpy(embedding) for embedding in embeddings]
        if isinstance(embeddings[0], np.ndarray) and embeddings[0].ndim == 2:
            # Calibrate once so all documents use the same ranges.
            if precision.endswith("int8") and ranges is None:
                calibration_data = (
                    np.concatenate(embeddings, axis=0) if calibration_embeddings is None else calibration_embeddings
                )
                if len(calibration_data):
                    ranges = _get_quantization_ranges(calibration_data, precision, calibration_embeddings)
            return [
                quantize_embeddings(
                    matrix, precision=precision, ranges=ranges, calibration_embeddings=calibration_embeddings
                )
                for matrix in embeddings
            ]
        embeddings = np.array(embeddings)
    if embeddings.dtype in (np.uint8, np.int8):
        raise Exception("Embeddings to quantize must be float rather than int8 or uint8.")

    if embeddings.ndim == 2 and embeddings.shape[0] == 0:
        # A (0, dim) matrix (e.g. a fully-masked multi-vector document) has nothing to calibrate or
        # pack: return the correctly-shaped empty output for the precision.
        dim = embeddings.shape[1]
        if precision.endswith("int8"):
            return np.zeros((0, dim), dtype=np.int8 if precision == "int8" else np.uint8)
        if precision.endswith("binary"):
            return np.zeros((0, (dim + 7) // 8), dtype=np.int8 if precision == "binary" else np.uint8)

    if precision == "float32":
        return embeddings.astype(np.float32)

    if precision in ("int8", "uint8"):
        # Either use the 1. provided ranges, 2. the calibration dataset or 3. the provided embeddings
        if ranges is None:
            ranges = _get_quantization_ranges(embeddings, precision, calibration_embeddings)
        ranges = ranges.astype(np.float32, copy=False)
        starts = ranges[0, :]
        steps = (ranges[1, :] - starts) / 255
        steps = np.where(steps == 0, 1, steps)

        q_vals = embeddings - starts
        q_vals /= steps
        np.floor(q_vals, out=q_vals)
        np.clip(q_vals, 0, 255, out=q_vals)
        if precision == "int8":
            q_vals -= 128
        return q_vals.astype(precision)

    if precision == "binary":
        return (np.packbits(embeddings > 0, axis=-1) - 128).astype(np.int8)

    if precision == "ubinary":
        return np.packbits(embeddings > 0, axis=-1)

    raise ValueError(f"Precision {precision!r} is not supported")
