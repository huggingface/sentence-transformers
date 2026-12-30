from __future__ import annotations

import heapq
import logging
from collections.abc import Callable
from itertools import islice
from operator import itemgetter
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from tqdm.autonotebook import trange

from .similarity import cos_sim, dot_score
from .tensor import _convert_to_batch_tensor, _convert_to_tensor, normalize_embeddings

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sentence_transformers.sentence_transformer.model import SentenceTransformer


def paraphrase_mining(
    model: SentenceTransformer,
    sentences: list[str],
    show_progress_bar: bool = False,
    batch_size: int = 32,
    query_chunk_size: int = 5000,
    corpus_chunk_size: int = 100000,
    max_pairs: int = 500000,
    top_k: int = 100,
    score_function: Callable[[Tensor, Tensor], Tensor] = cos_sim,
    truncate_dim: int | None = None,
    prompt_name: str | None = None,
    prompt: str | None = None,
) -> list[list[float | int]]:
    """
    Given a list of sentences / texts, this function performs paraphrase mining. It compares all sentences against all
    other sentences and returns a list with the pairs that have the highest cosine similarity score.

    Args:
        model (SentenceTransformer): SentenceTransformer model for embedding computation
        sentences (List[str]): A list of strings (texts or sentences)
        show_progress_bar (bool, optional): Show progress during encoding and pairwise comparison. Defaults to False.
        batch_size (int, optional): Number of texts that are encoded simultaneously by the model. Defaults to 32.
        query_chunk_size (int, optional): Search for most similar pairs for #query_chunk_size at the same time. Decrease, to lower memory footprint (increases run-time). Defaults to 5000.
        corpus_chunk_size (int, optional): Compare a sentence simultaneously against #corpus_chunk_size other sentences. Decrease, to lower memory footprint (increases run-time). Defaults to 100000.
        max_pairs (int, optional): Maximal number of text pairs returned. Defaults to 500000.
        top_k (int, optional): For each sentence, we retrieve up to top_k other sentences. Defaults to 100.
        score_function (Callable[[Tensor, Tensor], Tensor], optional): Function for computing scores. Assumed to be symmetric,
            since only one direction's score is kept for each pair. By default, cosine similarity. Defaults to cos_sim.
        truncate_dim (int, optional): The dimension to truncate sentence embeddings to. If None, uses the model's ones. Defaults to None.
        prompt_name (Optional[str], optional): The name of a predefined prompt to use when encoding the sentence.
            It must match a key in the model `prompts` dictionary, which can be set during model initialization
            or loaded from the model configuration.

            Ignored if `prompt` is provided. Defaults to None.

        prompt (Optional[str], optional): A raw prompt string to prepend directly to the input sentence during encoding.

            For instance, `prompt="query: "` transforms the sentence "What is the capital of France?" into:
            "query: What is the capital of France?". Use this to override the prompt logic entirely and supply your own prefix.
            This takes precedence over `prompt_name`. Defaults to None.

    Returns:
        List[List[Union[float, int]]]: Returns a list of triplets with the format [score, id1, id2]
    """

    # Compute embedding for the sentences
    embeddings = model.encode(
        sentences,
        show_progress_bar=show_progress_bar,
        batch_size=batch_size,
        convert_to_tensor=True,
        truncate_dim=truncate_dim,
        prompt_name=prompt_name,
        prompt=prompt,
    )

    return paraphrase_mining_embeddings(
        embeddings,
        query_chunk_size=query_chunk_size,
        corpus_chunk_size=corpus_chunk_size,
        max_pairs=max_pairs,
        top_k=top_k,
        score_function=score_function,
        show_progress_bar=show_progress_bar,
    )


def _topk_for_paraphrase_mining(
    scores: Tensor, k: int, num_sentences: int, small_chunks: bool, sentence_ids: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Keep the k highest scores, preferring earlier sentences when the cutoff splits a tie."""
    # A stable sort avoids synchronizing CUDA for every small tile to find tied rows.
    if small_chunks and scores.is_cuda:
        values, indices = scores.sort(dim=1, descending=True, stable=True)
        return values[:, :k], indices[:, :k]

    values, indices = scores.topk(min(k + 1, scores.size(1)), dim=1)
    if values.size(1) <= k:
        return values, indices

    tied_rows = (values[:, k - 1] == values[:, k]).nonzero(as_tuple=True)[0]
    values, indices = values[:, :k], indices[:, :k]
    if len(tied_rows):
        # Limit each block of int64 tie-break keys to about 32 MB, or one row for very wide chunks.
        for rows in tied_rows.split(max(1, 4_000_000 // scores.size(1))):
            tied_scores = scores if len(rows) == len(scores) else scores[rows]
            cutoff = values[rows, -1:]
            # Chunk columns are already in sentence order. Merged candidates carry their original IDs.
            ids = torch.arange(scores.size(1), device=scores.device) if sentence_ids is None else sentence_ids[rows]
            # Keep every score above the cutoff, then fill the remaining slots by sentence index.
            keys = torch.where(tied_scores <= cutoff, ids, -1)
            keys.masked_fill_(tied_scores < cutoff, num_sentences)
            positions = keys.topk(k, dim=1, largest=False, sorted=False).indices
            indices[rows] = positions
            values[rows] = tied_scores.gather(1, positions)
            del keys, tied_scores
    return values, indices


def paraphrase_mining_embeddings(
    embeddings: Tensor,
    query_chunk_size: int = 5000,
    corpus_chunk_size: int = 100000,
    max_pairs: int = 500000,
    top_k: int = 100,
    score_function: Callable[[Tensor, Tensor], Tensor] = cos_sim,
    show_progress_bar: bool = False,
) -> list[list[float | int]]:
    """
    Given a list of sentences / texts, this function performs paraphrase mining. It compares all sentences against all
    other sentences and returns a list with the pairs that have the highest cosine similarity score.

    Args:
        embeddings (Tensor): A tensor with the embeddings
        query_chunk_size (int): Search for most similar pairs for #query_chunk_size at the same time. Decrease, to lower memory footprint (increases run-time).
        corpus_chunk_size (int): Compare a sentence simultaneously against #corpus_chunk_size other sentences. Decrease, to lower memory footprint (increases run-time).
        max_pairs (int): Maximal number of text pairs returned.
        top_k (int): For each sentence, we retrieve up to top_k other sentences.
            Ties are broken by earlier position in the input.
        score_function (Callable[[Tensor, Tensor], Tensor]): Function for computing scores. Assumed to be symmetric,
            since only one direction's score is kept for each pair. By default, cosine similarity.
        show_progress_bar (bool, optional): Show progress over query chunks. Defaults to False.

    Returns:
        List[List[Union[float, int]]]: Returns a list of triplets with the format [score, id1, id2]
    """

    # Use the same selection for every chunk and merge. Stable sorting preserves input order
    # among ties because each new chunk follows all earlier candidates. Bound both sort dimensions.
    n, k = len(embeddings), top_k + 1  # Reserve one slot for a self-match.
    small_chunks = max(query_chunk_size, corpus_chunk_size, 2 * k) <= 1024

    pairs = []  # Min-heap of (score, i, j) with i < j, capped at max_pairs entries
    queued_pairs = set()  # The (i, j) of every pair currently in `pairs`
    min_score = float("-inf")

    for query_start_idx in trange(
        0, len(embeddings), query_chunk_size, desc="Mining paraphrases", disable=not show_progress_bar
    ):
        query_embeddings = embeddings[query_start_idx : query_start_idx + query_chunk_size]

        # Keep each query's top_k across all corpus chunks, so the candidates don't depend on corpus_chunk_size
        scores_top_k_values, scores_top_k_idx = None, None
        for corpus_start_idx in range(0, len(embeddings), corpus_chunk_size):
            scores = score_function(
                query_embeddings, embeddings[corpus_start_idx : corpus_start_idx + corpus_chunk_size]
            ).detach()
            chunk_values, chunk_idx = _topk_for_paraphrase_mining(scores, k, n, small_chunks)
            del scores
            chunk_idx = chunk_idx + corpus_start_idx

            if scores_top_k_values is None:
                scores_top_k_values, scores_top_k_idx = chunk_values, chunk_idx
            else:
                values = torch.cat([scores_top_k_values, chunk_values], dim=1)
                idx = torch.cat([scores_top_k_idx, chunk_idx], dim=1)
                scores_top_k_values, top_pos = _topk_for_paraphrase_mining(values, k, n, small_chunks, idx)
                scores_top_k_idx = torch.gather(idx, 1, top_pos)

        scores_top_k_values = scores_top_k_values.cpu().tolist()
        scores_top_k_idx = scores_top_k_idx.cpu().tolist()

        for query_itr in range(len(scores_top_k_values)):
            i = query_start_idx + query_itr
            # Sort just the shortlist by descending score and then ascending sentence index.
            neighbours = [
                (-score, j) for j, score in zip(scores_top_k_idx[query_itr], scores_top_k_values[query_itr]) if i != j
            ]
            neighbours.sort()
            for neg_score, j in neighbours[:top_k]:
                score = -neg_score
                if score <= min_score:
                    break

                pair = (i, j) if i < j else (j, i)
                if pair in queued_pairs:
                    continue

                queued_pairs.add(pair)
                if len(pairs) < max_pairs:
                    heapq.heappush(pairs, (score, *pair))
                else:
                    evicted = heapq.heappushpop(pairs, (score, *pair))
                    queued_pairs.discard(evicted[1:])
                    min_score = evicted[0]

    # Highest scores first
    return sorted(([score, i, j] for score, i, j in pairs), key=lambda x: x[0], reverse=True)


def information_retrieval(*args, **kwargs) -> list[list[dict[str, int | float]]]:
    """This function is deprecated. Use semantic_search instead"""
    return semantic_search(*args, **kwargs)


def semantic_search(
    query_embeddings: Tensor,
    corpus_embeddings: Tensor,
    query_chunk_size: int = 100,
    corpus_chunk_size: int = 500000,
    top_k: int = 10,
    score_function: Callable[[Tensor, Tensor], Tensor] = cos_sim,
) -> list[list[dict[str, int | float]]]:
    """
    This function performs by default a cosine similarity search between a list of query embeddings  and a list of corpus embeddings.
    It can be used for Information Retrieval / Semantic Search for corpora up to about 1 Million entries.

    Args:
        query_embeddings (:class:`~torch.Tensor`): A single query vector or a matrix of query embeddings. Can be a sparse COO tensor.
        corpus_embeddings (:class:`~torch.Tensor`): A matrix with one embedding per document. Can be a sparse COO tensor.
        query_chunk_size (int, optional): Process 100 queries simultaneously. Increasing that value increases the speed, but requires more memory. Defaults to 100.
        corpus_chunk_size (int, optional): Scans the corpus 500k entries at a time. Increasing that value increases the speed, but requires more memory. Defaults to 500000.
        top_k (int, optional): Retrieve top k matching entries. Defaults to 10.
        score_function (Callable[[:class:`~torch.Tensor`, :class:`~torch.Tensor`], :class:`~torch.Tensor`], optional): Function for computing scores. By default, cosine similarity.

    Returns:
        List[List[Dict[str, Union[int, float]]]]: A list with one entry for each query. Each entry is a list of dictionaries with the keys 'corpus_id' and 'score', sorted by decreasing cosine similarity scores.
    """

    query_embeddings = _convert_to_tensor(query_embeddings)
    corpus_embeddings = _convert_to_tensor(corpus_embeddings)

    if len(query_embeddings) == 0:
        return []

    if query_embeddings.ndim == 1:
        query_embeddings = query_embeddings.unsqueeze(0)
    if corpus_embeddings.ndim == 1 and corpus_embeddings.numel():
        corpus_embeddings = corpus_embeddings.unsqueeze(0)

    # Check that corpus and queries are on the same device
    if corpus_embeddings.device != query_embeddings.device:
        query_embeddings = query_embeddings.to(corpus_embeddings.device)

    queries_result_list = [[] for _ in range(len(query_embeddings))]

    # cos_sim normalizes both of its inputs on every call, which would renormalize the same corpus chunk once per
    # query chunk. Normalizing each corpus chunk once and taking the dot product computes the exact same scores.
    normalize_chunks = score_function is cos_sim

    # Iterate over chunks of the corpus. The corpus chunks are the outer loop so that each one is only prepared once,
    # while every query still receives the corpus chunks in order.
    for corpus_start_idx in range(0, len(corpus_embeddings), corpus_chunk_size):
        corpus_end_idx = min(corpus_start_idx + corpus_chunk_size, len(corpus_embeddings))
        if corpus_embeddings.is_sparse:
            indices = torch.arange(corpus_start_idx, corpus_end_idx, device=corpus_embeddings.device)
            corpus_chunk = corpus_embeddings.index_select(0, indices)
        else:
            corpus_chunk = corpus_embeddings[corpus_start_idx:corpus_end_idx]
        if normalize_chunks:
            corpus_chunk = normalize_embeddings(_convert_to_batch_tensor(corpus_chunk))

        for query_start_idx in range(0, len(query_embeddings), query_chunk_size):
            query_end_idx = min(query_start_idx + query_chunk_size, len(query_embeddings))
            if query_embeddings.is_sparse:
                indices = torch.arange(query_start_idx, query_end_idx, device=query_embeddings.device)
                query_chunk = query_embeddings.index_select(0, indices)
            else:
                query_chunk = query_embeddings[query_start_idx:query_end_idx]

            # Compute cosine similarities
            if normalize_chunks:
                cos_scores = dot_score(normalize_embeddings(_convert_to_batch_tensor(query_chunk)), corpus_chunk)
            else:
                cos_scores = score_function(query_chunk, corpus_chunk)

            # Get top-k scores
            cos_scores_top_k_values, cos_scores_top_k_idx = torch.topk(
                cos_scores, min(top_k, len(cos_scores[0])), dim=1, largest=True, sorted=False
            )
            del cos_scores
            cos_scores_top_k_values = cos_scores_top_k_values.cpu().tolist()
            cos_scores_top_k_idx = (cos_scores_top_k_idx + corpus_start_idx).cpu().tolist()

            for query_results, corpus_ids, scores in zip(
                queries_result_list[query_start_idx:query_end_idx], cos_scores_top_k_idx, cos_scores_top_k_values
            ):
                # The heap tracks the quantity of the first element in the tuple. Fill it up to top_k, then only
                # keep a new candidate if it beats the current minimum.
                candidates = zip(scores, corpus_ids)
                for candidate in islice(candidates, top_k - len(query_results)):
                    heapq.heappush(query_results, candidate)
                for candidate in candidates:
                    heapq.heappushpop(query_results, candidate)

    for query_id, query_results in enumerate(queries_result_list):
        queries_result_list[query_id] = [
            {"corpus_id": corpus_id, "score": score}
            for score, corpus_id in sorted(query_results, key=itemgetter(0), reverse=True)
        ]
    return queries_result_list


def community_detection(
    embeddings: torch.Tensor | np.ndarray,
    threshold: float = 0.75,
    min_community_size: int = 10,
    batch_size: int = 1024,
    show_progress_bar: bool = False,
) -> list[list[int]]:
    """
    Function for Fast Community Detection.

    Finds communities of embeddings whose cosine similarity to a central point is at least threshold.
    Returns only communities that are larger than min_community_size. The communities are returned
    in decreasing order. The first element in each list is the central point in the community.

    Args:
        embeddings (torch.Tensor or numpy.ndarray): The input embeddings.
        threshold (float): The threshold for determining if two embeddings are close. Defaults to 0.75.
        min_community_size (int): The minimum size of a community to be considered. Defaults to 10.
        batch_size (int): The batch size for computing cosine similarity scores. Defaults to 1024.
        show_progress_bar (bool): Whether to show a progress bar during computation. Defaults to False.

    Returns:
        List[List[int]]: A list of communities, where each community is represented as a list of indices.
    """
    if len(embeddings) == 0:
        return []

    embeddings = _convert_to_batch_tensor(embeddings)

    if len(embeddings) < min_community_size:
        return []

    threshold = torch.tensor(threshold, device=embeddings.device)
    embeddings = normalize_embeddings(embeddings)

    extracted_communities = []

    # Maximum size for community
    sort_max_size = min(max(2 * min_community_size, 50), len(embeddings))

    for start_idx in trange(0, len(embeddings), batch_size, desc="Finding clusters", disable=not show_progress_bar):
        # Compute cosine similarity scores
        cos_scores = embeddings[start_idx : start_idx + batch_size] @ embeddings.T

        top_k_values, _ = cos_scores.topk(k=min_community_size, largest=True)
        large_enough_mask = top_k_values[:, -1] >= threshold
        if not large_enough_mask.any():
            continue
        cos_scores = cos_scores[large_enough_mask]
        top_k_values, top_k_indices = cos_scores.topk(k=sort_max_size, largest=True)

        while sort_max_size < len(embeddings) and (top_k_values[:, -1] >= threshold).any():
            sort_max_size = min(2 * sort_max_size, len(embeddings))
            top_k_values, top_k_indices = cos_scores.topk(k=sort_max_size, largest=True)

        row_wise_count = (top_k_values >= threshold).sum(1)
        top_k_indices = top_k_indices.cpu()
        centers = (large_enough_mask.nonzero(as_tuple=True)[0] + start_idx).tolist()
        for center, count, indices in zip(centers, row_wise_count.tolist(), top_k_indices):
            extracted_communities.append((center, indices[:count].numpy().astype(np.uint32)))

    # Largest cluster first
    extracted_communities = sorted(extracted_communities, key=lambda x: len(x[1]), reverse=True)

    # Step 2) Remove overlapping communities using a dense boolean mask of already claimed indices
    unique_communities = []
    used = np.zeros(len(embeddings), dtype=bool)

    for center, community in extracted_communities:
        if used[center]:
            continue
        non_overlapped_community = community[~used[community]]
        if len(non_overlapped_community) >= min_community_size:
            unique_community = [center] + non_overlapped_community[non_overlapped_community != center].tolist()
            unique_communities.append(unique_community)
            used[unique_community] = True

    return sorted(unique_communities, key=len, reverse=True)
