from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import numpy as np
import pytest
import torch

from sentence_transformers import SentenceTransformer, util
from sentence_transformers.util.retrieval import (
    community_detection,
    paraphrase_mining,
    paraphrase_mining_embeddings,
    semantic_search,
)
from sentence_transformers.util.similarity import cos_sim, dot_score, euclidean_sim, manhattan_sim, pytorch_cos_sim


def test_semantic_search() -> None:
    """Tests util.semantic_search function"""
    num_queries = 20
    num_k = 10

    doc_emb = torch.tensor(np.random.randn(1000, 100))
    q_emb = torch.tensor(np.random.randn(num_queries, 100))
    hits = semantic_search(q_emb, doc_emb, top_k=num_k, query_chunk_size=5, corpus_chunk_size=17)
    assert len(hits) == num_queries
    assert len(hits[0]) == num_k

    # Sanity Check of the results
    cos_scores = pytorch_cos_sim(q_emb, doc_emb)
    cos_scores_values, cos_scores_idx = cos_scores.topk(num_k)
    cos_scores_values = cos_scores_values.cpu().tolist()
    cos_scores_idx = cos_scores_idx.cpu().tolist()

    for qid in range(num_queries):
        for hit_num in range(num_k):
            assert hits[qid][hit_num]["corpus_id"] == cos_scores_idx[qid][hit_num]
            assert np.abs(hits[qid][hit_num]["score"] - cos_scores_values[qid][hit_num]) < 0.001


@pytest.mark.parametrize(
    "query_format", ["tensor", "numpy", "tensor_list", "numpy_list", "single_tensor", "single_numpy"]
)
@pytest.mark.parametrize("corpus_format", ["tensor", "numpy", "tensor_list", "numpy_list"])
def test_semantic_search_input_formats(query_format: str, corpus_format: str) -> None:
    rng = np.random.default_rng(0)
    queries = rng.standard_normal((1 if query_format.startswith("single") else 3, 16)).astype(np.float32)
    corpus = rng.standard_normal((5, 16)).astype(np.float32)

    def convert(embeddings: np.ndarray, input_format: str):
        if input_format == "tensor":
            return torch.from_numpy(embeddings)
        if input_format == "tensor_list":
            return list(torch.from_numpy(embeddings))
        if input_format == "numpy_list":
            return list(embeddings)
        if input_format == "single_tensor":
            return torch.from_numpy(embeddings[0])
        if input_format == "single_numpy":
            return embeddings[0]
        return embeddings

    expected = semantic_search(torch.from_numpy(queries), torch.from_numpy(corpus), top_k=2)
    actual = semantic_search(convert(queries, query_format), convert(corpus, corpus_format), top_k=2)

    assert len(actual) == len(expected)
    for hits, expected_hits in zip(actual, expected):
        assert [hit["corpus_id"] for hit in hits] == [hit["corpus_id"] for hit in expected_hits]
        assert [hit["score"] for hit in hits] == pytest.approx([hit["score"] for hit in expected_hits])


@pytest.mark.parametrize("corpus", [torch.empty(0), np.array([]), []])
def test_semantic_search_empty_corpus(corpus) -> None:
    assert semantic_search(torch.ones(2, 16), corpus) == [[], []]


@pytest.mark.parametrize("queries", [torch.empty((0, 16)), np.empty((0, 16)), []])
def test_semantic_search_empty_queries(queries) -> None:
    assert semantic_search(queries, torch.ones(2, 16)) == []


@pytest.mark.parametrize("corpus_chunk_size", [1, 7, 1000])
@pytest.mark.parametrize("query_chunk_size", [1, 4, 100])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_semantic_search_cos_sim_matches_generic_score_function(
    corpus_chunk_size: int, query_chunk_size: int, dtype: torch.dtype
) -> None:
    # cos_sim takes a faster path that normalizes each chunk once, it must return exactly what calling cos_sim does
    generator = torch.Generator().manual_seed(0)
    query_embeddings = torch.randn(10, 16, generator=generator).to(dtype)
    # Coarse values and repeated rows give many tied scores, so the order of ties is checked as well
    corpus_embeddings = torch.randint(-2, 3, (25, 16), generator=generator).to(dtype).repeat(2, 1)

    kwargs = {"query_chunk_size": query_chunk_size, "corpus_chunk_size": corpus_chunk_size, "top_k": 12}
    results = semantic_search(query_embeddings, corpus_embeddings, score_function=cos_sim, **kwargs)
    expected = semantic_search(
        query_embeddings, corpus_embeddings, score_function=lambda a, b: cos_sim(a, b), **kwargs
    )
    assert results == expected


def test_reciprocal_rank_fusion_semantic_search() -> None:
    queries = torch.eye(2)
    dense = semantic_search(queries, torch.tensor([[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]]), top_k=2)
    sparse = semantic_search(
        queries.to_sparse(),
        torch.tensor([[0.0, 9.0], [2.0, 2.0], [9.0, 0.0]]).to_sparse(),
        top_k=2,
        score_function=dot_score,
    )
    original = deepcopy([dense, sparse])

    # The consensus document is second in both lists. Truncating the inputs to top_k would lose it.
    assert util.reciprocal_rank_fusion([dense, sparse], rrf_k=2, top_k=1) == [
        [{"corpus_id": 1, "score": 0.5}],
        [{"corpus_id": 1, "score": 0.5}],
    ]
    assert [dense, sparse] == original


def test_reciprocal_rank_fusion_multiple_retrievers() -> None:
    first = [[{"corpus_id": "a", "score": 100}, {"corpus_id": "b", "score": 99}], []]
    second = [[{"corpus_id": "c", "score": -1}], [{"corpus_id": "a"}]]
    third = [[{"corpus_id": "b"}], []]
    result = util.reciprocal_rank_fusion([first, second, third], weights=[1, 2, 3], rrf_k=0)
    assert result == [
        [{"corpus_id": "b", "score": 3.5}, {"corpus_id": "c", "score": 2.0}, {"corpus_id": "a", "score": 1.0}],
        [{"corpus_id": "a", "score": 2.0}],
    ]


@pytest.mark.parametrize("top_k", [None, 0, 1, 2, 3, 10])
def test_reciprocal_rank_fusion_ties_and_duplicates(top_k: int | None) -> None:
    first = [[{"corpus_id": 8}, {"corpus_id": 8}, {"corpus_id": 3}], []]
    second = [[{"corpus_id": "8"}, {"corpus_id": 2}], []]
    expected = [
        {"corpus_id": 8, "score": 1 / 61},
        {"corpus_id": "8", "score": 1 / 61},
        {"corpus_id": 3, "score": 1 / 62},
        {"corpus_id": 2, "score": 1 / 62},
    ]
    assert util.reciprocal_rank_fusion([first, second], top_k=top_k) == [expected[:top_k], []]


def test_reciprocal_rank_fusion_permuted_ranks_tie() -> None:
    # Each document has ranks 1, 2 and 3. Naive accumulation can put "b" ahead of "a".
    rankings = [[[{"corpus_id": doc} for doc in order]] for order in ("abc", "cab", "bca")]
    hits = util.reciprocal_rank_fusion(rankings, rrf_k=2)[0]
    assert [hit["corpus_id"] for hit in hits] == ["a", "b", "c"]
    assert hits[0]["score"] == hits[1]["score"] == hits[2]["score"]


def test_reciprocal_rank_fusion_empty_queries() -> None:
    assert util.reciprocal_rank_fusion([[], []]) == []


@pytest.mark.parametrize(
    ("rankings", "message"),
    [
        ([], "at least one"),
        ([[], [[]]], "same number of queries"),
        ([[[{"score": 1}]]], "corpus_id"),
        ([[[{"corpus_id": None}]]], "corpus_id"),
        ([[[{"corpus_id": True}]]], "corpus_id"),
        ([[{"corpus_id": 1}]], "batch"),
    ],
)
def test_reciprocal_rank_fusion_invalid_rankings(rankings, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        util.reciprocal_rank_fusion(rankings)


@pytest.mark.parametrize("weight", [0.0, -1.0, float("inf"), float("nan")])
def test_reciprocal_rank_fusion_invalid_weight(weight: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        util.reciprocal_rank_fusion([[], []], weights=[1.0, weight])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"weights": [1]}, "one weight"), ({"top_k": -1}, "top_k"), ({"rrf_k": -1}, "rrf_k")],
)
def test_reciprocal_rank_fusion_invalid_parameters(kwargs, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        util.reciprocal_rank_fusion([[], []], **kwargs)


@pytest.mark.slow
def test_paraphrase_mining() -> None:
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    sentences = [
        "This is a test",
        "This is a test!",
        "The cat sits on mat",
        "The cat sits on the mat",
        "On the mat a cat sits",
        "A man eats pasta",
        "A woman eats pasta",
        "A man eats spaghetti",
    ]
    duplicates = paraphrase_mining(model, sentences)

    for score, a, b in duplicates:
        if score > 0.5:
            assert (a, b) in [(0, 1), (2, 3), (2, 4), (3, 4), (5, 6), (5, 7), (6, 7)]


@pytest.mark.parametrize(("max_pairs", "expected_count"), [(0, 0), (1, 1), (2, 2)])
def test_paraphrase_mining_embeddings_respects_max_pairs_capacity(max_pairs: int, expected_count: int) -> None:
    embeddings = torch.zeros(3, 2)
    scores = torch.tensor(
        [
            [10.0, 9.0, 8.0],
            [7.0, 10.0, 6.0],
            [5.0, 4.0, 10.0],
        ]
    )

    def score_function(query_embeddings: torch.Tensor, corpus_embeddings: torch.Tensor) -> torch.Tensor:
        assert len(query_embeddings) == len(corpus_embeddings) == len(embeddings)
        return scores

    pairs = paraphrase_mining_embeddings(
        embeddings,
        query_chunk_size=len(embeddings),
        corpus_chunk_size=len(embeddings),
        max_pairs=max_pairs,
        top_k=2,
        score_function=score_function,
    )

    assert len(pairs) == expected_count


@pytest.mark.parametrize("max_pairs", [2, 10, 50])
def test_paraphrase_mining_embeddings_respects_max_pairs_with_symmetric_scores(max_pairs: int) -> None:
    torch.manual_seed(0)
    embeddings = torch.randn(40, 8)

    pairs = paraphrase_mining_embeddings(embeddings, max_pairs=max_pairs, top_k=10)

    assert len(pairs) == max_pairs
    assert len({(i, j) for _, i, j in pairs}) == max_pairs


@pytest.mark.parametrize("score_function", [cos_sim, dot_score, euclidean_sim, manhattan_sim])
@pytest.mark.parametrize("max_pairs", [2, 10, 50])
def test_paraphrase_mining_embeddings_returns_top_max_pairs(
    score_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], max_pairs: int
) -> None:
    torch.manual_seed(0)
    embeddings = torch.randn(40, 8)
    scores = score_function(embeddings, embeddings)
    i_idx, j_idx = torch.triu_indices(len(embeddings), len(embeddings), offset=1)
    expected = sorted(zip(scores[i_idx, j_idx].tolist(), i_idx.tolist(), j_idx.tolist()), reverse=True)[:max_pairs]

    # With top_k covering every other sentence, all pairs are candidates and the result must be the global top max_pairs
    pairs = paraphrase_mining_embeddings(
        embeddings, max_pairs=max_pairs, top_k=len(embeddings), score_function=score_function
    )

    assert [(i, j) for _, i, j in pairs] == [(i, j) for _, i, j in expected]
    assert [score for score, _, _ in pairs] == pytest.approx([score for score, _, _ in expected])


@pytest.mark.parametrize("corpus_chunk_size", [1, 3, 7, 40])
@pytest.mark.parametrize("query_chunk_size", [1, 5, 40])
@pytest.mark.parametrize("top_k", [1, 3])
@pytest.mark.parametrize("max_pairs", [10, 500000])
def test_paraphrase_mining_embeddings_top_k_is_per_sentence(
    query_chunk_size: int, corpus_chunk_size: int, top_k: int, max_pairs: int
) -> None:
    torch.manual_seed(0)
    embeddings = torch.randn(40, 8)
    scores = cos_sim(embeddings, embeddings).fill_diagonal_(-torch.inf)
    neighbours = scores.topk(top_k, dim=1).indices.tolist()
    candidates = {(min(i, j), max(i, j)) for i, row in enumerate(neighbours) for j in row}
    expected = sorted(([scores[i, j].item(), i, j] for i, j in candidates), reverse=True)[:max_pairs]

    pairs = paraphrase_mining_embeddings(
        embeddings,
        query_chunk_size=query_chunk_size,
        corpus_chunk_size=corpus_chunk_size,
        top_k=top_k,
        max_pairs=max_pairs,
    )

    assert [(i, j) for _, i, j in pairs] == [(i, j) for _, i, j in expected]
    assert [score for score, _, _ in pairs] == pytest.approx([score for score, _, _ in expected])


@pytest.mark.parametrize("corpus_chunk_size", [1, 2, 3])
@pytest.mark.parametrize("query_chunk_size", [1, 2, 3])
@pytest.mark.parametrize(
    ("top_k", "expected"),
    [
        (0, []),
        (1, [[6, 1, 2], [3, 0, 2]]),
        (2, [[6, 1, 2], [3, 0, 2], [2, 0, 1]]),
        (5, [[6, 1, 2], [3, 0, 2], [2, 0, 1]]),
    ],
)
def test_paraphrase_mining_embeddings_dot_product_excludes_self(
    query_chunk_size: int, corpus_chunk_size: int, top_k: int, expected: list[list[float | int]]
) -> None:
    pairs = paraphrase_mining_embeddings(
        torch.tensor([[1.0], [2.0], [3.0]]),
        query_chunk_size=query_chunk_size,
        corpus_chunk_size=corpus_chunk_size,
        top_k=top_k,
        score_function=dot_score,
    )

    assert pairs == expected


def test_paraphrase_mining_embeddings_preserves_score_buffer() -> None:
    embeddings = torch.tensor([[1.0], [2.0], [3.0]])
    scores = dot_score(embeddings, embeddings)
    original_scores = scores.clone()

    pairs = paraphrase_mining_embeddings(embeddings, top_k=1, score_function=lambda a, b: scores)

    assert pairs == [[6, 1, 2], [3, 0, 2]]
    torch.testing.assert_close(scores, original_scores)


def test_community_detection_two_clear_communities():
    """Test case with two clear communities."""
    embeddings = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # Point 0
            [0.9, 0.1, 0.0],  # Point 1
            [0.8, 0.2, 0.0],  # Point 2
            [0.1, 0.9, 0.0],  # Point 3
            [0.0, 1.0, 0.0],  # Point 4
            [0.2, 0.8, 0.0],  # Point 5
        ]
    )
    expected = [
        [0, 1, 2],  # Community 1
        [3, 4, 5],  # Community 2
    ]
    result = community_detection(embeddings, threshold=0.8, min_community_size=2)
    assert sorted([sorted(community) for community in result]) == sorted([sorted(community) for community in expected])


def test_community_detection_excludes_zero_float16_embedding():
    embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=torch.float16)

    assert community_detection(embeddings, threshold=0.9, min_community_size=2) == [[0, 1]]


def test_community_detection_no_communities_high_threshold():
    """Test case where no communities are found due to a high threshold."""
    embeddings = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    expected = []
    result = community_detection(embeddings, threshold=0.99, min_community_size=2)
    assert result == expected


def test_community_detection_all_points_in_one_community():
    """Test case where all points form a single community due to a low threshold."""
    embeddings = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.8, 0.2, 0.0],
        ]
    )
    expected = [
        [0, 1, 2],  # Single community
    ]
    result = community_detection(embeddings, threshold=0.5, min_community_size=2)
    assert sorted([sorted(community) for community in result]) == sorted([sorted(community) for community in expected])


def test_community_detection_min_community_size_filtering():
    """Test case where communities are filtered based on minimum size."""
    embeddings = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.8, 0.2, 0.0],
            [0.1, 0.9, 0.0],
        ]
    )
    expected = [
        [0, 1, 2],  # Only one community meets the min size requirement
    ]
    result = community_detection(embeddings, threshold=0.8, min_community_size=3)
    assert sorted([sorted(community) for community in result]) == sorted([sorted(community) for community in expected])


@pytest.mark.parametrize("embeddings", [torch.ones(3, 4), torch.empty(0), np.array([]), []])
def test_community_detection_min_community_size_larger_than_input(embeddings):
    """A dataset smaller than the minimum community size cannot form a community."""
    result = community_detection(embeddings, threshold=0.8, min_community_size=4)

    assert result == []


def test_community_detection_min_community_size_equals_input():
    """A dataset exactly as large as the minimum community size can still form a community."""
    embeddings = torch.ones(4, 4)
    expected = [[0, 1, 2, 3]]

    result = community_detection(embeddings, threshold=0.8, min_community_size=4)

    assert sorted([sorted(community) for community in result]) == sorted([sorted(community) for community in expected])


def test_community_detection_overlapping_communities():
    """Test case with overlapping communities (resolved by the function)."""
    embeddings = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # Point 0
            [0.9, 0.1, 0.0],  # Point 1
            [0.8, 0.2, 0.0],  # Point 2
            [0.7, 0.3, 0.0],  # Point 3 (overlaps with both communities)
            [0.1, 0.9, 0.0],  # Point 4
            [0.0, 1.0, 0.0],  # Point 5
        ]
    )
    expected = [
        [0, 1, 2, 3],  # Community 1 (includes overlapping point 3)
        [4, 5],  # Community 2
    ]
    result = community_detection(embeddings, threshold=0.8, min_community_size=2)
    assert sorted([sorted(community) for community in result]) == sorted([sorted(community) for community in expected])


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")),
        pytest.param(
            "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
        ),
    ],
)
@pytest.mark.parametrize("batch_size", [4, 1024])
@pytest.mark.parametrize(
    ("angles", "dtype", "expected"),
    [
        pytest.param(
            [(0, 0), (20, 0), (-20, 0), (0, -20), (0, 22), (0, 30), (0, 36), (0, 40), (0, 44)],
            torch.float32,
            [[4, 0, 5, 6, 7, 8]],
            id="claimed_center",
        ),
        pytest.param(
            [(0, 25.5), (0, 50), (0, 33), (0, 40), (0, -20), (-20, -1), (0, 0), (0, -1), (20, -1), (0, 45)],
            torch.float16,
            [[0, 1, 2, 3, 6, 9], [7, 4, 5, 8]],
            id="tied_center",
        ),
    ],
)
def test_community_detection_preserves_centers(angles, dtype, expected, batch_size, device):
    y, z = torch.deg2rad(torch.tensor(angles, dtype=torch.float32)).unbind(dim=1)
    embeddings = torch.stack((y.cos() * z.cos(), y.sin() * z.cos(), z.sin()), dim=1).to(device=device, dtype=dtype)
    result = community_detection(embeddings, threshold=0.9, min_community_size=3, batch_size=batch_size)

    assert [sorted(c) for c in result] == [sorted(c) for c in expected]
    assert [c[0] for c in result] == [c[0] for c in expected]
    normalized = torch.nn.functional.normalize(embeddings, dim=1)
    scores = normalized @ normalized.T
    for community in result:
        assert (scores[community[0], community] >= 0.9).all()


@pytest.mark.parametrize("as_numpy", [False, True])
@pytest.mark.parametrize(("min_community_size", "expected"), [(1, [[0]]), (2, [])])
def test_community_detection_accepts_1d_embedding(as_numpy, min_community_size, expected):
    embedding = torch.tensor([1.0, 0.0, 0.0])
    if as_numpy:
        embedding = embedding.numpy()

    assert community_detection(embedding, min_community_size=min_community_size) == expected


@pytest.mark.parametrize("as_numpy", [False, True])
def test_community_detection_empty_input(as_numpy):
    embeddings = torch.tensor([])
    if as_numpy:
        embeddings = embeddings.numpy()

    assert community_detection(embeddings, threshold=0, min_community_size=1) == []


def test_community_detection_numpy_input():
    """Test case where input is a numpy array instead of a torch tensor."""
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.8, 0.2, 0.0],
        ]
    )
    expected = [
        [0, 1, 2],  # Single community
    ]
    original = embeddings.copy()
    result = community_detection(embeddings, threshold=0.8, min_community_size=2)
    assert sorted([sorted(community) for community in result]) == sorted([sorted(community) for community in expected])
    np.testing.assert_array_equal(embeddings, original)


def test_community_detection_large_batch_size():
    """Test case with a large dataset and batching."""
    embeddings = torch.rand(1000, 128)  # Random embeddings
    result = community_detection(embeddings, threshold=0.8, min_community_size=10, batch_size=256)
    # Check that all communities meet the minimum size requirement
    assert all(len(community) >= 10 for community in result)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")),
        pytest.param(
            "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
        ),
    ],
)
@pytest.mark.parametrize("min_community_size", [5, 10, 30])
def test_community_detection_similarities_equal_to_threshold(min_community_size: int, device: str):
    """Members whose similarity equals the threshold exactly must not be truncated.

    The candidate window grew only while the smallest candidate was strictly greater than
    the threshold, while membership used >=. Similarities landing exactly on the threshold
    were therefore eligible but never triggered an expansion, capping the community at
    sort_max_size.
    """
    num_embeddings = 200
    # Identical rows give a cosine similarity of exactly 1.0.
    embeddings = torch.ones(num_embeddings, 16, device=device)

    result = community_detection(embeddings, threshold=1.0, min_community_size=min_community_size)

    assert len(result) == 1
    assert len(result[0]) == num_embeddings


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
def test_community_detection_gpu_support():
    """Test case for GPU support (if available)."""
    embeddings = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.8, 0.2, 0.0],
        ]
    ).cuda()
    expected = [
        [0, 1, 2],  # Single community
    ]
    result = community_detection(embeddings, threshold=0.8, min_community_size=2)
    assert sorted([sorted(community) for community in result]) == sorted([sorted(community) for community in expected])


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")),
        pytest.param(
            "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
        ),
    ],
)
@pytest.mark.parametrize("batch_size", [7, 64, 1024])
def test_community_detection_mixed_community_sizes(device: str, batch_size: int):
    embeddings = torch.eye(3).repeat_interleave(torch.tensor([5, 51, 123]), dim=0).to(device)

    communities = community_detection(embeddings, threshold=1.0, min_community_size=10, batch_size=batch_size)

    assert [community[0] for community in communities] == [56, 5]
    assert [sorted(community) for community in communities] == [list(range(56, 179)), list(range(5, 56))]
