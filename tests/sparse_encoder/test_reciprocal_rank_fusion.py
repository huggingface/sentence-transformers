from __future__ import annotations

import csv
import json
from math import log2

import pytest

from sentence_transformers.sparse_encoder.evaluation import ReciprocalRankFusionEvaluator


def _make_samples():
    dense_samples = [
        {"query_id": "q1", "query": "a", "positive": ["d1"], "documents": ["d1", "d2", "d3"]},
        {"query_id": "q2", "query": "b", "positive": ["e1"], "documents": ["e2", "e1", "e3"]},
    ]
    sparse_samples = [
        {"query_id": "q1", "query": "a", "positive": ["d1"], "documents": ["d2", "d1", "d3"]},
        {"query_id": "q2", "query": "b", "positive": ["e1"], "documents": ["e1", "e2", "e3"]},
    ]
    return dense_samples, sparse_samples


def test_mismatched_positives_raise():
    dense, sparse = _make_samples()
    sparse[1]["positive"] = ["e2"]
    with pytest.raises(ValueError, match="Positive documents differ for query ID q2"):
        ReciprocalRankFusionEvaluator(dense, sparse)


def test_equivalent_positives_are_accepted():
    dense, sparse = _make_samples()
    dense[0]["positive"] = ["d1", "d2"]
    sparse[0]["positive"] = ["d2", "d1"]
    sparse[1]["positive"] = "e1"
    scores = ReciprocalRankFusionEvaluator(dense, sparse, at_k=1)()
    assert scores["sparse_recall@1"] == pytest.approx(0.75)


def test_missing_sparse_positives_use_dense_labels():
    dense, sparse = _make_samples()
    del sparse[1]["positive"]
    scores = ReciprocalRankFusionEvaluator(dense, sparse, at_k=1)()
    assert scores["sparse_recall@1"] == pytest.approx(0.5)


def test_primary_metric_is_prefixed_and_present_with_name():
    """With a name, the returned metric keys are prefixed with it, so
    primary_metric must be updated to the prefixed key; otherwise the documented
    ``results[evaluator.primary_metric]`` access raises KeyError."""
    dense_samples, sparse_samples = _make_samples()
    evaluator = ReciprocalRankFusionEvaluator(
        dense_samples=dense_samples,
        sparse_samples=sparse_samples,
        at_k=10,
        name="my_eval",
        write_csv=False,
    )
    results = evaluator()
    assert evaluator.primary_metric == "my_eval_ndcg@10"
    assert evaluator.primary_metric in results


def test_primary_metric_is_present_without_name():
    """Without a name the metric keys are unprefixed, and primary_metric stays
    ``ndcg@10`` and is still present in the results."""
    dense_samples, sparse_samples = _make_samples()
    evaluator = ReciprocalRankFusionEvaluator(
        dense_samples=dense_samples,
        sparse_samples=sparse_samples,
        at_k=10,
        write_csv=False,
    )
    results = evaluator()
    assert evaluator.primary_metric == "ndcg@10"
    assert evaluator.primary_metric in results


def test_rrf_only_scores_retrievers_that_returned_a_document(tmp_path):
    """A document returned by both retrievers must outrank documents returned by only one."""
    dense_samples = [
        {"query_id": "q1", "query": "query", "positive": ["shared"], "documents": ["dense", "a", "shared"]}
    ]
    sparse_samples = [
        {"query_id": "q1", "query": "query", "positive": ["shared"], "documents": ["sparse", "b", "shared"]}
    ]
    evaluator = ReciprocalRankFusionEvaluator(
        dense_samples=dense_samples,
        sparse_samples=sparse_samples,
        at_k=3,
        write_csv=False,
        write_predictions=True,
    )

    results = evaluator(output_path=str(tmp_path))

    with (tmp_path / evaluator.predictions_file).open(encoding="utf-8") as prediction_file:
        prediction = json.loads(prediction_file.readline())

    assert prediction["documents"][0] == "shared"
    assert results["mrr@3"] == 1.0


@pytest.mark.parametrize("at_k", [1, 10])
@pytest.mark.parametrize("documents", [["p1"], ["n1", "p1"]])
def test_missing_positives(documents: list[str], at_k: int) -> None:
    samples = [{"query_id": "q", "query": "query", "positive": ["p1", "p2"], "documents": documents}]
    results = ReciprocalRankFusionEvaluator(samples, samples, at_k=at_k, write_csv=False)()

    positive_rank = len(documents)
    ideal_dcg = 1 + 1 / log2(3) if at_k > 1 else 1
    expected = {
        "map": 1 / (2 * positive_rank),
        f"mrr@{at_k}": 1 / positive_rank if positive_rank <= at_k else 0,
        f"ndcg@{at_k}": 1 / log2(positive_rank + 1) / ideal_dcg if positive_rank <= at_k else 0,
        f"recall@{at_k}": 0.5 if positive_rank <= at_k else 0,
    }
    assert results == pytest.approx(
        {f"{prefix}{key}": value for prefix in ("dense_", "sparse_", "") for key, value in expected.items()}
    )


def test_top_100_with_missing_positives() -> None:
    documents = ["p1"] + [f"n{i}" for i in range(1, 100)]
    documents[19] = "p2"
    samples = [
        {"query_id": "q", "query": "query", "positive": [f"p{i}" for i in range(1, 21)], "documents": documents}
    ]
    results = ReciprocalRankFusionEvaluator(samples, samples, write_csv=False)()

    for prefix in ("dense_", "sparse_", ""):
        assert results[f"{prefix}map"] == pytest.approx(0.055)
        assert results[f"{prefix}mrr@10"] == 1.0
        assert results[f"{prefix}ndcg@10"] == pytest.approx(0.2200917663)
        assert results[f"{prefix}recall@10"] == pytest.approx(1 / 20)


@pytest.mark.parametrize("documents", [[], ["n1"], ["p1"]])
def test_empty_or_single_document_ranking(documents: list[str]) -> None:
    samples = [{"query_id": "q", "query": "query", "positive": ["p1"], "documents": documents}]
    results = ReciprocalRankFusionEvaluator(samples, samples, write_csv=False)()
    assert all(value == (1.0 if documents == ["p1"] else 0.0) for value in results.values())


def test_complementary_retrievers() -> None:
    dense = {"query_id": "q", "query": "query", "positive": ["p1", "p2"], "documents": ["p1", "n1"]}
    sparse = {**dense, "documents": ["p2", "n1"]}
    results = ReciprocalRankFusionEvaluator([dense], [sparse], write_csv=False)()

    assert results["dense_map"] == pytest.approx(0.5)
    assert results["sparse_map"] == pytest.approx(0.5)
    assert results["map"] == pytest.approx(2 / 3)
    assert results["dense_recall@10"] == pytest.approx(0.5)
    assert results["sparse_recall@10"] == pytest.approx(0.5)
    assert results["recall@10"] == 1.0
    assert results["mrr@10"] == 0.5
    assert results["ndcg@10"] == pytest.approx((1 / log2(3) + 0.5) / (1 + 1 / log2(3)))


@pytest.mark.parametrize("num_positives, expected_ap", [(None, 0.5), (2, 0.25)])
def test_tied_scores(num_positives: int | None, expected_ap: float) -> None:
    evaluator = ReciprocalRankFusionEvaluator([], [], at_k=1, write_csv=False)
    mrr, ndcg, ap = evaluator.compute_metrics([1, 0], [0.0, 0.0], num_positives)
    assert mrr == pytest.approx(0.5)
    assert ndcg == pytest.approx(0.5)
    assert ap == pytest.approx(expected_ap)


@pytest.mark.parametrize("swap_retrievers", [False, True])
@pytest.mark.parametrize("at_k", [1, 2, 10])
def test_rrf_ties_average_metrics(swap_retrievers: bool, at_k: int) -> None:
    dense = {"query_id": "q", "query": "query", "positive": ["p"], "documents": ["p", "n"]}
    sparse = {**dense, "documents": ["n", "p"]}
    if swap_retrievers:
        dense, sparse = sparse, dense

    results = ReciprocalRankFusionEvaluator([dense], [sparse], at_k=at_k, write_csv=False)()

    assert results[f"mrr@{at_k}"] == pytest.approx(0.5 if at_k == 1 else 0.75)
    assert results[f"ndcg@{at_k}"] == pytest.approx(0.5 if at_k == 1 else (1 + 1 / log2(3)) / 2)
    assert results[f"recall@{at_k}"] == pytest.approx(0.5 if at_k == 1 else 1.0)
    assert results["map"] == pytest.approx(0.5)


@pytest.mark.parametrize("documents", [["p1"], ["n1", "p1"]])
def test_zero_cutoff(documents: list[str]) -> None:
    samples = [{"query_id": "q", "query": "query", "positive": ["p1", "p2"], "documents": documents}]
    results = ReciprocalRankFusionEvaluator(samples, samples, at_k=0, write_csv=False)()
    for prefix in ("dense_", "sparse_", ""):
        assert results[f"{prefix}map"] == pytest.approx(1 / (2 * len(documents)))
        assert results[f"{prefix}mrr@0"] == 0.0
        assert results[f"{prefix}ndcg@0"] == 0.0
        assert results[f"{prefix}recall@0"] == 0.0


@pytest.mark.parametrize("positive, expected", [([], 0.0), (["p1", "p2"], 0.5), (["p1", "p1"], 1.0)])
def test_recall_counts_each_document_once(positive, expected):
    samples = [{"query_id": "q", "query": "query", "positive": positive, "documents": ["p1", "p1"]}]
    results = ReciprocalRankFusionEvaluator(samples, samples, at_k=2)()

    for prefix in ("dense_", "sparse_", ""):
        assert results[f"{prefix}recall@2"] == expected


def test_recall_cutoff_splits_tie_after_shared_hit():
    dense = {"query_id": "q", "query": "query", "positive": ["p1", "p2", "p3"], "documents": ["p1", "p2"]}
    sparse = {**dense, "documents": ["p1", "n"]}
    results = ReciprocalRankFusionEvaluator([dense], [sparse], at_k=2)()

    assert results["recall@2"] == (1 + 0.5) / 3


def test_csv_output_has_one_line_per_row(tmp_path):
    dense_samples, sparse_samples = _make_samples()
    evaluator = ReciprocalRankFusionEvaluator(dense_samples[:1], sparse_samples[:1], at_k=1)
    evaluator(output_path=str(tmp_path), epoch=0, steps=1)
    evaluator(output_path=str(tmp_path), epoch=1, steps=2)

    csv_path = tmp_path / evaluator.csv_file
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == evaluator.csv_headers
    assert [row[:2] for row in rows[1:]] == [["0", "1"], ["1", "2"]]
    row = dict(zip(rows[0], rows[1]))
    assert float(row["Dense_Recall@1"]) == 1.0
    assert float(row["Sparse_Recall@1"]) == 0.0
    assert float(row["Fusion_Recall@1"]) == 0.5


def test_rrf_ties_preserve_dense_then_sparse_input_order(tmp_path):
    dense_docs = [f"d{i}" for i in range(1, 13)]
    sparse_docs = [f"s{i}" for i in range(1, 13)]
    dense_samples = [{"query_id": "q1", "query": "query", "positive": ["d1"], "documents": dense_docs}]
    sparse_samples = [{"query_id": "q1", "query": "query", "positive": ["d1"], "documents": sparse_docs}]
    evaluator = ReciprocalRankFusionEvaluator(
        dense_samples=dense_samples,
        sparse_samples=sparse_samples,
        at_k=24,
        write_csv=False,
        write_predictions=True,
    )

    results = evaluator(output_path=str(tmp_path))

    with (tmp_path / evaluator.predictions_file).open(encoding="utf-8") as prediction_file:
        prediction = json.loads(prediction_file.readline())

    assert prediction["documents"] == [doc for pair in zip(dense_docs, sparse_docs) for doc in pair]
    assert results["mrr@24"] == pytest.approx(0.75)


@pytest.mark.parametrize(("dense_weight", "sparse_weight", "expected"), [(2, 1, 1.0), (1, 2, 0.0), (1, 1, 0.5)])
def test_rrf_weights(dense_weight, sparse_weight, expected):
    dense, sparse = _make_samples()
    kwargs = dict(dense_samples=dense[:1], sparse_samples=sparse[:1], at_k=1, write_csv=False)
    baseline = ReciprocalRankFusionEvaluator(**kwargs)()
    evaluator = ReciprocalRankFusionEvaluator(**kwargs, dense_weight=dense_weight, sparse_weight=sparse_weight)
    config = evaluator.get_config_dict()
    assert config["dense_weight"] == dense_weight
    assert config["sparse_weight"] == sparse_weight

    results = evaluator()
    assert results["mrr@1"] == pytest.approx(expected)
    if dense_weight == sparse_weight:
        assert results == baseline
    for key in baseline:
        if key.startswith(("dense_", "sparse_")):
            assert results[key] == baseline[key]


@pytest.mark.parametrize("name", ["dense_weight", "sparse_weight"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_rrf_rejects_invalid_weights(name, value):
    dense, sparse = _make_samples()
    with pytest.raises(ValueError, match=name):
        ReciprocalRankFusionEvaluator(dense_samples=dense, sparse_samples=sparse, **{name: value})


@pytest.mark.parametrize(("dense_weight", "expected"), [(2, 1.0), (3, 0.5), (4, 0.0)])
def test_rrf_weighted_overlap(dense_weight, expected):
    sample = {"query_id": "q1", "query": "query", "positive": ["shared"]}
    evaluator = ReciprocalRankFusionEvaluator(
        dense_samples=[{**sample, "documents": ["dense", "shared"]}],
        sparse_samples=[{**sample, "documents": ["sparse", "shared"]}],
        rrf_k=2,
        dense_weight=dense_weight,
        at_k=1,
        write_csv=False,
    )
    assert evaluator()["mrr@1"] == pytest.approx(expected)
