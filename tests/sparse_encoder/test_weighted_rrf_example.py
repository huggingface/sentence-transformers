"""Contract tests for ``examples/sparse_encoder/applications/retrieve_rerank/weighted_rrf.py``.

The example is loaded by path (the ``examples`` directory is not a package). Expected values are derived by hand from
the Reciprocal Rank Fusion formula ``weight / (rrf_k + rank)`` with ``rrf_k=60`` and from the metric definitions, not
copied from the example's output.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import uuid
from math import log2
from pathlib import Path
from types import ModuleType

import pytest

from sentence_transformers.sparse_encoder.evaluation import ReciprocalRankFusionEvaluator

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[2] / "examples/sparse_encoder/applications/retrieve_rerank/weighted_rrf.py"
)

EXPECTED_WEIGHTINGS = {"equal": (1.0, 1.0), "dense_heavy": (2.0, 1.0), "sparse_heavy": (1.0, 2.0)}
QUERY_ORDER = ["dense_wins", "sparse_wins", "agreement"]

# Hand-derived metric values (single relevant document, three retrieved documents, at_k=10).
NDCG_RANK2 = 1 / log2(3)  # relevant document at rank 2
NDCG_TIE = (1 + NDCG_RANK2) / 2  # exact fused tie between rank 1 and rank 2 is averaged
TIE = {"mrr@10": 0.75, "ndcg@10": NDCG_TIE, "map": 0.5}
WIN = {"mrr@10": 1.0, "ndcg@10": 1.0, "map": 1.0}
LOSS = {"mrr@10": 0.5, "ndcg@10": NDCG_RANK2, "map": 0.5}
PERFECT = WIN

EXPECTED_PER_QUERY = {
    "dense_wins": {"equal": TIE, "dense_heavy": WIN, "sparse_heavy": LOSS},
    "sparse_wins": {"equal": TIE, "dense_heavy": LOSS, "sparse_heavy": WIN},
    "agreement": {"equal": PERFECT, "dense_heavy": PERFECT, "sparse_heavy": PERFECT},
}
AGGREGATE_MRR = 2.5 / 3
AGGREGATE_NDCG = (2 + NDCG_RANK2) / 3
AGGREGATE_MAP = {"equal": 2 / 3, "dense_heavy": 5 / 6, "sparse_heavy": 5 / 6}


def _load_example() -> ModuleType:
    module_name = f"_weighted_rrf_example_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None, f"Cannot load {EXAMPLE_PATH}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


@pytest.fixture(scope="module")
def example() -> ModuleType:
    module = _load_example()
    yield module
    sys.modules.pop(module.__name__, None)


def _check_metrics(results: dict[str, float], expected: dict[str, float]) -> None:
    for key, value in expected.items():
        assert results[key] == pytest.approx(value), key


def test_import_has_no_side_effects(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module = _load_example()
    try:
        captured = capsys.readouterr()
        assert captured.out == ""
        assert list(tmp_path.iterdir()) == []
        assert hasattr(module, "main")
    finally:
        sys.modules.pop(module.__name__, None)


def test_weightings_contract(example):
    assert list(example.WEIGHTINGS) == list(EXPECTED_WEIGHTINGS)
    assert {name: tuple(weights) for name, weights in example.WEIGHTINGS.items()} == EXPECTED_WEIGHTINGS


def test_fixture_structure(example):
    dense, sparse = example.build_samples()
    assert [s["query_id"] for s in dense] == QUERY_ORDER
    assert [s["query_id"] for s in sparse] == QUERY_ORDER

    for dense_sample, sparse_sample in zip(dense, sparse):
        for sample in (dense_sample, sparse_sample):
            assert isinstance(sample["query"], str) and sample["query"]
            assert isinstance(sample["positive"], list) and len(sample["positive"]) == 1
            assert isinstance(sample["documents"], list) and len(sample["documents"]) == 3
            assert len(set(sample["documents"])) == 3
            assert sample["positive"][0] in sample["documents"]
        assert dense_sample["query"] == sparse_sample["query"]
        assert dense_sample["positive"] == sparse_sample["positive"]
        # Both retrievers return the same documents, only the order may differ.
        assert set(dense_sample["documents"]) == set(sparse_sample["documents"])

    for samples in (dense, sparse):
        all_documents = [doc for sample in samples for doc in sample["documents"]]
        assert len(all_documents) == len(set(all_documents)), "document IDs must not repeat or be shared"
    # Document IDs are not shared across queries (also checked across retrievers since sets are equal per query).
    per_query_docs = [set(sample["documents"]) for sample in dense]
    for i, first in enumerate(per_query_docs):
        for second in per_query_docs[i + 1 :]:
            assert first.isdisjoint(second)


def test_fixture_rankings(example):
    dense, sparse = example.build_samples()
    dense_by_id = {s["query_id"]: s for s in dense}
    sparse_by_id = {s["query_id"]: s for s in sparse}

    # dense_wins: dense puts the relevant document first, sparse swaps the top two, filler stays third.
    dense_docs = dense_by_id["dense_wins"]["documents"]
    sparse_docs = sparse_by_id["dense_wins"]["documents"]
    relevant = dense_by_id["dense_wins"]["positive"][0]
    assert dense_docs[0] == relevant
    assert sparse_docs[1] == relevant
    assert sparse_docs[0] == dense_docs[1] != relevant
    assert sparse_docs[2] == dense_docs[2]

    # sparse_wins: the mirror image.
    dense_docs = dense_by_id["sparse_wins"]["documents"]
    sparse_docs = sparse_by_id["sparse_wins"]["documents"]
    relevant = sparse_by_id["sparse_wins"]["positive"][0]
    assert sparse_docs[0] == relevant
    assert dense_docs[1] == relevant
    assert dense_docs[0] == sparse_docs[1] != relevant
    assert dense_docs[2] == sparse_docs[2]

    # agreement control: identical rankings with the relevant document first.
    dense_docs = dense_by_id["agreement"]["documents"]
    sparse_docs = sparse_by_id["agreement"]["documents"]
    assert dense_docs == sparse_docs
    assert dense_docs[0] == dense_by_id["agreement"]["positive"][0]


def test_build_samples_is_repeatable_and_independent(example):
    first_dense, first_sparse = example.build_samples()
    snapshot = copy.deepcopy((first_dense, first_sparse))
    second_dense, second_sparse = example.build_samples()
    assert (first_dense, first_sparse) == (second_dense, second_sparse)
    assert first_dense is not second_dense and first_sparse is not second_sparse
    for a, b in zip(first_dense + first_sparse, second_dense + second_sparse):
        assert a is not b
        assert a["documents"] is not b["documents"]
        assert a["positive"] is not b["positive"]

    baseline = example.compare_weightings()

    # Mutating a previous result must not leak into later calls.
    for sample in first_dense + first_sparse:
        sample["documents"].reverse()
        sample["documents"].append("mutated")
        sample["positive"].append("mutated")
        sample["query"] = "mutated"
    first_dense.pop()
    first_sparse.clear()

    third_dense, third_sparse = example.build_samples()
    assert (third_dense, third_sparse) == snapshot
    assert example.compare_weightings() == baseline

    # Dense and sparse lists are also independent of each other within one call.
    dense, sparse = example.build_samples()
    dense[0]["documents"].append("mutated")
    assert sparse[0]["documents"] == snapshot[1][0]["documents"]


def test_compare_weightings_is_repeatable(example):
    assert example.compare_weightings() == example.compare_weightings()


def test_compare_weightings_returns_evaluator_metrics_unchanged(example):
    results = example.compare_weightings()
    assert list(results) == list(EXPECTED_WEIGHTINGS)

    dense, sparse = example.build_samples()
    for name, (dense_weight, sparse_weight) in EXPECTED_WEIGHTINGS.items():
        evaluator = ReciprocalRankFusionEvaluator(
            dense,
            sparse,
            at_k=10,
            rrf_k=60,
            write_csv=False,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        expected = evaluator()
        assert set(results[name]) == set(expected)
        assert results[name] == pytest.approx(expected)


@pytest.mark.parametrize("query_id", QUERY_ORDER)
@pytest.mark.parametrize("weighting", list(EXPECTED_WEIGHTINGS))
def test_per_query_metrics(example, query_id, weighting):
    results = example.compare_weightings([query_id])
    assert list(results) == list(EXPECTED_WEIGHTINGS)
    _check_metrics(results[weighting], EXPECTED_PER_QUERY[query_id][weighting])


def test_weighting_direction(example):
    dense_wins = example.compare_weightings(["dense_wins"])
    sparse_wins = example.compare_weightings(["sparse_wins"])
    for metric in ("mrr@10", "ndcg@10"):
        # Trusting the dense retriever helps where dense is right and hurts where sparse is right.
        assert dense_wins["dense_heavy"][metric] > dense_wins["equal"][metric] > dense_wins["sparse_heavy"][metric]
        assert sparse_wins["sparse_heavy"][metric] > sparse_wins["equal"][metric] > sparse_wins["dense_heavy"][metric]
    # Average precision gives the exact tie (ranks 1-2 averaged) and the losing rank 2 the same value of 0.5.
    for results, winning, losing in (
        (dense_wins, "dense_heavy", "sparse_heavy"),
        (sparse_wins, "sparse_heavy", "dense_heavy"),
    ):
        assert results[winning]["map"] > results["equal"]["map"]
        assert results[winning]["map"] > results[losing]["map"]
        assert results["equal"]["map"] == pytest.approx(results[losing]["map"])


def test_equal_weight_tie_is_averaged(example):
    for query_id in ("dense_wins", "sparse_wins"):
        equal = example.compare_weightings([query_id])["equal"]
        _check_metrics(equal, TIE)
    # The mirrored queries give identical tie values.
    dense_equal = example.compare_weightings(["dense_wins"])["equal"]
    sparse_equal = example.compare_weightings(["sparse_wins"])["equal"]
    assert dense_equal["mrr@10"] == pytest.approx(sparse_equal["mrr@10"])
    assert dense_equal["ndcg@10"] == pytest.approx(sparse_equal["ndcg@10"])


def test_agreement_control_is_unaffected_by_weights(example):
    results = example.compare_weightings(["agreement"])
    for name in EXPECTED_WEIGHTINGS:
        for metric in ("mrr@10", "ndcg@10", "map"):
            assert results[name][metric] == pytest.approx(1.0)


def test_aggregate_hides_opposite_per_query_effects(example):
    results = example.compare_weightings()
    assert list(results) == list(EXPECTED_WEIGHTINGS)
    for name in EXPECTED_WEIGHTINGS:
        assert results[name]["mrr@10"] == pytest.approx(AGGREGATE_MRR)
        assert results[name]["ndcg@10"] == pytest.approx(AGGREGATE_NDCG)
        assert results[name]["map"] == pytest.approx(AGGREGATE_MAP[name])
    # The default is all three queries.
    explicit = example.compare_weightings(QUERY_ORDER)
    for name in EXPECTED_WEIGHTINGS:
        assert explicit[name] == pytest.approx(results[name])


def test_single_retriever_metrics_do_not_depend_on_weighting(example):
    results = example.compare_weightings()
    reference = results["equal"]
    for name in EXPECTED_WEIGHTINGS:
        for key, value in reference.items():
            if key.startswith(("dense_", "sparse_")):
                assert results[name][key] == pytest.approx(value), (name, key)
    # Each retriever alone gets the relevant document first in 2 of 3 queries and second in 1 of 3.
    assert reference["dense_mrr@10"] == pytest.approx(AGGREGATE_MRR)
    assert reference["sparse_mrr@10"] == pytest.approx(AGGREGATE_MRR)
    assert reference["dense_ndcg@10"] == pytest.approx(AGGREGATE_NDCG)
    assert reference["sparse_ndcg@10"] == pytest.approx(AGGREGATE_NDCG)


def test_query_ids_are_used_in_fixture_order(example):
    reversed_ids = example.compare_weightings(["agreement", "dense_wins"])
    in_order = example.compare_weightings(["dense_wins", "agreement"])
    for name in EXPECTED_WEIGHTINGS:
        assert reversed_ids[name] == pytest.approx(in_order[name])
    assert in_order["dense_heavy"]["mrr@10"] == pytest.approx(1.0)
    assert in_order["sparse_heavy"]["mrr@10"] == pytest.approx((0.5 + 1.0) / 2)
    assert in_order["equal"]["mrr@10"] == pytest.approx((0.75 + 1.0) / 2)


@pytest.mark.parametrize(
    "query_ids",
    [[], ["does_not_exist"], ["dense_wins", "does_not_exist"], ["dense_wins", "dense_wins"], ["agreement"] * 2],
)
def test_invalid_query_ids_raise_value_error(example, query_ids):
    with pytest.raises(ValueError):
        example.compare_weightings(query_ids)


def test_compare_weightings_writes_nothing(example, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    example.compare_weightings()
    assert list(tmp_path.iterdir()) == []


def test_main_reports_metrics_and_writes_nothing(example, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    example.main()
    output = capsys.readouterr().out
    lowered = output.lower()
    assert "ndcg@10" in lowered
    assert "mrr@10" in lowered
    for name in EXPECTED_WEIGHTINGS:
        assert name in lowered
    assert list(tmp_path.iterdir()) == []


def test_main_is_not_run_on_import_and_is_guarded(example):
    # ``__name__`` of the loaded module is not "__main__", so nothing ran; the module only exposes the public API.
    assert example.__name__ != "__main__"
    for attribute in ("WEIGHTINGS", "build_samples", "compare_weightings", "main"):
        assert hasattr(example, attribute)
