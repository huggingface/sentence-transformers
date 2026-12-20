"""
Weighted Reciprocal Rank Fusion on tiny, hand-written rankings.

No models, datasets or network are needed, and nothing is written to disk. Run it with:

    python examples/sparse_encoder/applications/retrieve_rerank/weighted_rrf.py
"""

from __future__ import annotations

from sentence_transformers.sparse_encoder.evaluation import ReciprocalRankFusionEvaluator

# name -> (dense_weight, sparse_weight)
WEIGHTINGS = {
    "equal": (1.0, 1.0),
    "dense_heavy": (2.0, 1.0),
    "sparse_heavy": (1.0, 2.0),
}

# query_id -> (query text, dense ranking, sparse ranking); "R" = relevant, "D" = distractor, "F" = filler
_RANKINGS = {
    "dense_wins": ("paraphrased question", "RDF", "DRF"),
    "sparse_wins": ("exact keyword lookup", "DRF", "RDF"),
    "agreement": ("easy question", "RDF", "RDF"),
}
_SUFFIXES = {"R": "relevant", "D": "distractor", "F": "filler"}


def build_samples() -> tuple[list[dict], list[dict]]:
    """Return fresh (dense_samples, sparse_samples) in the evaluator's format."""
    dense_samples, sparse_samples = [], []
    for query_id, (query, dense_order, sparse_order) in _RANKINGS.items():
        for samples, order in ((dense_samples, dense_order), (sparse_samples, sparse_order)):
            samples.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "positive": [f"{query_id}/relevant"],
                    "documents": [f"{query_id}/{_SUFFIXES[code]}" for code in order],
                }
            )
    return dense_samples, sparse_samples


def compare_weightings(query_ids: list[str] | None = None) -> dict[str, dict[str, float]]:
    """Evaluate every weighting on the selected queries (all by default), in fixture order."""
    dense_samples, sparse_samples = build_samples()
    if query_ids is not None:
        known = [sample["query_id"] for sample in dense_samples]
        if not query_ids:
            raise ValueError("query_ids must not be empty.")
        if len(set(query_ids)) != len(query_ids):
            raise ValueError(f"query_ids contains duplicates: {query_ids}")
        unknown = [query_id for query_id in query_ids if query_id not in known]
        if unknown:
            raise ValueError(f"Unknown query_ids {unknown}; choose from {known}.")
        dense_samples = [sample for sample in dense_samples if sample["query_id"] in query_ids]
        sparse_samples = [sample for sample in sparse_samples if sample["query_id"] in query_ids]

    results = {}
    for name, (dense_weight, sparse_weight) in WEIGHTINGS.items():
        evaluator = ReciprocalRankFusionEvaluator(
            dense_samples,
            sparse_samples,
            at_k=10,
            rrf_k=60,
            write_csv=False,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        results[name] = evaluator()
    return results


def main() -> None:
    columns = [(query_id,) for query_id in _RANKINGS] + [None]
    print(f"{'weighting':<13} | {'queries':<11} | {'MRR@10':>7} | {'NDCG@10':>7}")
    print("-" * 47)
    # Evaluate each column once, then print rows grouped by weighting.
    results = [compare_weightings(list(column) if column else None) for column in columns]
    for name in WEIGHTINGS:
        for column, column_results in zip(columns, results):
            metrics = column_results[name]
            label = column[0] if column else "ALL (mean)"
            print(f"{name:<13} | {label:<11} | {metrics['mrr@10']:>7.4f} | {metrics['ndcg@10']:>7.4f}")

    print(
        """
How to read this:
- With equal weights, a document ranked 1st by one retriever and 2nd by the other gets exactly the same
  fused score as its mirror (1/61 + 1/62). The evaluator averages over that tie, so the per-query
  MRR@10 is 0.75 and NDCG@10 is about 0.815.
- Weighting a retriever 2:1 breaks the tie toward it: 1.0 on the query that retriever wins, and
  0.5 MRR@10 (about 0.631 NDCG@10) on the query it loses.
- The agreement control stays at 1.0 for every weighting.
- In this deliberately balanced fixture all weightings share the same mean MRR@10 (0.8333) and
  NDCG@10 (about 0.877). The mean hides opposite per-query effects, so there is no universal winner:
  choose weights on held-out queries that represent your workload.
- MAP treats ties pessimistically (aggregate 2/3 vs 5/6), so this example compares weightings with
  NDCG and MRR instead."""
    )


if __name__ == "__main__":
    main()
