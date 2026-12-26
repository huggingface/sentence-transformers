from __future__ import annotations

import json
import logging
import math
import os

import numpy as np
from sklearn.metrics import average_precision_score
from tqdm import tqdm

from sentence_transformers.base.evaluation.evaluator import BaseEvaluator
from sentence_transformers.util.metrics import _binary_ndcg, _reciprocal_rank

logger = logging.getLogger(__name__)


def _positive_set(positive: str | list[str]) -> set[str]:
    return {positive} if isinstance(positive, str) else set(positive)


class ReciprocalRankFusionEvaluator(BaseEvaluator):
    """
    Evaluates dense and sparse rankings and their Reciprocal Rank Fusion (RRF) using MRR@k, NDCG@k, Recall@k, and MAP.

    Each hit contributes ``weight / (rrf_k + rank)`` to the fused score, with ranks starting at 1.
    Set ``dense_weight=1.1`` to increase the contribution of dense hits by 10%.

    MRR, NDCG, and Recall average over ties in fused scores.
    MAP, NDCG, and Recall are normalized using all known positives, including those absent from the retrieved lists.

    Args:
        dense_samples (list): A list of dictionaries for dense retriever results. Each dictionary should have:
            - 'query_id': The ID of the query
            - 'query': The search query text
            - 'positive': A list of relevant documents
            - 'documents': A ranked list of retrieved documents
        sparse_samples (list): A list of dictionaries for sparse retriever results with the same format
            as ``dense_samples``. If provided, the positive documents must match those of the corresponding
            dense sample, regardless of order.
        at_k (int): Only consider the top k documents for MRR, NDCG, and Recall. MAP uses the full retrieved
            ranking. Defaults to 10.
        rrf_k (int): Constant in the RRF formula. Defaults to 60.
        name (str): Name of the evaluator. Defaults to "".
        batch_size (int): Batch size used for the evaluation. Defaults to 32.
        show_progress_bar (bool): Output a progress bar. Defaults to False.
        write_csv (bool): Write results to CSV file. Defaults to True.
        write_predictions (bool): Whether to write the fused predictions to a JSONL file. Defaults to False.
        dense_weight (float): Finite, positive weight for dense results. Defaults to 1.0.
        sparse_weight (float): Finite, positive weight for sparse results. Defaults to 1.0.

    Example:
        See an example usage `Applications > Retrieve & Rerank <../../../examples/sparse_encoder/applications/retrieve_rerank/README.html>`_

    """

    def __init__(
        self,
        dense_samples: list[dict[str, str | list[str]]],
        sparse_samples: list[dict[str, str | list[str]]],
        at_k: int = 10,
        rrf_k: int = 60,
        name: str = "",
        batch_size: int = 32,
        show_progress_bar: bool = False,
        write_csv: bool = True,
        write_predictions: bool = False,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ):
        super().__init__()
        self.dense_samples = dense_samples
        self.sparse_samples = sparse_samples

        # Validate that both sample lists have the same length
        if len(dense_samples) != len(sparse_samples):
            raise ValueError(
                f"Dense samples ({len(dense_samples)}) and sparse samples ({len(sparse_samples)}) must have the same length"
            )

        # Both rankings are scored against the same relevance judgments.
        for i, (dense_sample, sparse_sample) in enumerate(zip(dense_samples, sparse_samples)):
            if "query_id" not in dense_sample or "query_id" not in sparse_sample:
                raise ValueError(f"Sample at index {i} missing 'query_id' field")

            if dense_sample["query_id"] != sparse_sample["query_id"]:
                raise ValueError(
                    f"Query ID mismatch at index {i}: {dense_sample['query_id']} != {sparse_sample['query_id']}"
                )

            labels = sparse_sample.get("positive")
            if labels is not None and _positive_set(dense_sample["positive"]) != _positive_set(labels):
                raise ValueError(f"Positive documents differ for query ID {dense_sample['query_id']}")

        self.at_k = at_k
        self.rrf_k = rrf_k
        for weight_name, weight in (("dense_weight", dense_weight), ("sparse_weight", sparse_weight)):
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"{weight_name} must be finite and positive.")
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.name = name
        self.batch_size = batch_size
        self.show_progress_bar = show_progress_bar
        self.write_predictions = write_predictions

        self.csv_file = "ReciprocalRankFusion_evaluation" + ("_" + name if name else "") + "_results.csv"
        self.csv_headers = [
            "epoch",
            "steps",
            "Dense_MAP",
            f"Dense_MRR@{self.at_k}",
            f"Dense_NDCG@{self.at_k}",
            f"Dense_Recall@{self.at_k}",
            "Sparse_MAP",
            f"Sparse_MRR@{self.at_k}",
            f"Sparse_NDCG@{self.at_k}",
            f"Sparse_Recall@{self.at_k}",
            "Fusion_MAP",
            f"Fusion_MRR@{self.at_k}",
            f"Fusion_NDCG@{self.at_k}",
            f"Fusion_Recall@{self.at_k}",
        ]
        self.write_csv = write_csv
        self.primary_metric = f"ndcg@{self.at_k}"

        if self.write_predictions:
            self.predictions_file = (
                "ReciprocalRankFusion_evaluation" + ("_" + name if name else "") + "_predictions.jsonl"
            )

    def __call__(self, output_path: str | None = None, epoch: int = -1, steps: int = -1) -> dict[str, float]:
        if epoch != -1:
            if steps == -1:
                out_txt = f" after epoch {epoch}"
            else:
                out_txt = f" in epoch {epoch} after {steps} steps"
        else:
            out_txt = ""

        logger.info(f"ReciprocalRankFusionEvaluator: Evaluating hybrid search on the {self.name} dataset{out_txt}:")
        logger.info(f"Processing {len(self.dense_samples)} samples")

        # Initialize scores
        dense_mrr_scores = []
        dense_ndcg_scores = []
        dense_ap_scores = []
        dense_recall_scores = []

        sparse_mrr_scores = []
        sparse_ndcg_scores = []
        sparse_ap_scores = []
        sparse_recall_scores = []

        fusion_mrr_scores = []
        fusion_ndcg_scores = []
        fusion_ap_scores = []
        fusion_recall_scores = []

        num_queries = 0
        num_positives = []
        fused_results_list = []

        # Process each pair of samples
        for i, (dense_sample, sparse_sample) in enumerate(
            tqdm(
                zip(self.dense_samples, self.sparse_samples),
                desc="Evaluating",
                disable=not self.show_progress_bar,
                total=len(self.dense_samples),
            )
        ):
            query_id = dense_sample["query_id"]

            # Verify query_id match (redundant since we checked in __init__, but good for safety)
            assert query_id == sparse_sample["query_id"], (
                f"Query ID mismatch: {query_id} != {sparse_sample['query_id']}"
            )

            query = dense_sample["query"]
            positive = dense_sample["positive"]
            if isinstance(positive, str):
                positive = [positive]
            positive_set = set(positive)

            # Get documents from both retrievers
            dense_docs = dense_sample["documents"]
            sparse_docs = sparse_sample["documents"]

            # Calculate base metrics for dense retriever
            dense_is_relevant = [int(sample in positive_set) for sample in dense_docs]

            dense_pred_scores = np.arange(len(dense_docs), 0, -1)
            dense_mrr, dense_ndcg, dense_ap = self.compute_metrics(dense_is_relevant, dense_pred_scores, len(positive))

            dense_mrr_scores.append(dense_mrr)
            dense_ndcg_scores.append(dense_ndcg)
            dense_ap_scores.append(dense_ap)
            dense_recall_scores.append(self._recall_at_k(dense_docs, positive_set))

            # Calculate base metrics for sparse retriever
            sparse_is_relevant = [int(sample in positive_set) for sample in sparse_docs]

            sparse_pred_scores = np.arange(len(sparse_docs), 0, -1)
            sparse_mrr, sparse_ndcg, sparse_ap = self.compute_metrics(
                sparse_is_relevant, sparse_pred_scores, len(positive)
            )

            sparse_mrr_scores.append(sparse_mrr)
            sparse_ndcg_scores.append(sparse_ndcg)
            sparse_ap_scores.append(sparse_ap)
            sparse_recall_scores.append(self._recall_at_k(sparse_docs, positive_set))

            # Create one-based rank maps for each retriever
            dense_ranks = {doc: rank for rank, doc in enumerate(dense_docs, start=1)}
            sparse_ranks = {doc: rank for rank, doc in enumerate(sparse_docs, start=1)}

            # Combine all unique documents, dense first, then sparse.
            all_docs = dict.fromkeys([*dense_ranks, *sparse_ranks])

            # Calculate RRF scores
            rrf_scores = {}
            for doc in all_docs:
                score = 0.0
                if doc in dense_ranks:
                    score += self.dense_weight / (self.rrf_k + dense_ranks[doc])
                if doc in sparse_ranks:
                    score += self.sparse_weight / (self.rrf_k + sparse_ranks[doc])
                rrf_scores[doc] = score

            # Sort documents by RRF scores in descending order
            fused_docs = sorted(rrf_scores.keys(), key=lambda doc: rrf_scores[doc], reverse=True)

            # Create binary relevance list for evaluation
            fusion_is_relevant = [int(sample in positive_set) for sample in fused_docs]

            num_queries += 1
            num_positives.append(len(positive))

            fusion_pred_scores = [rrf_scores[doc] for doc in fused_docs]
            fusion_mrr, fusion_ndcg, fusion_ap = self.compute_metrics(
                fusion_is_relevant, fusion_pred_scores, len(positive)
            )

            fusion_mrr_scores.append(fusion_mrr)
            fusion_ndcg_scores.append(fusion_ndcg)
            fusion_ap_scores.append(fusion_ap)
            fusion_recall_scores.append(self._recall_at_k(fused_docs, positive_set, fusion_pred_scores))

            # Store fused results for prediction file if requested
            if self.write_predictions:
                fused_results_list.append(
                    {"query_id": query_id, "query": query, "positive": positive, "documents": fused_docs}
                )

        # Calculate mean scores
        mean_dense_mrr = np.mean(dense_mrr_scores)
        mean_dense_ndcg = np.mean(dense_ndcg_scores)
        mean_dense_ap = np.mean(dense_ap_scores)
        mean_dense_recall = np.mean(dense_recall_scores)

        mean_sparse_mrr = np.mean(sparse_mrr_scores)
        mean_sparse_ndcg = np.mean(sparse_ndcg_scores)
        mean_sparse_ap = np.mean(sparse_ap_scores)
        mean_sparse_recall = np.mean(sparse_recall_scores)

        mean_fusion_mrr = np.mean(fusion_mrr_scores)
        mean_fusion_ndcg = np.mean(fusion_ndcg_scores)
        mean_fusion_ap = np.mean(fusion_ap_scores)
        mean_fusion_recall = np.mean(fusion_recall_scores)
        # Store metrics
        metrics = {
            "dense_map": mean_dense_ap,
            f"dense_mrr@{self.at_k}": mean_dense_mrr,
            f"dense_ndcg@{self.at_k}": mean_dense_ndcg,
            f"dense_recall@{self.at_k}": mean_dense_recall,
            "sparse_map": mean_sparse_ap,
            f"sparse_mrr@{self.at_k}": mean_sparse_mrr,
            f"sparse_ndcg@{self.at_k}": mean_sparse_ndcg,
            f"sparse_recall@{self.at_k}": mean_sparse_recall,
            "map": mean_fusion_ap,
            f"mrr@{self.at_k}": mean_fusion_mrr,
            f"ndcg@{self.at_k}": mean_fusion_ndcg,
            f"recall@{self.at_k}": mean_fusion_recall,
        }

        # Log results
        logger.info(
            f"Queries: {num_queries}\t"
            f"Positives: Min {min(num_positives) if num_positives else 0:.1f}, "
            f"Mean {np.mean(num_positives) if num_positives else 0:.1f}, "
            f"Max {max(num_positives) if num_positives else 0:.1f}"
        )

        # Display metrics with comparison
        width = len(f"Recall@{self.at_k}")
        header = (
            f"{'Metric':<{width}} | {'Dense':^8} | {'Sparse':^8} | {'Fusion':^8} | "
            f"{'Gain vs Dense':^13} | {'Gain vs Sparse':^14} |"
        )
        logger.info("=" * len(header))
        logger.info(header)
        logger.info("-" * len(header))
        for label, dense, sparse, fusion in (
            ("MAP", mean_dense_ap, mean_sparse_ap, mean_fusion_ap),
            (f"MRR@{self.at_k}", mean_dense_mrr, mean_sparse_mrr, mean_fusion_mrr),
            (f"NDCG@{self.at_k}", mean_dense_ndcg, mean_sparse_ndcg, mean_fusion_ndcg),
            (f"Recall@{self.at_k}", mean_dense_recall, mean_sparse_recall, mean_fusion_recall),
        ):
            logger.info(
                f"{label:<{width}} | {dense:>8.2%} | {sparse:>8.2%} | {fusion:>8.2%} | "
                f"{fusion - dense:>+13.2%} | {fusion - sparse:>+14.2%} |"
            )
        logger.info("=" * len(header))

        # Write results to CSV if requested
        if output_path is not None:
            os.makedirs(output_path, exist_ok=True)

            if self.write_csv:
                self._write_csv_row(
                    output_path,
                    [
                        epoch,
                        steps,
                        mean_dense_ap,
                        mean_dense_mrr,
                        mean_dense_ndcg,
                        mean_dense_recall,
                        mean_sparse_ap,
                        mean_sparse_mrr,
                        mean_sparse_ndcg,
                        mean_sparse_recall,
                        mean_fusion_ap,
                        mean_fusion_mrr,
                        mean_fusion_ndcg,
                        mean_fusion_recall,
                    ],
                )

            # Write prediction results if requested
            if self.write_predictions and fused_results_list:
                json_path = os.path.join(output_path, self.predictions_file)
                with open(json_path, mode="w", encoding="utf-8") as f:
                    for result in fused_results_list:
                        f.write(json.dumps(result) + "\n")
                logger.info(f"Wrote fused ranking predictions to {json_path}")

        # Prefix metrics with name if provided
        metrics = self.prefix_name_to_metrics(metrics, self.name)

        return metrics

    def _recall_at_k(self, documents: list[str], positives: set[str], scores: list[float] | None = None) -> float:
        """Count distinct positives in rank order, averaging over ties at the fusion cutoff."""
        k = self.at_k
        if not positives or k <= 0:
            return 0.0
        if scores is None or k >= len(scores) or scores[k - 1] != scores[k]:
            return len(positives.intersection(documents[:k])) / len(positives)

        start = scores.index(scores[k])
        size = scores.count(scores[k])
        hits = len(positives.intersection(documents[:start]))
        tied_hits = len(positives.intersection(documents[start : start + size]))
        return (hits + tied_hits * (k - start) / size) / len(positives)

    def compute_metrics(self, y_true, y_pred, num_positives: int | None = None):
        """Compute MRR, NDCG, and AP using all known positives for normalization."""
        num_retrieved_positives = sum(y_true)
        if num_retrieved_positives == 0:
            return 0, 0, 0
        num_positives = max(num_positives or 0, num_retrieved_positives)
        mrr = _reciprocal_rank(y_true, y_pred, k=self.at_k)
        ndcg = _binary_ndcg(y_true, y_pred, k=self.at_k, num_positives=num_positives)
        ap = average_precision_score(y_true, y_pred) * (num_retrieved_positives / num_positives)
        return mrr, ndcg, ap

    def get_config_dict(self):
        return {
            "at_k": self.at_k,
            "rrf_k": self.rrf_k,
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "write_predictions": self.write_predictions,
        }
