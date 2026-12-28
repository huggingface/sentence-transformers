from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from sentence_transformers.base.evaluation.evaluator import BaseEvaluator

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor

    from sentence_transformers.sentence_transformer.model import SentenceTransformer


logger = logging.getLogger(__name__)


class TranslationEvaluator(BaseEvaluator):
    """
    Given two sets of sentences in different languages, e.g. (en_1, en_2, en_3...) and (fr_1, fr_2, fr_3, ...),
    and assuming that fr_i is the translation of en_i.
    Checks whether the most similar sentence has the same text as the expected translation.
    Computes accuracy in both directions.

    Args:
        source_sentences (List[str]): List of sentences in the source language.
        target_sentences (List[str]): List of sentences in the target language.
        show_progress_bar (bool): Whether to show a progress bar when computing embeddings. Defaults to False.
        batch_size (int): The batch size to compute sentence embeddings. Defaults to 16.
        name (str): The name of the evaluator. Defaults to an empty string.
        print_wrong_matches (bool): Whether to print incorrect matches. Defaults to False.
        write_csv (bool): Whether to write the evaluation results to a CSV file. Defaults to True.
        similarity_fct (Callable[[torch.Tensor, torch.Tensor], torch.Tensor], optional): Computes the similarity
            matrix between a block of source embeddings and all target embeddings. Defaults to ``model.similarity``.
        truncate_dim (int, optional): The dimension to truncate sentence embeddings to. If None, the model's
            current truncation dimension will be used. Defaults to None.

    Example:
        ::

            from sentence_transformers import SentenceTransformer
            from sentence_transformers.sentence_transformer.evaluation import TranslationEvaluator
            from datasets import load_dataset

            # Load a model
            model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')

            # Load a parallel sentences dataset
            dataset = load_dataset("sentence-transformers/parallel-sentences-news-commentary", "en-nl", split="train[:1000]")

            # Initialize the TranslationEvaluator using the same texts from two languages
            translation_evaluator = TranslationEvaluator(
                source_sentences=dataset["english"],
                target_sentences=dataset["non_english"],
                name="news-commentary-en-nl",
            )
            results = translation_evaluator(model)
            '''
            Evaluating translation matching Accuracy of the model on the news-commentary-en-nl dataset:
            Accuracy src2trg: 90.80
            Accuracy trg2src: 90.40
            '''
            print(translation_evaluator.primary_metric)
            # => "news-commentary-en-nl_mean_accuracy"
            print(results[translation_evaluator.primary_metric])
            # => 0.906
    """

    def __init__(
        self,
        source_sentences: list[str],
        target_sentences: list[str],
        show_progress_bar: bool = False,
        batch_size: int = 16,
        name: str = "",
        print_wrong_matches: bool = False,
        write_csv: bool = True,
        similarity_fct: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        truncate_dim: int | None = None,
    ):
        super().__init__()
        self.source_sentences = source_sentences
        self.target_sentences = target_sentences
        self.name = name
        self.batch_size = batch_size
        self.show_progress_bar = show_progress_bar
        self.print_wrong_matches = print_wrong_matches
        self.similarity_fct = similarity_fct
        self.truncate_dim = truncate_dim

        if len(self.source_sentences) != len(self.target_sentences):
            raise ValueError(
                f"source_sentences ({len(self.source_sentences)}) and target_sentences "
                f"({len(self.target_sentences)}) must have the same length."
            )
        if len(self.source_sentences) == 0:
            raise ValueError("TranslationEvaluator needs at least one source and target sentence pair.")

        if name:
            name = "_" + name

        self.csv_file = "translation_evaluation" + name + "_results.csv"
        self.csv_headers = ["epoch", "steps", "src2trg", "trg2src"]
        self.write_csv = write_csv
        self.primary_metric = "mean_accuracy"

    @torch.no_grad()
    def evaluate(
        self, model: SentenceTransformer, output_path: str | None = None, epoch: int = -1, steps: int = -1
    ) -> dict[str, float]:
        source_embeddings = self.embed_inputs(model, self.source_sentences)
        target_embeddings = torch.stack(self.embed_inputs(model, self.target_sentences))
        similarity_fct = self.similarity_fct if self.similarity_fct is not None else model.similarity

        correct_src2trg = 0
        correct_trg2src = 0
        num_sentences = len(self.source_sentences)
        block_size = 512
        for start in range(0, num_sentences, block_size):
            block = torch.stack(source_embeddings[start : start + block_size])
            similarities = similarity_fct(block, target_embeddings)
            scores, indices = similarities.max(dim=0)
            if start == 0:
                best_scores, best_indices = scores, indices
            else:
                # Keep the first maximum across blocks, including the first NaN.
                better = (scores > best_scores) | (scores.isnan() & ~best_scores.isnan())
                best_indices = torch.where(better, start + indices, best_indices)
                best_scores = torch.maximum(best_scores, scores)

            for i, max_idx in enumerate(similarities.argmax(dim=1).tolist(), start):
                if self.target_sentences[i] == self.target_sentences[max_idx]:
                    correct_src2trg += 1
                elif self.print_wrong_matches:
                    row = similarities[i - start].tolist()
                    print("\nIncorrect  : Source", i, "is most similar to target", max_idx, "instead of target", i)
                    print("Source     :", self.source_sentences[i])
                    print("Pred Target:", self.target_sentences[max_idx], f"(Score: {row[max_idx]:.4f})")
                    print("True Target:", self.target_sentences[i], f"(Score: {row[i]:.4f})")

                    results = sorted(enumerate(row), key=lambda x: x[1], reverse=True)
                    for idx, score in results[:5]:
                        print("\t", idx, f"(Score: {score:.4f})", self.target_sentences[idx])
            del similarities

        for i, max_idx in enumerate(best_indices.tolist()):
            if self.source_sentences[i] == self.source_sentences[max_idx]:
                correct_trg2src += 1

        acc_src2trg = correct_src2trg / num_sentences
        acc_trg2src = correct_trg2src / num_sentences

        logger.info(f"Accuracy src2trg: {acc_src2trg * 100:.2f}")
        logger.info(f"Accuracy trg2src: {acc_trg2src * 100:.2f}")

        return {
            "src2trg_accuracy": acc_src2trg,
            "trg2src_accuracy": acc_trg2src,
            "mean_accuracy": (acc_src2trg + acc_trg2src) / 2,
        }

    def embed_inputs(
        self,
        model: SentenceTransformer,
        sentences: str | list[str] | np.ndarray,
        **kwargs,
    ) -> list[Tensor]:
        return model.encode(
            sentences,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress_bar,
            convert_to_numpy=False,
            truncate_dim=self.truncate_dim,
            **kwargs,
        )

    def get_config_dict(self):
        config_dict = {}
        if self.truncate_dim is not None:
            config_dict["truncate_dim"] = self.truncate_dim
        return config_dict

    def _get_csv_value(self, header: str, metrics: dict[str, float]) -> float:
        if header in ("src2trg", "trg2src"):
            header += "_accuracy"
        return metrics[header]
