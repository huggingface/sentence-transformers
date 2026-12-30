from __future__ import annotations

import csv
from unittest.mock import call, patch

import numpy as np
import pytest

from sentence_transformers.base.evaluation import SequentialEvaluator
from sentence_transformers.multi_vector_encoder.evaluation import MultiVectorNanoRetrievalEvaluator
from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling
from sentence_transformers.sentence_transformer.evaluation import NanoRetrievalEvaluator
from sentence_transformers.sparse_encoder.evaluation import SparseNanoRetrievalEvaluator
from sentence_transformers.util import cos_sim, dot_score
from tests.sentence_transformer.evaluation.test_nanobeir_evaluator import LocalNanoBEIREvaluator


@pytest.mark.parametrize(
    "evaluator_class, model_fixture",
    [
        (NanoRetrievalEvaluator, "stsb_bert_tiny_model"),
        (SparseNanoRetrievalEvaluator, "splade_bert_tiny_model"),
        (MultiVectorNanoRetrievalEvaluator, "mve_bert_tiny_model"),
    ],
)
def test_nano_retrieval_evaluator_discovers_and_aggregates_tasks(
    evaluator_class, model_fixture, nano_datasets, request, tmp_path
):
    model = request.getfixturevalue(model_fixture)
    evaluator = evaluator_class(nano_datasets.dataset_id, ndcg_at_k=[1], aggregate_key="macro_mean")
    nano_datasets.discover.assert_called_once_with(nano_datasets.dataset_id, "qrels")
    assert evaluator.splits == nano_datasets.splits
    assert nano_datasets.load.call_args_list == [
        call(nano_datasets.dataset_id, subset, split=split)
        for split in nano_datasets.splits
        for subset in ["corpus", "queries", "qrels"]
    ]

    results = evaluator(model, output_path=str(tmp_path), epoch=0, steps=1)
    metric = f"{model.similarity_fn_name}_ndcg@1"
    scores = [results[f"custom-nano_{split}_{metric}"] for split in nano_datasets.splits]
    assert sorted(scores) == [0.0, 1.0]
    assert evaluator.primary_metric == f"custom-nano_macro_mean_{metric}"
    assert results[evaluator.primary_metric] == 0.5
    assert evaluator in model.model_card_data.eval_results_dict

    evaluator(model, output_path=str(tmp_path), epoch=1, steps=2)
    with (tmp_path / evaluator.csv_file).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == evaluator.csv_headers
    assert [row[:2] for row in rows[1:]] == [["0", "1"], ["1", "2"]]
    assert all(len(row) == len(rows[0]) for row in rows)


def test_nano_retrieval_evaluator_explicit_splits_name_and_prompts(nano_datasets):
    evaluator = NanoRetrievalEvaluator(
        nano_datasets.dataset_id,
        splits=["second_task"],
        name="MLDR",
        query_prompts="query: ",
        corpus_prompts={"second_task": "passage: "},
        truncate_dim=64,
    )
    nano_datasets.discover.assert_not_called()
    assert evaluator.name == "MLDR_mean_64"
    assert evaluator.csv_file == "MLDR_evaluation_mean_64_results.csv"
    assert evaluator.evaluators[0].name == "MLDR_second_task_64"
    assert evaluator.evaluators[0].query_prompt == "query: "
    assert evaluator.evaluators[0].corpus_prompt == "passage: "
    assert evaluator.get_config_dict() == {
        "dataset_id": nano_datasets.dataset_id,
        "splits": ["second_task"],
        "truncate_dim": 64,
        "query_prompts": {"second_task": "query: "},
        "corpus_prompts": {"second_task": "passage: "},
    }


@pytest.mark.parametrize(
    "evaluator_class, model_fixture, parameter, value",
    [
        (NanoRetrievalEvaluator, "stsb_bert_tiny_model", "truncate_dim", 64),
        (SparseNanoRetrievalEvaluator, "splade_bert_tiny_model", "max_active_dims", 32),
    ],
)
def test_nano_retrieval_evaluators_write_separate_csv_files(
    evaluator_class, model_fixture, parameter, value, nano_datasets, request, tmp_path
):
    model = request.getfixturevalue(model_fixture)
    evaluators = [evaluator_class(nano_datasets.dataset_id, **{parameter: setting}) for setting in (None, value)]
    SequentialEvaluator(evaluators)(model, output_path=str(tmp_path), epoch=0, steps=1)
    assert [evaluator.csv_file for evaluator in evaluators] == [
        "custom-nano_evaluation_mean_results.csv",
        f"custom-nano_evaluation_mean_{value}_results.csv",
    ]
    for evaluator in evaluators:
        with (tmp_path / evaluator.csv_file).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert rows[0] == evaluator.csv_headers
        assert [row[:2] for row in rows[1:]] == [["0", "1"]]


@pytest.mark.parametrize(
    "evaluator_class, kwargs",
    [
        (NanoRetrievalEvaluator, {}),
        (SparseNanoRetrievalEvaluator, {"max_active_dims": 32}),
        (MultiVectorNanoRetrievalEvaluator, {"token_pooling": HierarchicalTokenPooling(max_tokens=4)}),
    ],
)
def test_nano_retrieval_evaluator_validation(evaluator_class, kwargs, nano_datasets):
    with pytest.raises(ValueError, match="splits cannot be empty"):
        evaluator_class(nano_datasets.dataset_id, splits=[], **kwargs)
    with pytest.raises(ValueError, match="missing query prompts"):
        evaluator_class(nano_datasets.dataset_id, query_prompts={"first_task": "query: "}, **kwargs)
    with pytest.raises(ValueError, match="would be overwritten"):
        evaluator_class(nano_datasets.dataset_id, splits=["mean"], **kwargs)
    evaluator_class(nano_datasets.dataset_id, splits=["mean"], aggregate_key="avg", **kwargs)


def test_nano_retrieval_repeated_cutoffs(nano_datasets, stsb_bert_tiny_model):
    evaluator = NanoRetrievalEvaluator(
        nano_datasets.dataset_id,
        accuracy_at_k=[1, 1],
        mrr_at_k=[1, 1],
        precision_recall_at_k=[1, 1],
        ndcg_at_k=[1, 1],
        map_at_k=[1, 1],
    )
    results = evaluator(stsb_bert_tiny_model)

    assert results["custom-nano_mean_cosine_accuracy@1"] == 0.5
    assert results["custom-nano_mean_cosine_mrr@1"] == 0.5
    assert len(evaluator.csv_headers) == len(set(evaluator.csv_headers))
    assert all(split.csv_headers == evaluator.csv_headers for split in evaluator.evaluators)


def test_nano_retrieval_evaluator_custom_aggregation(nano_datasets, stsb_bert_tiny_model):
    evaluator = NanoRetrievalEvaluator(
        nano_datasets.dataset_id, aggregate_fn=np.max, aggregate_key="max", ndcg_at_k=[1]
    )
    results = evaluator(stsb_bert_tiny_model)
    assert results[evaluator.primary_metric] == 1.0


@pytest.mark.parametrize(
    "evaluator_class, model_fixture, main_score_function",
    [
        (NanoRetrievalEvaluator, "stsb_bert_tiny_model", "dot"),
        (SparseNanoRetrievalEvaluator, "splade_bert_tiny_model", "cosine"),
        (MultiVectorNanoRetrievalEvaluator, "mve_bert_tiny_model", "meanmaxsim"),
    ],
)
def test_nano_retrieval_main_score_function(
    evaluator_class, model_fixture, main_score_function, nano_datasets, request
):
    model = request.getfixturevalue(model_fixture)
    assert model.similarity_fn_name != main_score_function
    evaluator = evaluator_class(nano_datasets.dataset_id, main_score_function=main_score_function, write_csv=False)
    metrics = SequentialEvaluator([evaluator])(model)
    assert evaluator.primary_metric == f"custom-nano_mean_{main_score_function}_ndcg@10"
    assert evaluator.score_function_names == [main_score_function]
    assert all(part.score_function_names == [main_score_function] for part in evaluator.evaluators)
    assert metrics["sequential_score"] == metrics[evaluator.primary_metric]


def test_nano_retrieval_selects_custom_main_score_function(nano_datasets, word_embeddings_model):
    evaluator = NanoRetrievalEvaluator(
        nano_datasets.dataset_id,
        score_functions={"cosine": cos_sim, "custom-dot": dot_score},
        main_score_function="custom-dot",
        ndcg_at_k=[1],
        write_csv=False,
    )
    metrics = SequentialEvaluator([evaluator])(word_embeddings_model)

    assert evaluator.primary_metric == "custom-nano_mean_custom-dot_ndcg@1"
    assert metrics["sequential_score"] == metrics[evaluator.primary_metric]
    assert "custom-nano_mean_cosine_ndcg@1" in metrics


@pytest.mark.parametrize(
    "evaluator_class", [NanoRetrievalEvaluator, SparseNanoRetrievalEvaluator, MultiVectorNanoRetrievalEvaluator]
)
def test_nano_retrieval_evaluator_loading_errors(evaluator_class, nano_datasets):
    nano_datasets.discover.side_effect = RuntimeError("unavailable")
    with pytest.raises(ValueError, match="Could not get the splits") as error:
        evaluator_class(nano_datasets.dataset_id)
    assert isinstance(error.value.__cause__, RuntimeError)

    del nano_datasets.subsets["corpus"]
    with pytest.raises(ValueError, match="Could not load subset 'corpus' split 'first_task'"):
        evaluator_class(nano_datasets.dataset_id, splits=["first_task"])

    nano_datasets.subsets["corpus"] = nano_datasets.subsets["queries"].remove_columns("text")
    with pytest.raises(ValueError, match="missing required columns.*text"):
        evaluator_class(nano_datasets.dataset_id, splits=["first_task"])


@pytest.mark.parametrize("evaluator_class", [NanoRetrievalEvaluator, MultiVectorNanoRetrievalEvaluator])
@pytest.mark.parametrize("image_column", ["image", "input"])
def test_nano_retrieval_evaluator_corpus_column(evaluator_class, image_column, nano_datasets):
    from datasets import Dataset
    from PIL import Image

    images = [Image.new("RGB", (8, 8), color) for color in ["red", "blue"]]
    nano_datasets.subsets["corpus"] = Dataset.from_list(
        [
            {"_id": "d0", "text": "Paris is the capital of France.", image_column: images[0]},
            {"_id": "d1", "text": "", image_column: images[1]},
            {"_id": "d2", "text": "A page without an image.", image_column: None},
        ]
    )

    corpus_column = "image" if image_column == "image" else None
    evaluator = evaluator_class(nano_datasets.dataset_id, splits=["first_task"], corpus_column=corpus_column)
    corpus = evaluator.evaluators[0].corpus
    assert evaluator.evaluators[0].corpus_ids == ["d0", "d1"]
    assert all(isinstance(document, Image.Image) for document in corpus)
    assert evaluator.get_config_dict().get("corpus_column") == corpus_column

    with patch("datasets.Image.decode_example", side_effect=AssertionError("Unused image column was decoded")):
        evaluator = evaluator_class(nano_datasets.dataset_id, splits=["first_task"], corpus_column="text")
    assert evaluator.evaluators[0].corpus_ids == ["d0", "d2"]
    assert evaluator.get_config_dict()["corpus_column"] == "text"

    nano_datasets.subsets["corpus"] = nano_datasets.subsets["corpus"].remove_columns("text")
    evaluator = evaluator_class(nano_datasets.dataset_id, splits=["first_task"], corpus_column=corpus_column)
    assert evaluator.evaluators[0].corpus_ids == ["d0", "d1"]

    with pytest.raises(ValueError, match="missing required columns.*markdown"):
        evaluator_class(nano_datasets.dataset_id, splits=["first_task"], corpus_column="markdown")


@pytest.mark.parametrize(
    "evaluator_class", [NanoRetrievalEvaluator, SparseNanoRetrievalEvaluator, MultiVectorNanoRetrievalEvaluator]
)
@pytest.mark.parametrize("input_column", ["text", "input"])
def test_nano_retrieval_evaluator_input_columns(evaluator_class, input_column, nano_datasets):
    from datasets import Dataset

    nano_datasets.subsets["corpus"] = Dataset.from_list([{"_id": "d0", input_column: "document"}])
    nano_datasets.subsets["queries"] = Dataset.from_list(
        [{"_id": "q0", "text": "original query", "input": "preferred query"}]
    )
    evaluator = evaluator_class(nano_datasets.dataset_id, splits=["first_task"])
    assert evaluator.evaluators[0].corpus == ["document"]
    assert evaluator.evaluators[0].queries == ["preferred query"]
    assert "corpus_column" not in evaluator.get_config_dict()

    nano_datasets.subsets["queries"] = nano_datasets.subsets["queries"].remove_columns("text")
    evaluator = evaluator_class(nano_datasets.dataset_id, splits=["first_task"])
    assert evaluator.evaluators[0].queries == ["preferred query"]


def test_nano_retrieval_evaluator_resolves_columns_per_split(nano_datasets):
    load = nano_datasets.load.side_effect

    def load_split(dataset_id, subset, split):
        dataset = load(dataset_id, subset, split)
        if subset in ("corpus", "queries") and split == "first_task":
            dataset = dataset.rename_column("text", "input")
        return dataset

    nano_datasets.load.side_effect = load_split
    evaluator = NanoRetrievalEvaluator(nano_datasets.dataset_id)
    assert evaluator.evaluators[0].corpus == evaluator.evaluators[1].corpus
    assert evaluator.evaluators[0].queries == evaluator.evaluators[1].queries
    assert evaluator.corpus_column is None


def test_nano_retrieval_evaluator_array_inputs(nano_datasets):
    from datasets import Dataset

    nano_datasets.subsets["corpus"] = Dataset.from_list([{"_id": "d0", "input": [0.1, 0.2]}]).with_format(
        "numpy", columns=["input"], output_all_columns=True
    )
    evaluator = NanoRetrievalEvaluator(nano_datasets.dataset_id, splits=["first_task"])
    np.testing.assert_allclose(evaluator.evaluators[0].corpus[0], [0.1, 0.2])


def test_nanobeir_evaluator_is_nano_retrieval_evaluator() -> None:
    evaluator = LocalNanoBEIREvaluator(dataset_names=["msmarco", "NQ"], query_prompts="query: ")
    assert isinstance(evaluator, NanoRetrievalEvaluator)
    assert evaluator.name == "NanoBEIR_mean"
    assert evaluator.csv_file == "NanoBEIR_evaluation_mean_results.csv"
    assert [sub_evaluator.name for sub_evaluator in evaluator.evaluators] == ["NanoMSMARCO", "NanoNQ"]
    assert evaluator.get_config_dict() == {
        "dataset_names": ["msmarco", "NQ"],
        "dataset_id": "sentence-transformers/NanoBEIR-en",
        "query_prompts": {"msmarco": "query: ", "NQ": "query: "},
    }
