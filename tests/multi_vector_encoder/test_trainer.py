from __future__ import annotations

import tempfile
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from PIL import Image

import sentence_transformers.multi_vector_encoder.losses.multiple_negatives_ranking as mnrl_module
from sentence_transformers import (
    MultiVectorEncoder,
    MultiVectorEncoderTrainer,
    MultiVectorEncoderTrainingArguments,
)
from sentence_transformers.multi_vector_encoder.data_collator import MultiVectorEncoderDataCollator
from sentence_transformers.multi_vector_encoder.losses import (
    CachedMultiVectorMultipleNegativesRankingLoss,
    MultiVectorDistillKLDivLoss,
    MultiVectorMarginMSELoss,
    MultiVectorMultipleNegativesRankingLoss,
)
from sentence_transformers.util import is_training_available

if not is_training_available():
    pytest.skip(
        reason='Sentence Transformers was not installed with the `["train"]` extra.',
        allow_module_level=True,
    )


@pytest.fixture
def triplet_dataset() -> Dataset:
    return Dataset.from_dict(
        {
            "anchor": ["What is AI?", "Who invented the lightbulb?", "Capital of France?"],
            "positive": [
                "AI is the field of intelligent machines.",
                "Thomas Edison patented the lightbulb.",
                "Paris is the capital of France.",
            ],
            "negative": [
                "Trees produce oxygen.",
                "Alexander Bell invented the telephone.",
                "Berlin is the capital of Germany.",
            ],
        }
    )


@pytest.fixture
def kd_dataset() -> Dataset:
    # One column per candidate document, matching the (query, document_1, ..., document_N) shape
    # that resolve_ids produces and MultiVectorDistillKLDivLoss expects.
    return Dataset.from_dict(
        {
            "query": ["What is AI?", "Capital of France?"],
            "document_1": ["AI is intelligence in machines.", "Paris is the capital of France."],
            "document_2": ["Trees produce oxygen.", "Berlin is the capital of Germany."],
            "document_3": ["Cats are pets.", "Madrid is the capital of Spain."],
            "scores": [[5.0, 0.5, 0.1], [5.0, 0.3, 0.2]],
        }
    )


def _train(model: MultiVectorEncoder, dataset: Dataset, loss: torch.nn.Module) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        args = MultiVectorEncoderTrainingArguments(
            output_dir=tmpdir,
            num_train_epochs=1,
            per_device_train_batch_size=2,
            logging_steps=1,
            report_to=[],
            save_strategy="no",
        )
        trainer = MultiVectorEncoderTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            loss=loss,
        )
        trainer.train()


def test_default_loss_is_mnr(mve_bert_tiny_model: MultiVectorEncoder, triplet_dataset: Dataset) -> None:
    model = mve_bert_tiny_model
    with tempfile.TemporaryDirectory() as tmpdir:
        args = MultiVectorEncoderTrainingArguments(output_dir=tmpdir, report_to=[], save_strategy="no")
        trainer = MultiVectorEncoderTrainer(model=model, args=args, train_dataset=triplet_dataset)
        assert isinstance(trainer.loss, MultiVectorMultipleNegativesRankingLoss)


def test_train_with_mnr(mve_bert_tiny_model: MultiVectorEncoder, triplet_dataset: Dataset) -> None:
    model = mve_bert_tiny_model
    loss = MultiVectorMultipleNegativesRankingLoss(model)
    _train(model, triplet_dataset, loss)


def test_train_with_image_pairs() -> None:
    model = MultiVectorEncoder("huggingface-mic/vit-mic")
    images = [Image.new("RGB", (30, 30), color) for color in ("black", "white", "red", "blue")]
    dataset = Dataset.from_dict({"query": images[:2], "positive": images[2:]})
    with patch.object(mnrl_module, "all_gather_padded", wraps=mnrl_module.all_gather_padded) as gather:
        _train(model, dataset, MultiVectorMultipleNegativesRankingLoss(model, gather_across_devices=True))
    _, mask = gather.call_args.args
    assert mask.is_contiguous()
    assert mask.all()


def test_train_with_cached_mnr(mve_bert_tiny_model: MultiVectorEncoder, triplet_dataset: Dataset) -> None:
    model = mve_bert_tiny_model
    loss = CachedMultiVectorMultipleNegativesRankingLoss(model, mini_batch_size=2)
    _train(model, triplet_dataset, loss)


def test_train_with_distill_kl(mve_bert_tiny_model: MultiVectorEncoder, kd_dataset: Dataset) -> None:
    model = mve_bert_tiny_model
    loss = MultiVectorDistillKLDivLoss(model)
    _train(model, kd_dataset, loss)


def test_train_with_margin_mse(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    model = mve_bert_tiny_model
    dataset = Dataset.from_dict(
        {
            "query": ["What is AI?", "Capital of France?"],
            "positive": ["AI is the field of intelligent machines.", "Paris is the capital of France."],
            "negative": ["Trees produce oxygen.", "Berlin is the capital of Germany."],
            "label": [2.5, 3.0],
        }
    )
    loss = MultiVectorMarginMSELoss(model)
    _train(model, dataset, loss)


class _WrappedModel(torch.nn.Module):
    """Minimal DDP-like wrapper that forwards calls without exposing BaseModel attributes."""

    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


@pytest.mark.parametrize(
    "loss_class, dataset_fixture",
    [
        (MultiVectorMultipleNegativesRankingLoss, "triplet_dataset"),
        (MultiVectorDistillKLDivLoss, "kd_dataset"),
    ],
)
def test_losses_with_wrapped_model(mve_bert_tiny_model, tmp_path, request, loss_class, dataset_fixture) -> None:
    model = mve_bert_tiny_model.to("cpu")
    dataset = request.getfixturevalue(dataset_fixture)
    trainer = MultiVectorEncoderTrainer(
        model=model,
        args=MultiVectorEncoderTrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
        loss=loss_class(model),
    )
    trainer.model_wrapped = _WrappedModel(model)
    value = trainer.compute_loss(trainer.model_wrapped, trainer.data_collator(list(dataset)))
    value.backward()

    assert trainer.loss.model is trainer.model_wrapped
    assert torch.isfinite(value)
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in model.parameters())


def test_collator_pads_to_batch_longest_not_model_max_length(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    """A fresh MVE has ``document_length=None``. Before the fix the collator forced
    ``padding="max_length"`` which silently padded every batch to ``tokenizer.model_max_length``
    (e.g. 512). The collator now defers to the tokenizer default (``longest``) so a batch of short
    sequences stays short, and ``stack_padded_token_embeddings`` handles cross-column ragged T
    inside the losses.
    """
    model = mve_bert_tiny_model
    model[0].query_length = None
    model[0].document_length = None
    model[0].query_expansion = None
    collator = MultiVectorEncoderDataCollator(preprocess_fn=model.preprocess)
    features = [
        {"query": "short q", "positive": "short positive", "negative": "n"},
        {"query": "another", "positive": "still positive", "negative": "neg"},
    ]
    batch = collator(features)

    tokenizer_max = model[0].tokenizer.model_max_length
    assert tokenizer_max >= 128, f"sanity: tokenizer model_max_length unexpectedly small ({tokenizer_max})"

    for col in ("query", "positive", "negative"):
        ids = batch[f"{col}_input_ids"]
        assert ids.ndim == 2
        assert ids.shape[0] == len(features)
        assert ids.shape[1] < tokenizer_max, (
            f"column {col} padded to {ids.shape[1]} but tokenizer.model_max_length is {tokenizer_max}. "
            "The collator should pad to batch-longest, not the model max."
        )


def test_collator_within_column_rectangular_across_ragged_columns(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    """Within each column every row shares ``T`` (the loss reshapes per-column on ``dim=0``), but
    columns are independently padded to their own batch-longest. Cross-column ragged ``T`` is
    expected and handled downstream by ``stack_padded_token_embeddings``.
    """
    model = mve_bert_tiny_model
    model[0].query_length = None
    model[0].document_length = None
    model[0].query_expansion = None
    collator = MultiVectorEncoderDataCollator(preprocess_fn=model.preprocess)
    features = [
        {"query": "q", "positive": "this positive is appreciably longer than the query", "negative": "n"},
        {"query": "q2", "positive": "another positive of similar length to the first one", "negative": "neg"},
    ]
    batch = collator(features)

    query_T = batch["query_input_ids"].shape[1]
    positive_T = batch["positive_input_ids"].shape[1]
    negative_T = batch["negative_input_ids"].shape[1]

    assert batch["query_attention_mask"].shape == batch["query_input_ids"].shape
    assert batch["positive_attention_mask"].shape == batch["positive_input_ids"].shape
    assert batch["negative_attention_mask"].shape == batch["negative_input_ids"].shape

    assert positive_T > query_T, (
        f"columns should pad independently to their own longest (query_T={query_T}, positive_T={positive_T}). "
        "If they're forced equal, the collator is still hardcoding padding semantics."
    )
    assert positive_T > negative_T


def test_collator_assigns_task_by_position_regardless_of_name(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    """The collator assigns ``task`` by column POSITION (column 0 = query, the rest = document) to
    match the losses, which score positionally. Column names are not consulted, so a dataset whose
    first column is named "answer" still gets ``task="query"``, matching the loss. ``router_mapping``
    is the explicit override path.
    """
    model = mve_bert_tiny_model
    seen_tasks: list[str | None] = []
    original_preprocess = model.preprocess

    def spy(inputs, prompt=None, task=None, **kwargs):
        seen_tasks.append(task)
        return original_preprocess(inputs, prompt=prompt, task=task, **kwargs)

    collator = MultiVectorEncoderDataCollator(preprocess_fn=spy)
    features = [
        {"answer": "Paris is the capital of France.", "question": "Capital of France?", "negative": "Berlin"},
        {"answer": "AI is the field of intelligent machines.", "question": "What is AI?", "negative": "Toaster"},
    ]
    collator(features)

    assert seen_tasks == ["query", "document", "document"], f"positional task assignment broken: {seen_tasks}"


def test_collator_router_mapping_overrides_positional_default(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    """``router_mapping`` overrides the positional default per column."""
    model = mve_bert_tiny_model
    seen_tasks: list[str | None] = []
    original_preprocess = model.preprocess

    def spy(inputs, prompt=None, task=None, **kwargs):
        seen_tasks.append(task)
        return original_preprocess(inputs, prompt=prompt, task=task, **kwargs)

    collator = MultiVectorEncoderDataCollator(
        preprocess_fn=spy,
        router_mapping={"answer": "document", "question": "query"},
    )
    features = [{"answer": "Paris is the capital.", "question": "Capital?"}]
    collator(features)

    assert seen_tasks == ["document", "query"], f"router_mapping override broken: {seen_tasks}"


def test_collator_stamps_resolved_task_into_batch(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    """The collator stamps the task each column was tokenized with as ``{column}_task`` so the
    losses re-run the model under the same task (instead of re-deriving it positionally), also when
    ``router_mapping`` overrides the positional default."""
    model = mve_bert_tiny_model
    collator = MultiVectorEncoderDataCollator(
        preprocess_fn=model.preprocess,
        router_mapping={"answer": "document", "question": "query"},
    )
    features = [{"answer": "Paris is the capital.", "question": "Capital?"}]
    batch = collator(features)

    assert batch["answer_task"] == "document"
    assert batch["question_task"] == "query"


def _training_and_inference_tokens(model: MultiVectorEncoder, trainer: MultiVectorEncoderTrainer, dataset, columns):
    """Return, per column, the training tokens from the trainer's collator and the inference tokens."""
    batch = next(iter(trainer.get_train_dataloader()))
    to_tokens = model.tokenizer.convert_ids_to_tokens
    result = {}
    for column, task, prompt in columns:
        inference = model.preprocess(list(dataset[column]), prompt=prompt, task=task)
        result[column] = (
            to_tokens(batch[f"{column}_input_ids"][0]),
            to_tokens(inference["input_ids"][0]),
        )
    return result


def test_trainer_falls_back_to_model_prompts(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    """Without args.prompts, training must prepend the same model.prompts that
    encode_query / encode_document use at inference (#4657)."""
    model = mve_bert_tiny_model
    model.prompts = {"query": "[unused0] ", "document": "[unused1] "}
    dataset = Dataset.from_dict(
        {"query": ["what is the capital of france"], "answer": ["Paris is the capital of France."]}
    )
    trainer = MultiVectorEncoderTrainer(model=model, train_dataset=dataset)

    tokens = _training_and_inference_tokens(
        model,
        trainer,
        dataset,
        [("query", "query", model.prompts["query"]), ("answer", "document", model.prompts["document"])],
    )
    for column, (training, inference) in tokens.items():
        assert training == inference, f"{column}: training {training[:5]} != inference {inference[:5]}"


def _spy_prompts(model):
    seen = []
    original = model.preprocess

    def spy(inputs, prompt=None, task=None, **kwargs):
        seen.append((task, prompt))
        return original(inputs, prompt=prompt, task=task, **kwargs)

    model.preprocess = spy
    return seen


PAIR = {"query": ["what is the capital of france"], "answer": ["Paris is the capital of France."]}
MARKERS = {"query": "[unused0] ", "document": "[unused1] "}


def _train_prompts(model, dataset, **args_kwargs):
    seen = _spy_prompts(model)
    args = MultiVectorEncoderTrainingArguments(output_dir=tempfile.mkdtemp(), report_to="none", **args_kwargs)
    trainer = MultiVectorEncoderTrainer(model=model, args=args, train_dataset=dataset)
    seen.clear()
    next(iter(trainer.get_train_dataloader()))
    return seen


def _collate_prompts(model, rows, **args_kwargs):
    seen = _spy_prompts(model)
    args = MultiVectorEncoderTrainingArguments(output_dir=tempfile.mkdtemp(), report_to="none", **args_kwargs)
    trainer = MultiVectorEncoderTrainer(model=model, args=args, train_dataset=Dataset.from_dict(PAIR))
    seen.clear()
    trainer.data_collator(rows)
    return seen


def test_trainer_model_prompts_with_explicit_args_prompts(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    model = mve_bert_tiny_model
    model.prompts = dict(MARKERS)
    dataset = Dataset.from_dict(PAIR)

    # A string applies to every column and is not replaced by the model prompts.
    assert _train_prompts(model, dataset, prompts="P: ") == [("query", "P: "), ("document", "P: ")]
    # An empty string explicitly disables prompts for every column.
    assert _train_prompts(model, dataset, prompts="") == [("query", ""), ("document", "")]
    # A column mapping wins for the columns it names; unnamed columns fall back to the model prompts.
    assert _train_prompts(model, dataset, prompts={"answer": "D: "}) == [
        ("query", "[unused0] "),
        ("document", "D: "),
    ]
    assert _train_prompts(model, dataset, prompts={"query": ""}) == [("query", ""), ("document", "[unused1] ")]
    # An empty dict sets no prompt, so the model prompts apply.
    assert _train_prompts(model, dataset, prompts={}) == [("query", "[unused0] "), ("document", "[unused1] ")]


def test_trainer_without_model_prompts_unchanged(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    model = mve_bert_tiny_model
    dataset = Dataset.from_dict(PAIR)
    model.prompts = {"query": "", "document": ""}
    assert _train_prompts(model, dataset) == [("query", ""), ("document", "")]
    model.prompts = {}
    assert _train_prompts(model, dataset) == [("query", None), ("document", None)]


def test_trainer_model_prompts_follow_task_not_column_name(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    model = mve_bert_tiny_model
    model.prompts = dict(MARKERS)
    # First column is the query by position even though it is named "answer".
    dataset = Dataset.from_dict({"answer": ["Capital of France?"], "question": ["Paris is the capital."]})
    assert _train_prompts(model, dataset) == [("query", "[unused0] "), ("document", "[unused1] ")]
    # router_mapping overrides the task, and the fallback follows the overridden task.
    assert _train_prompts(model, dataset, router_mapping={"answer": "document", "question": "query"}) == [
        ("document", "[unused1] "),
        ("query", "[unused0] "),
    ]
    # Hard negatives (third column) are documents.
    triplet = Dataset.from_dict({"anchor": ["q"], "positive": ["p"], "negative": ["n"]})
    assert _train_prompts(model, triplet) == [
        ("query", "[unused0] "),
        ("document", "[unused1] "),
        ("document", "[unused1] "),
    ]


def test_trainer_model_prompts_document_aliases(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    model = mve_bert_tiny_model
    dataset = Dataset.from_dict(PAIR)
    # encode_document uses the first available of "document" / "passage" / "corpus".
    model.prompts = {"query": "Q: ", "corpus": "C: "}
    assert _train_prompts(model, dataset) == [("query", "Q: "), ("document", "C: ")]
    model.prompts = {"query": "Q: ", "passage": "P: ", "corpus": "C: "}
    assert _train_prompts(model, dataset) == [("query", "Q: "), ("document", "P: ")]
    # No query prompt: the query column gets none, like encode_query.
    model.prompts = {"document": "D: "}
    assert _train_prompts(model, dataset) == [("query", None), ("document", "D: ")]


def test_trainer_model_prompts_per_dataset(mve_bert_tiny_model: MultiVectorEncoder) -> None:
    model = mve_bert_tiny_model
    model.prompts = dict(MARKERS)
    row_a = {"query": "Capital of France?", "answer": "Paris.", "dataset_name": "a"}
    row_b = {"query": "What is AI?", "answer": "Intelligent machines.", "dataset_name": "b"}

    # Per-dataset column mapping: dataset "a" overrides the answer prompt, "b" is not listed.
    prompts = {"a": {"answer": "A: "}}
    assert _collate_prompts(model, [row_a], prompts=prompts) == [("query", "[unused0] "), ("document", "A: ")]
    assert _collate_prompts(model, [row_b], prompts=prompts) == [
        ("query", "[unused0] "),
        ("document", "[unused1] "),
    ]
    # Per-dataset string prompt applies to every column of that dataset.
    assert _collate_prompts(model, [row_a], prompts={"a": "S: "}) == [("query", "S: "), ("document", "S: ")]
