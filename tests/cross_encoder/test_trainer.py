from __future__ import annotations

import os
import tempfile
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.utils import parameters_to_vector
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

from sentence_transformers.base.evaluation import BaseEvaluator
from sentence_transformers.base.modules import Router
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.data_collator import CrossEncoderDataCollator
from sentence_transformers.cross_encoder.evaluation import CrossEncoderCorrelationEvaluator
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss, MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.readers import InputExample
from sentence_transformers.util import is_datasets_available, is_training_available

if is_datasets_available():
    from datasets import Dataset, DatasetDict

if not is_training_available():
    pytest.skip(
        reason='Sentence Transformers was not installed with the `["train"]` extra.',
        allow_module_level=True,
    )


def test_trainer_multi_dataset_errors(reranker_bert_tiny_model: CrossEncoder, stsb_dataset_dict: DatasetDict) -> None:
    train_dataset = stsb_dataset_dict["train"]
    loss = {
        "multi_nli": BinaryCrossEntropyLoss(model=reranker_bert_tiny_model),
        "snli": BinaryCrossEntropyLoss(model=reranker_bert_tiny_model),
        "stsb": BinaryCrossEntropyLoss(model=reranker_bert_tiny_model),
    }
    with pytest.raises(
        ValueError, match="If the provided `loss` is a dict, then the `train_dataset` must be a `DatasetDict`."
    ):
        CrossEncoderTrainer(model=reranker_bert_tiny_model, train_dataset=train_dataset, loss=loss)

    train_dataset = DatasetDict(
        {
            "multi_nli": stsb_dataset_dict["train"],
            "snli": stsb_dataset_dict["train"],
            "stsb": stsb_dataset_dict["train"],
            "stsb-extra": stsb_dataset_dict["train"],
        }
    )
    with pytest.raises(
        ValueError,
        match="If the provided `loss` is a dict, then all keys from the `train_dataset` dictionary must occur in `loss` also. "
        r"Currently, \['stsb-extra'\] occurs in `train_dataset` but not in `loss`.",
    ):
        CrossEncoderTrainer(model=reranker_bert_tiny_model, train_dataset=train_dataset, loss=loss)

    train_dataset = DatasetDict(
        {
            "multi_nli": stsb_dataset_dict["train"],
            "snli": stsb_dataset_dict["train"],
            "stsb": stsb_dataset_dict["train"],
        }
    )
    with pytest.raises(
        ValueError, match="If the provided `loss` is a dict, then the `eval_dataset` must be a `DatasetDict`."
    ):
        CrossEncoderTrainer(
            model=reranker_bert_tiny_model,
            train_dataset=train_dataset,
            eval_dataset=stsb_dataset_dict["validation"],
            loss=loss,
        )

    eval_dataset = DatasetDict(
        {
            "multi_nli": stsb_dataset_dict["validation"],
            "snli": stsb_dataset_dict["validation"],
            "stsb": stsb_dataset_dict["validation"],
            "stsb-extra-1": stsb_dataset_dict["validation"],
            "stsb-extra-2": stsb_dataset_dict["validation"],
        }
    )
    with pytest.raises(
        ValueError,
        match="If the provided `loss` is a dict, then all keys from the `eval_dataset` dictionary must occur in `loss` also. "
        r"Currently, \['stsb-extra-1', 'stsb-extra-2'\] occur in `eval_dataset` but not in `loss`.",
    ):
        CrossEncoderTrainer(
            model=reranker_bert_tiny_model, train_dataset=train_dataset, eval_dataset=eval_dataset, loss=loss
        )


@pytest.mark.parametrize("column_name", ["prompt", "task"])
@pytest.mark.parametrize("with_metadata", [False, True])
def test_trainer_prompt_task_columns(
    reranker_bert_tiny_model: CrossEncoder, column_name: str, with_metadata: bool, tmp_path: Path
) -> None:
    rows = {
        column_name: ["What is a cat?", "How tall is Everest?"],
        "response": ["A feline.", "8849 m."],
        "negative": ["A dog.", "100 m."],
    }
    dataset = Dataset.from_dict(rows)
    if with_metadata:
        dataset = DatasetDict({"example": dataset})
    args = CrossEncoderTrainingArguments(
        output_dir=str(tmp_path),
        prompts={"example": "Search: "} if with_metadata else None,
        router_mapping={"example": "rerank"} if with_metadata else {},
        max_steps=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        save_strategy="no",
        report_to="none",
    )
    loss = MultipleNegativesRankingLoss(reranker_bert_tiny_model)
    seen = []
    original_forward = loss.forward

    def track_inputs(inputs, labels, prompt=None, task=None):
        seen.append((inputs, prompt, task))
        return original_forward(inputs, labels, prompt=prompt, task=task)

    loss.forward = track_inputs
    trainer = CrossEncoderTrainer(model=reranker_bert_tiny_model, args=args, train_dataset=dataset, loss=loss)
    trainer.train()
    trainer.evaluate(eval_dataset=dataset)

    assert len(seen) == 2
    for inputs, prompt, task in seen:
        assert sorted(zip(*inputs)) == sorted(zip(*rows.values()))
        assert prompt == ("Search: " if with_metadata else None)
        assert task == ("rerank" if with_metadata else None)


def test_trainer_per_dataset_router_mapping_without_prompts(
    reranker_bert_tiny_model: CrossEncoder, tmp_path: Path
) -> None:
    """A per-dataset router_mapping alone must route each dataset's batches to its own task."""
    train_dataset = DatasetDict(
        {
            "dataset_a": Dataset.from_dict({"query": ["a1", "a2"], "response": ["A1", "A2"]}),
            "dataset_b": Dataset.from_dict({"query": ["b1", "b2"], "response": ["B1", "B2"]}),
        }
    )
    args = CrossEncoderTrainingArguments(
        output_dir=str(tmp_path),
        router_mapping={"dataset_a": "task_a", "dataset_b": "task_b"},
        num_train_epochs=1,
        per_device_train_batch_size=2,
        save_strategy="no",
        report_to="none",
    )
    loss = MultipleNegativesRankingLoss(reranker_bert_tiny_model)
    seen = []
    original_forward = loss.forward

    def track_task(inputs, labels, prompt=None, task=None):
        seen.append((sorted(inputs[0]), task))
        return original_forward(inputs, labels, prompt=prompt, task=task)

    loss.forward = track_task
    trainer = CrossEncoderTrainer(model=reranker_bert_tiny_model, args=args, train_dataset=train_dataset, loss=loss)
    trainer.train()

    assert sorted(seen) == [(["a1", "a2"], "task_a"), (["b1", "b2"], "task_b")]


def test_trainer_per_dataset_router_mapping_with_router(
    reranker_bert_tiny_model: CrossEncoder, tmp_path: Path
) -> None:
    """Each dataset trains its own Router route, as configured with a per-dataset router_mapping."""
    modules = list(reranker_bert_tiny_model.children())
    router = Router(
        {"fast": [deepcopy(module) for module in modules], "slow": [deepcopy(module) for module in modules]},
        default_route="fast",
    )
    model = CrossEncoder(modules=[router])
    route_calls = {route: 0 for route in router.sub_modules}
    for route, route_modules in router.sub_modules.items():
        route_modules[0].register_forward_hook(
            lambda *_, route=route: route_calls.__setitem__(route, route_calls[route] + 1)
        )

    pairs = Dataset.from_dict({"query": ["a", "b"], "response": ["x", "y"], "label": [1.0, 0.0]})
    train_dataset = DatasetDict({"ds_fast": pairs, "ds_slow": pairs})
    args = CrossEncoderTrainingArguments(
        output_dir=str(tmp_path),
        router_mapping={"ds_fast": "fast", "ds_slow": "slow"},
        num_train_epochs=1,
        per_device_train_batch_size=2,
        save_strategy="no",
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model, args=args, train_dataset=train_dataset, loss=BinaryCrossEntropyLoss(model)
    )
    route_calls.update(dict.fromkeys(route_calls, 0))
    trainer.train()

    assert route_calls["fast"] > 0
    assert route_calls["slow"] > 0


def test_model_card_reuse(reranker_bert_tiny_model_v54: CrossEncoder):
    model = reranker_bert_tiny_model_v54
    assert model._model_card_text
    # Reuse the model card if no training was done
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_folder:
        model_path = Path(tmp_folder) / "tiny_model_local"
        model.save_pretrained(str(model_path))

        with open(model_path / "README.md", encoding="utf8") as f:
            model_card_text = f.read()
        assert model_card_text == model._model_card_text

    # Create a new model card if a Trainer was initialized
    CrossEncoderTrainer(model=model)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_folder:
        model_path = Path(tmp_folder) / "tiny_model_local"
        model.save_pretrained(str(model_path))

        with open(model_path / "README.md", encoding="utf8") as f:
            model_card_text = f.read()
        assert model_card_text != model._model_card_text


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("train_dict", [False, True])
@pytest.mark.parametrize("eval_dict", [False, True])
@pytest.mark.parametrize("loss_dict", [False, True])
def test_trainer(
    reranker_bert_tiny_model: CrossEncoder,
    stsb_dataset_dict: DatasetDict,
    streaming: bool,
    train_dict: bool,
    eval_dict: bool,
    loss_dict: bool,
) -> None:
    """
    Some cases are not allowed:
    * streaming=True and train_dict=True: streaming is not supported with DatasetDict, because our DatasetDict
      implementation concatenates the individual datasets and uses their sizes for tracking which original dataset the samples are from.
      This is not possible with streaming datasets as they don't have a known size.
      (Note: streaming=True and eval_dict=True does not throw an error because the transformers Trainer already allows for
      dictionaries of evaluation datasets. In that case, the evaluation dataloader is created with just a normal IterableDataset multiple
      times instead of a ConcatDataset of IterableDatasets.)
    * loss_dict=True and (train_dict=False or eval_dict=False): if loss is a dict, then train_dataset and eval_dataset must be dicts too,
      otherwise the trainer doesn't know which loss to use.
    """
    context = nullcontext()
    if streaming:
        context = pytest.raises(
            ValueError,
            match=(
                "CrossEncoderTrainer does not support an IterableDataset for the `train_dataset`. "
                "Please convert the dataset to a `Dataset` or `DatasetDict` before passing it to the trainer."
            ),
        )
    elif loss_dict and not train_dict:
        context = pytest.raises(
            ValueError, match="If the provided `loss` is a dict, then the `train_dataset` must be a `DatasetDict`."
        )
    elif loss_dict and not eval_dict:
        context = pytest.raises(
            ValueError, match="If the provided `loss` is a dict, then the `eval_dataset` must be a `DatasetDict`."
        )
    elif streaming and train_dict:
        context = pytest.raises(
            ValueError,
            match="Sentence Transformers is not compatible with a DatasetDict containing an IterableDataset.",
        )

    model = reranker_bert_tiny_model
    original_model = deepcopy(model)
    train_dataset = stsb_dataset_dict["train"].select(range(10))
    eval_dataset = stsb_dataset_dict["validation"].select(range(10))
    loss = BinaryCrossEntropyLoss(model=model)

    if streaming:
        train_dataset = train_dataset.to_iterable_dataset()
        eval_dataset = eval_dataset.to_iterable_dataset()
    if train_dict:
        train_dataset = DatasetDict({"stsb-1": train_dataset, "stsb-2": train_dataset})
    if eval_dict:
        eval_dataset = DatasetDict({"stsb-1": eval_dataset, "stsb-2": eval_dataset})
    if loss_dict:
        loss = {
            "stsb-1": loss,
            "stsb-2": loss,
        }

    with tempfile.TemporaryDirectory() as temp_dir:
        args = CrossEncoderTrainingArguments(
            output_dir=str(temp_dir),
            max_steps=2,
            eval_steps=2,
            eval_strategy="steps",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
        )
        with context:
            trainer = CrossEncoderTrainer(
                model=model,
                args=args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                loss=loss,
            )
            trainer.train()

    if isinstance(context, nullcontext):
        original_scores = original_model.predict("The cat is on the mat.", convert_to_tensor=True)
        new_scores = model.predict("The cat is on the the mat.", convert_to_tensor=True)
        assert not torch.equal(original_scores, new_scores)


@pytest.mark.parametrize("train_dict", [False, True])
@pytest.mark.parametrize("eval_dict", [False, True])
@pytest.mark.parametrize(
    "prompts",
    [
        None,
        "Prompt: ",
        {"stsb-1": "Prompt 1: ", "stsb-2": "Prompt 2: "},
    ],
)
def test_trainer_prompts(
    reranker_bert_tiny_model: CrossEncoder,
    train_dict: bool,
    eval_dict: bool,
    prompts: dict[str, str] | str | None,
):
    """Test that prompts are correctly passed to loss functions during CrossEncoder training."""
    model = reranker_bert_tiny_model

    train_dataset_1 = Dataset.from_dict(
        {
            "sentence1": ["train 1 sentence 1a", "train 1 sentence 1b"],
            "sentence2": ["train 1 sentence 2a", "train 1 sentence 2b"],
            "score": [0.1, 0.9],
        }
    )
    train_dataset_2 = Dataset.from_dict(
        {
            "sentence1": ["train 2 sentence 1a", "train 2 sentence 1b"],
            "sentence2": ["train 2 sentence 2a", "train 2 sentence 2b"],
            "score": [0.2, 0.8],
        }
    )
    eval_dataset_1 = Dataset.from_dict(
        {
            "sentence1": ["eval 1 sentence 1a", "eval 1 sentence 1b"],
            "sentence2": ["eval 1 sentence 2a", "eval 1 sentence 2b"],
            "score": [0.3, 0.7],
        }
    )
    eval_dataset_2 = Dataset.from_dict(
        {
            "sentence1": ["eval 2 sentence 1a", "eval 2 sentence 1b"],
            "sentence2": ["eval 2 sentence 2a", "eval 2 sentence 2b"],
            "score": [0.4, 0.6],
        }
    )

    if train_dict:
        train_dataset = DatasetDict({"stsb-1": train_dataset_1, "stsb-2": train_dataset_2})
    else:
        train_dataset = train_dataset_1

    if eval_dict:
        eval_dataset = DatasetDict({"stsb-1": eval_dataset_1, "stsb-2": eval_dataset_2})
    else:
        eval_dataset = eval_dataset_1

    loss = BinaryCrossEntropyLoss(model=model)

    # Track the prompts passed to the loss
    tracked_prompts = []
    old_forward = loss.forward

    def forward_tracker(inputs, labels, prompt=None, task=None):
        tracked_prompts.append(prompt)
        return old_forward(inputs, labels, prompt=prompt, task=task)

    loss.forward = forward_tracker

    with tempfile.TemporaryDirectory() as temp_dir:
        args = CrossEncoderTrainingArguments(
            output_dir=str(temp_dir),
            prompts=prompts,
            max_steps=4 if train_dict else 2,
            eval_steps=4 if train_dict else 2,
            eval_strategy="steps",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            report_to=["none"],
        )
        trainer = CrossEncoderTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            loss=loss,
        )
        trainer.train()

    # Verify prompts are passed correctly to the loss
    if prompts is None:
        assert all(p is None for p in tracked_prompts)
    elif prompts == "Prompt: ":
        assert all(p == "Prompt: " for p in tracked_prompts)
    elif prompts == {"stsb-1": "Prompt 1: ", "stsb-2": "Prompt 2: "}:
        if train_dict or eval_dict:
            # Per-dataset prompts resolve when dataset_name is present, which happens
            # for DatasetDict datasets (either train or eval)
            assert any(p == "Prompt 1: " for p in tracked_prompts)
            assert any(p == "Prompt 2: " for p in tracked_prompts)
        else:
            # Per-dataset prompts with plain datasets: no dataset_name matches, so no prompt
            assert all(p is None for p in tracked_prompts)


def test_trainer_prompts_per_column_rejected(reranker_bert_tiny_model: CrossEncoder):
    """Test that per-column prompts are rejected for CrossEncoder."""
    with pytest.raises(ValueError, match="CrossEncoder prompts cannot be per-column"):
        CrossEncoderDataCollator(
            preprocess_fn=reranker_bert_tiny_model.preprocess,
            prompts={"stsb-1": {"sentence1": "Prompt 1: ", "sentence2": "Prompt 2: "}},
        )


def test_trainer_router_mapping_per_column_rejected(reranker_bert_tiny_model: CrossEncoder):
    """Test that per-column router_mapping is rejected for CrossEncoder."""
    with pytest.raises(ValueError, match="CrossEncoder router_mapping cannot be per-column"):
        CrossEncoderDataCollator(
            preprocess_fn=reranker_bert_tiny_model.preprocess,
            router_mapping={"stsb-1": {"sentence1": "rerank", "sentence2": "rerank"}},
        )


@pytest.mark.parametrize(("num_labels", "labels"), [(1, [1.0, 0.0, 1.0, 0.0]), (3, [2, 0, 1, 2])])
def test_trainer_tensor_formatted_labels(tmp_path: Path, num_labels: int, labels: list) -> None:
    """The default losses train on a dataset with tensor labels, e.g. after with_format("torch")."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "sunny": 4, "today": 5}
    model_path = tmp_path / "model"
    BertForSequenceClassification(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_labels=num_labels,
        )
    ).save_pretrained(model_path)
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=16
    ).save_pretrained(model_path)
    model = CrossEncoder(str(model_path))

    dataset = Dataset.from_dict(
        {
            "query": ["hello", "world", "sunny", "today"],
            "document": ["hello world", "sunny today", "world", "hello sunny"],
            "label": labels,
        }
    ).with_format("torch", columns=["label"], output_all_columns=True)
    trainer = CrossEncoderTrainer(
        model=model,
        train_dataset=dataset,
        args=CrossEncoderTrainingArguments(
            output_dir=str(tmp_path / "output"),
            max_steps=1,
            per_device_train_batch_size=4,
            learning_rate=0.01,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
        ),
    )
    weights = next(model.parameters())
    before = weights.detach().clone()

    result = trainer.train()

    assert result.global_step == 1
    assert not torch.equal(weights, before)
    assert torch.isfinite(weights).all()


@pytest.mark.parametrize("evaluator_type", ["correlation", "float"])
def test_fit_saves_best_model_and_calls_callback_after_each_epoch(
    evaluator_type: str, reranker_bert_tiny_model: CrossEncoder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CrossEncoder.fit() evaluates after each epoch, saves the best model to `output_path` and calls `callback`."""

    class FloatEvaluator(BaseEvaluator):
        # Returns a single score and keeps the default `primary_metric=None`
        def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> float:
            return float(epoch)

    monkeypatch.chdir(tmp_path)
    model = reranker_bert_tiny_model
    examples = [InputExample(texts=[f"query {idx}", f"passage {idx}"], label=float(idx % 2)) for idx in range(8)]
    if evaluator_type == "correlation":
        evaluator = CrossEncoderCorrelationEvaluator.from_input_examples(examples, name="dev")
    else:
        evaluator = FloatEvaluator()
    output_path = tmp_path / "output"
    callback_epochs = []
    model.fit(
        train_dataloader=DataLoader(examples, batch_size=4),
        evaluator=evaluator,
        epochs=2,
        warmup_steps=0,
        output_path=str(output_path),
        callback=lambda score, epoch, steps: callback_epochs.append(epoch),
        show_progress_bar=False,
    )

    assert callback_epochs == [1.0, 2.0]
    assert (output_path / "modules.json").exists()


@pytest.mark.parametrize("dict_scores", [False, True], ids=["float", "dict"])
def test_old_fit_callback_receives_primary_score(
    reranker_bert_tiny_model: CrossEncoder, tmp_path: Path, dict_scores: bool
) -> None:
    class ScoreEvaluator(BaseEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.primary_metric = "score" if dict_scores else None

        def __call__(self, model, output_path=None, epoch=-1, steps=-1):
            return {"other": 100.0, "score": float(steps)} if dict_scores else float(steps)

    model = reranker_bert_tiny_model
    callback_results = []

    def callback(score: float, epoch: int, steps: int) -> None:
        callback_results.append((f"{score:.1f}", epoch, steps))

    output_path = tmp_path / "output"
    model.old_fit(
        DataLoader([InputExample(texts=["a", "b"], label=1.0)] * 2, batch_size=1),
        evaluator=ScoreEvaluator(),
        epochs=1,
        evaluation_steps=1,
        warmup_steps=0,
        output_path=str(output_path),
        callback=callback,
        show_progress_bar=False,
    )

    assert callback_results == [("1.0", 0, 1), ("2.0", 0, 2), ("-1.0", 0, -1)]
    assert model.best_score == 2.0
    assert (output_path / "modules.json").exists()


@pytest.mark.parametrize("model_fixture", ["reranker_bert_tiny_model", "multiclass_bert_tiny_model"])
def test_fit_with_loss_fct(
    model_fixture: str, request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CrossEncoder.fit() trains with a plain torch loss passed as `loss_fct`."""
    monkeypatch.chdir(tmp_path)
    model = request.getfixturevalue(model_fixture)
    weights = model.model.classifier.weight
    before = weights.detach().clone()
    loss_fct = torch.nn.MSELoss() if model.num_labels == 1 else torch.nn.CrossEntropyLoss()
    examples = [
        InputExample(texts=[f"query {idx}", f"passage {idx}"], label=idx % max(model.num_labels, 2))
        for idx in range(8)
    ]
    model.fit(
        train_dataloader=DataLoader(examples, batch_size=4),
        loss_fct=loss_fct,
        epochs=1,
        warmup_steps=0,
        show_progress_bar=False,
    )

    assert not torch.equal(weights, before)
    assert torch.isfinite(weights).all()


def test_fit_with_custom_batch_sampler(
    reranker_bert_tiny_model: CrossEncoder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CrossEncoder.fit() accepts a DataLoader built with `batch_sampler=...` and warns that it is not used."""
    model = reranker_bert_tiny_model
    monkeypatch.chdir(tmp_path)

    def check_batch_size(trainer, **kwargs):
        assert trainer.args.per_device_train_batch_size == 4

    monkeypatch.setattr(CrossEncoderTrainer, "train", check_batch_size)

    examples = [InputExample(texts=[f"query {idx}", f"passage {idx}"], label=float(idx % 2)) for idx in range(8)]
    batch_sampler = BatchSampler(SequentialSampler(examples), batch_size=4, drop_last=False)
    model.fit(
        train_dataloader=DataLoader(examples, batch_sampler=batch_sampler),
        epochs=1,
        show_progress_bar=False,
    )
    assert "uses a custom `batch_sampler`, whose batch grouping `fit()` does not preserve" in caplog.text


def _train_cross_encoder_ddp(rank: int, tmp_path: Path, model: CrossEncoder, ddp_kwargs: dict) -> None:
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=(tmp_path / "store").as_uri(), timeout=timedelta(seconds=60)
    )
    try:
        model = deepcopy(model)
        initial = parameters_to_vector(model.parameters()).detach()
        # Opposite labels ensure that unsynchronized workers update the model differently.
        dataset = Dataset.from_dict({"query": ["query"] * 32, "answer": ["answer"] * 32, "label": [float(rank)] * 32})
        args = CrossEncoderTrainingArguments(
            output_dir=str(tmp_path),
            use_cpu=True,
            max_steps=2,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
            **ddp_kwargs,
        )
        CrossEncoderTrainer(model=model, args=args, train_dataset=dataset).train()

        weights = parameters_to_vector(model.parameters()).detach()
        gathered = [torch.empty_like(weights) for _ in range(2)]
        dist.all_gather(gathered, weights)
        assert not torch.equal(initial, weights)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize("ddp_kwargs", [{}, {"ddp_static_graph": True}], ids=["default", "static_graph"])
def test_cross_encoder_ddp_synchronizes_weights(
    tmp_path: Path, reranker_bert_tiny_model: CrossEncoder, ddp_kwargs: dict
) -> None:
    if "ddp_static_graph" in ddp_kwargs and not hasattr(CrossEncoderTrainingArguments, "ddp_static_graph"):
        pytest.skip("This version of Transformers does not support ddp_static_graph")
    mp.spawn(_train_cross_encoder_ddp, args=(tmp_path, reranker_bert_tiny_model.cpu(), ddp_kwargs), nprocs=2)
