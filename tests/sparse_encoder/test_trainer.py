from __future__ import annotations

import gc
import tempfile
import weakref
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path

import pytest
import torch
from transformers import TrainerState

from sentence_transformers import SparseEncoder, SparseEncoderTrainer, SparseEncoderTrainingArguments
from sentence_transformers.sparse_encoder.callbacks.splade_callbacks import (
    SchedulerType,
    SpladeRegularizerWeightSchedulerCallback,
)
from sentence_transformers.sparse_encoder.losses import (
    CachedSpladeLoss,
    SparseMultipleNegativesRankingLoss,
    SpladeLoss,
)
from sentence_transformers.util import is_datasets_available, is_training_available

if is_datasets_available():
    from datasets import Dataset, DatasetDict, IterableDatasetDict

if not is_training_available():
    pytest.skip(
        reason='Sentence Transformers was not installed with the `["train"]` extra.',
        allow_module_level=True,
    )


@pytest.fixture
def dummy_train_eval_datasets_for_trainer() -> tuple[Dataset, Dataset]:
    # Create minimal datasets for trainer tests
    train_data = {
        "sentence1": [f"train_s1_{i}" for i in range(20)],
        "sentence2": [f"train_s2_{i}" for i in range(20)],
        "score": [float(i % 2) for i in range(20)],
    }
    eval_data = {
        "sentence1": [f"eval_s1_{i}" for i in range(10)],
        "sentence2": [f"eval_s2_{i}" for i in range(10)],
        "score": [float(i % 2) for i in range(10)],
    }
    train_dataset = Dataset.from_dict(train_data)
    eval_dataset = Dataset.from_dict(eval_data)
    return train_dataset, eval_dataset


def test_model_card_reuse(splade_bert_tiny_model: SparseEncoder):
    model = splade_bert_tiny_model

    initial_card_text = model._model_card_text

    SparseEncoderTrainer(
        model=model,
        loss=SpladeLoss(
            model=model,
            loss=SparseMultipleNegativesRankingLoss(model=model),
            document_regularizer_weight=3e-5,
            query_regularizer_weight=5e-5,
        ),
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_folder:
        model_path = Path(tmp_folder) / "sparse_model_local"
        model.save_pretrained(str(model_path))

        with open(model_path / "README.md", encoding="utf8") as f:
            trained_model_card_text = f.read()

        if initial_card_text:
            assert trained_model_card_text != initial_card_text
        else:
            assert trained_model_card_text is not None  # Should have created one


@pytest.mark.parametrize("streaming", [False, True])
def test_trainer(
    splade_bert_tiny_model: SparseEncoder,
    dummy_train_eval_datasets_for_trainer: tuple[Dataset, Dataset],
    streaming: bool,
) -> None:
    model = splade_bert_tiny_model
    train_dataset, eval_dataset = dummy_train_eval_datasets_for_trainer

    context = nullcontext()
    if streaming:
        train_dataset = train_dataset.to_iterable_dataset()
        eval_dataset = eval_dataset.to_iterable_dataset()

    original_model_params = [p.clone() for p in model.parameters()]

    loss = SpladeLoss(
        model=model,
        loss=SparseMultipleNegativesRankingLoss(model=model),
        document_regularizer_weight=3e-5,
        query_regularizer_weight=5e-5,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        args = SparseEncoderTrainingArguments(
            output_dir=str(temp_dir),
            max_steps=2,
            eval_strategy="steps",  # Changed from eval_steps to eval_strategy
            eval_steps=2,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            logging_steps=1,
            remove_unused_columns=False,  # Important for custom dict datasets
            report_to=["none"],
        )
        with context:  # context is nullcontext unless streaming causes issues not caught here
            trainer = SparseEncoderTrainer(
                model=model,
                args=args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                loss=loss,
            )
            trainer.train()

    if isinstance(context, nullcontext):
        # Check if model parameters have changed after training
        model_changed = False
        for p_orig, p_new in zip(original_model_params, model.parameters()):
            if not torch.equal(p_orig, p_new):
                model_changed = True
                break
        assert model_changed, "Model parameters should have changed after training."

        # Simple check to ensure prediction works after training
        try:
            model.encode(["Test sentence after training."])
        except Exception as e:
            pytest.fail(f"Encoding failed after training: {e}")


@pytest.mark.slow
@pytest.mark.parametrize("train_dict", [False, True])
@pytest.mark.parametrize("eval_dict", [False, True])
@pytest.mark.parametrize("loss_dict", [False, True])
@pytest.mark.parametrize("add_transform", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "prompts",
    [
        None,  # No prompt
        "Prompt: ",  # Single prompt to all columns and all datasets
        {"stsb-1": "Prompt 1: ", "stsb-2": "Prompt 2: "},  # Different prompts for different datasets
        {"sentence1": "Prompt 1: ", "sentence2": "Prompt 2: "},  # Different prompts for different columns
        {
            "stsb-1": {"sentence1": "Prompt 1: ", "sentence2": "Prompt 2: "},
            "stsb-2": {"sentence1": "Prompt 3: ", "sentence2": "Prompt 4: "},
        },  # Different prompts for different datasets and columns
    ],
)
def test_trainer_prompts(
    splade_bert_tiny_model: SparseEncoder,
    train_dict: bool,
    eval_dict: bool,
    loss_dict: bool,
    add_transform: bool,
    streaming: bool,
    prompts: dict[str, dict[str, str]] | dict[str, str] | str | None,
):
    if loss_dict and (not train_dict or not eval_dict):
        pytest.skip(
            "Skipping test because loss_dict=True requires train_dict=True and eval_dict=True; already tested via test_trainer."
        )

    model = splade_bert_tiny_model

    train_dataset_1 = Dataset.from_dict(
        {
            "sentence1": ["train 1 sentence 1a", "train 1 sentence 1b"],
            "sentence2": ["train 1 sentence 2a", "train 1 sentence 2b"],
        }
    )
    train_dataset_2 = Dataset.from_dict(
        {
            "sentence1": ["train 2 sentence 1a", "train 2 sentence 1b"],
            "sentence2": ["train 2 sentence 2a", "train 2 sentence 2b"],
        }
    )
    eval_dataset_1 = Dataset.from_dict(
        {
            "sentence1": ["eval 1 sentence 1a", "eval 1 sentence 1b"],
            "sentence2": ["eval 1 sentence 2a", "eval 1 sentence 2b"],
        }
    )
    eval_dataset_2 = Dataset.from_dict(
        {
            "sentence1": ["eval 2 sentence 1a", "eval 2 sentence 1b"],
            "sentence2": ["eval 2 sentence 2a", "eval 2 sentence 2b"],
        }
    )

    loss = SpladeLoss(
        model=model,
        loss=SparseMultipleNegativesRankingLoss(model=model),
        document_regularizer_weight=3e-5,
        query_regularizer_weight=5e-5,
    )

    tracked_texts = []
    old_preprocess = model.preprocess

    def preprocess_tracker(texts, prompt=None, **kwargs):
        if prompt:
            tracked_texts.extend([prompt + text for text in texts])
        else:
            tracked_texts.extend(texts)
        return old_preprocess(texts, prompt=prompt, **kwargs)

    model.preprocess = preprocess_tracker

    if train_dict:
        if streaming:
            train_dataset = IterableDatasetDict({"stsb-1": train_dataset_1, "stsb-2": train_dataset_2})
        else:
            train_dataset = DatasetDict({"stsb-1": train_dataset_1, "stsb-2": train_dataset_2})
    else:
        if streaming:
            train_dataset = train_dataset_1.to_iterable_dataset()
        else:
            train_dataset = train_dataset_1

    if eval_dict:
        if streaming:
            eval_dataset = IterableDatasetDict({"stsb-1": eval_dataset_1, "stsb-2": eval_dataset_2})
        else:
            eval_dataset = DatasetDict({"stsb-1": eval_dataset_1, "stsb-2": eval_dataset_2})
    else:
        if streaming:
            eval_dataset = eval_dataset_1.to_iterable_dataset()
        else:
            eval_dataset = eval_dataset_1

    def upper_transform(batch):
        for column_name, column in batch.items():
            batch[column_name] = [text.upper() for text in column]
        return batch

    if add_transform:
        if streaming:
            if train_dict:
                train_dataset = IterableDatasetDict(
                    {
                        dataset_name: dataset.map(upper_transform, batched=True, features=dataset.features)
                        for dataset_name, dataset in train_dataset.items()
                    }
                )
            else:
                train_dataset = train_dataset.map(upper_transform, batched=True, features=train_dataset.features)
            if eval_dict:
                eval_dataset = IterableDatasetDict(
                    {
                        dataset_name: dataset.map(upper_transform, batched=True, features=dataset.features)
                        for dataset_name, dataset in eval_dataset.items()
                    }
                )
            else:
                eval_dataset = eval_dataset.map(upper_transform, batched=True, features=eval_dataset.features)
        else:
            train_dataset.set_transform(upper_transform)
            eval_dataset.set_transform(upper_transform)

    if loss_dict:
        loss = {
            "stsb-1": loss,
            "stsb-2": loss,
        }

    # Variables to more easily track the expected outputs. Uppercased if add_transform is True as we expect
    # the transform to be applied to the data.
    all_train_1_1 = {s.upper() if add_transform else s for s in train_dataset_1["sentence1"]}
    all_train_1_2 = {s.upper() if add_transform else s for s in train_dataset_1["sentence2"]}
    all_train_2_1 = {s.upper() if add_transform else s for s in train_dataset_2["sentence1"]}
    all_train_2_2 = {s.upper() if add_transform else s for s in train_dataset_2["sentence2"]}
    all_eval_1_1 = {s.upper() if add_transform else s for s in eval_dataset_1["sentence1"]}
    all_eval_1_2 = {s.upper() if add_transform else s for s in eval_dataset_1["sentence2"]}
    all_eval_2_1 = {s.upper() if add_transform else s for s in eval_dataset_2["sentence1"]}
    all_eval_2_2 = {s.upper() if add_transform else s for s in eval_dataset_2["sentence2"]}
    all_train_1 = all_train_1_1 | all_train_1_2
    all_train_2 = all_train_2_1 | all_train_2_2
    all_eval_1 = all_eval_1_1 | all_eval_1_2
    all_eval_2 = all_eval_2_1 | all_eval_2_2
    all_train = all_train_1 | all_train_2
    all_eval = all_eval_1 | all_eval_2

    if prompts == {
        "stsb-1": {"sentence1": "Prompt 1: ", "sentence2": "Prompt 2: "},
        "stsb-2": {"sentence1": "Prompt 3: ", "sentence2": "Prompt 4: "},
    } and (train_dict, eval_dict) != (True, True):
        context = pytest.raises(
            ValueError,
            match="The prompts provided to the trainer are a nested dictionary. In this setting, the first "
            "level of the dictionary should map to dataset names and the second level to column names. "
            "However, as the provided dataset is a not a DatasetDict, no dataset names can be inferred. "
            "The keys to the provided prompts dictionary are .*",
        )
    else:
        context = nullcontext()

    with tempfile.TemporaryDirectory() as temp_dir:
        args = SparseEncoderTrainingArguments(
            output_dir=str(temp_dir),
            prompts=prompts,
            max_steps=4 if train_dict else 2,
            eval_steps=4 if train_dict else 2,
            eval_strategy="steps",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            report_to=["none"],
        )
        trainer = SparseEncoderTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            loss=loss,
        )

        tracked_texts.clear()

        datacollator_keys = set()
        old_compute_loss = trainer.compute_loss

        def compute_loss_tracker(model, inputs, **kwargs):
            datacollator_keys.update(set(inputs.keys()))
            return old_compute_loss(model, inputs, **kwargs)

        trainer.compute_loss = compute_loss_tracker
        with context:
            trainer.train()

        if not isinstance(context, nullcontext):
            return

    # prompt_length keys may appear in the batch when prompts are provided (Transformer.preprocess always
    # computes them), but SpladePooling simply ignores them. Only Pooling uses them when include_prompt=False.

    # We only need the dataset_name if the loss requires it, or the prompts are a nested dictionary
    if (train_dict or eval_dict) and (loss_dict or (isinstance(prompts, dict))):
        assert "dataset_name" in datacollator_keys
    else:
        assert "dataset_name" not in datacollator_keys

    if prompts is None:
        if (train_dict, eval_dict) == (False, False):
            expected = all_train_1 | all_eval_1
        elif (train_dict, eval_dict) == (True, False):
            expected = all_train | all_eval_1
        elif (train_dict, eval_dict) == (False, True):
            expected = all_train_1 | all_eval
        elif (train_dict, eval_dict) == (True, True):
            expected = all_train | all_eval

    elif prompts == "Prompt: ":
        if (train_dict, eval_dict) == (False, False):
            expected = {prompts + sample for sample in all_train_1} | {prompts + sample for sample in all_eval_1}
        elif (train_dict, eval_dict) == (True, False):
            expected = {prompts + sample for sample in all_train} | {prompts + sample for sample in all_eval_1}
        elif (train_dict, eval_dict) == (False, True):
            expected = {prompts + sample for sample in all_train_1} | {prompts + sample for sample in all_eval}
        elif (train_dict, eval_dict) == (True, True):
            expected = {prompts + sample for sample in all_train} | {prompts + sample for sample in all_eval}

    elif prompts == {"stsb-1": "Prompt 1: ", "stsb-2": "Prompt 2: "}:
        # If we don't have dataset dictionaries, the prompts will be seen as column names
        if (train_dict, eval_dict) == (False, False):
            expected = all_train_1 | all_eval_1
        elif (train_dict, eval_dict) == (True, False):
            expected = (
                {prompts["stsb-1"] + sample for sample in all_train_1}
                | {prompts["stsb-2"] + sample for sample in all_train_2}
                | all_eval_1
            )
        elif (train_dict, eval_dict) == (False, True):
            expected = (
                all_train_1
                | {prompts["stsb-1"] + sample for sample in all_eval_1}
                | {prompts["stsb-2"] + sample for sample in all_eval_2}
            )
        elif (train_dict, eval_dict) == (True, True):
            expected = (
                {prompts["stsb-1"] + sample for sample in all_train_1}
                | {prompts["stsb-2"] + sample for sample in all_train_2}
                | {prompts["stsb-1"] + sample for sample in all_eval_1}
                | {prompts["stsb-2"] + sample for sample in all_eval_2}
            )

    elif prompts == {"sentence1": "Prompt 1: ", "sentence2": "Prompt 2: "}:
        if (train_dict, eval_dict) == (False, False):
            expected = (
                {prompts["sentence1"] + sample for sample in all_train_1_1}
                | {prompts["sentence2"] + sample for sample in all_train_1_2}
                | {prompts["sentence1"] + sample for sample in all_eval_1_1}
                | {prompts["sentence2"] + sample for sample in all_eval_1_2}
            )
        elif (train_dict, eval_dict) == (True, False):
            expected = (
                {prompts["sentence1"] + sample for sample in all_train_1_1}
                | {prompts["sentence2"] + sample for sample in all_train_1_2}
                | {prompts["sentence1"] + sample for sample in all_train_2_1}
                | {prompts["sentence2"] + sample for sample in all_train_2_2}
                | {prompts["sentence1"] + sample for sample in all_eval_1_1}
                | {prompts["sentence2"] + sample for sample in all_eval_1_2}
            )
        elif (train_dict, eval_dict) == (False, True):
            expected = (
                {prompts["sentence1"] + sample for sample in all_train_1_1}
                | {prompts["sentence2"] + sample for sample in all_train_1_2}
                | {prompts["sentence1"] + sample for sample in all_eval_1_1}
                | {prompts["sentence2"] + sample for sample in all_eval_1_2}
                | {prompts["sentence1"] + sample for sample in all_eval_2_1}
                | {prompts["sentence2"] + sample for sample in all_eval_2_2}
            )
        elif (train_dict, eval_dict) == (True, True):
            expected = (
                {prompts["sentence1"] + sample for sample in all_train_1_1}
                | {prompts["sentence2"] + sample for sample in all_train_1_2}
                | {prompts["sentence1"] + sample for sample in all_train_2_1}
                | {prompts["sentence2"] + sample for sample in all_train_2_2}
                | {prompts["sentence1"] + sample for sample in all_eval_1_1}
                | {prompts["sentence2"] + sample for sample in all_eval_1_2}
                | {prompts["sentence1"] + sample for sample in all_eval_2_1}
                | {prompts["sentence2"] + sample for sample in all_eval_2_2}
            )

    elif prompts == {
        "stsb-1": {"sentence1": "Prompt 1: ", "sentence2": "Prompt 2: "},
        "stsb-2": {"sentence1": "Prompt 3: ", "sentence2": "Prompt 4: "},
    }:
        # All other cases are tested above with the ValueError context
        if (train_dict, eval_dict) == (True, True):
            expected = (
                {prompts["stsb-1"]["sentence1"] + sample for sample in all_train_1_1}
                | {prompts["stsb-1"]["sentence2"] + sample for sample in all_train_1_2}
                | {prompts["stsb-2"]["sentence1"] + sample for sample in all_train_2_1}
                | {prompts["stsb-2"]["sentence2"] + sample for sample in all_train_2_2}
                | {prompts["stsb-1"]["sentence1"] + sample for sample in all_eval_1_1}
                | {prompts["stsb-1"]["sentence2"] + sample for sample in all_eval_1_2}
                | {prompts["stsb-2"]["sentence1"] + sample for sample in all_eval_2_1}
                | {prompts["stsb-2"]["sentence2"] + sample for sample in all_eval_2_2}
            )

    assert set(tracked_texts) == expected


def test_trainer_schedules_every_splade_loss(splade_bert_tiny_model: SparseEncoder, tmp_path: Path) -> None:
    model = splade_bert_tiny_model
    loss = {
        name: SpladeLoss(
            model=model,
            loss=SparseMultipleNegativesRankingLoss(model=model),
            document_regularizer_weight=3e-5,
            query_regularizer_weight=5e-5,
        )
        for name in ("first", "second")
    }
    dataset = Dataset.from_dict({"anchor": ["a", "b"], "positive": ["c", "d"]})
    trainer = SparseEncoderTrainer(
        model=model,
        args=SparseEncoderTrainingArguments(output_dir=str(tmp_path), report_to="none"),
        train_dataset=DatasetDict({"first": dataset, "second": dataset}),
        loss=loss,
    )
    schedulers = [
        callback
        for callback in trainer.callback_handler.callbacks
        if isinstance(callback, SpladeRegularizerWeightSchedulerCallback)
    ]

    state = TrainerState(max_steps=6, global_step=1)
    for scheduler in schedulers:
        scheduler.on_train_begin(trainer.args, state, trainer.control)
        scheduler.on_step_begin(trainer.args, state, trainer.control)
    for splade_loss in loss.values():
        assert splade_loss.document_regularizer_weight == pytest.approx(3e-5 / 4)
        assert splade_loss.query_regularizer_weight == pytest.approx(5e-5 / 4)


@pytest.mark.parametrize("loss_type", [SpladeLoss, CachedSpladeLoss])
def test_splade_evaluation_uses_final_regularizer_weights(splade_bert_tiny_model, tmp_path, loss_type):
    model = splade_bert_tiny_model
    loss = loss_type(
        model=model,
        loss=SparseMultipleNegativesRankingLoss(model=model),
        document_regularizer_weight=0.1,
        query_regularizer_weight=0.1,
    )
    dataset = Dataset.from_dict({"anchor": ["cat", "dog"], "positive": ["kitten", "puppy"]})
    trainer = SparseEncoderTrainer(
        model=model,
        args=SparseEncoderTrainingArguments(output_dir=str(tmp_path), report_to="none", use_cpu=True),
        train_dataset=dataset,
        eval_dataset=dataset,
        loss=loss,
    )
    final_loss = trainer.evaluate()["eval_loss"]
    scheduler = next(
        callback
        for callback in trainer.callback_handler.callbacks
        if isinstance(callback, SpladeRegularizerWeightSchedulerCallback)
    )
    state = TrainerState(max_steps=9, global_step=1)
    scheduler.on_train_begin(trainer.args, state, trainer.control)
    scheduler.on_step_begin(trainer.args, state, trainer.control)
    warmup_weight = 0.1 / 9

    assert trainer.evaluate()["eval_loss"] == pytest.approx(final_loss)
    assert loss.document_regularizer_weight == pytest.approx(warmup_weight)
    assert loss.query_regularizer_weight == pytest.approx(warmup_weight)


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("loss_type", [SpladeLoss, CachedSpladeLoss])
def test_model_init_replaces_splade_schedulers(splade_bert_tiny_model, tmp_path, as_dict, loss_type):
    document_weight = 3e-5

    def loss_init(model, factor=1):
        return loss_type(
            model,
            SparseMultipleNegativesRankingLoss(model),
            document_regularizer_weight=document_weight * factor,
        )

    trainer = SparseEncoderTrainer(
        model_init=lambda: deepcopy(splade_bert_tiny_model),
        loss={"first": loss_init, "second": partial(loss_init, factor=2)} if as_dict else loss_init,
        args=SparseEncoderTrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
    )
    trainer.callback_handler.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=1e-3)
    other_callbacks = [
        callback
        for callback in trainer.callback_handler.callbacks
        if not isinstance(callback, SpladeRegularizerWeightSchedulerCallback)
    ]
    previous_losses, previous_models = [], []
    for _ in range(3):
        current_losses = trainer.loss if as_dict else {None: trainer.loss}
        previous_losses.extend(weakref.ref(loss) for loss in current_losses.values())
        previous_models.append(weakref.ref(next(iter(current_losses.values())).model))
        for name, loss in current_losses.items():
            for callback in trainer.callback_handler.callbacks:
                if isinstance(callback, SpladeRegularizerWeightSchedulerCallback) and callback.loss is loss:
                    callback.scheduler_type = SchedulerType.LINEAR
                    callback.warmup_ratio = 0.75 if name == "second" else 0.5
        del current_losses, loss, callback

        document_weight *= 2
        model = trainer.call_model_init()
        current_losses = trainer.loss if as_dict else {None: trainer.loss}
        schedulers = [
            callback
            for callback in trainer.callback_handler.callbacks
            if isinstance(callback, SpladeRegularizerWeightSchedulerCallback)
        ]
        assert len(schedulers) == len(current_losses)
        assert [
            callback for callback in trainer.callback_handler.callbacks if callback not in schedulers
        ] == other_callbacks
        state = TrainerState(max_steps=8)
        trainer.callback_handler.on_train_begin(trainer.args, state, trainer.control)
        for loss in current_losses.values():
            assert loss.document_regularizer_weight == 0
        state.global_step = 2
        trainer.callback_handler.on_step_begin(trainer.args, state, trainer.control)
        for name, loss in current_losses.items():
            scheduler = next(callback for callback in schedulers if callback.loss is loss)
            assert loss.model is model
            assert scheduler.scheduler_type == SchedulerType.LINEAR
            assert scheduler.warmup_ratio == (0.75 if name == "second" else 0.5)
            target = document_weight * (2 if name == "second" else 1)
            scale = state.global_step / (state.max_steps * scheduler.warmup_ratio)
            assert loss.document_regularizer_weight == pytest.approx(target * scale)
        del current_losses, loss, schedulers, scheduler

    gc.collect()
    assert all(reference() is None for reference in previous_losses)
    assert all(reference() is None for reference in previous_models[1:])


@pytest.mark.parametrize("loss_kind", ["factory", "dict", "default"])
def test_model_init_with_custom_splade_scheduler(splade_bert_tiny_model, tmp_path, loss_kind):
    class CustomScheduler(SpladeRegularizerWeightSchedulerCallback):
        pass

    def loss_init(model):
        return SpladeLoss(model, SparseMultipleNegativesRankingLoss(model), document_regularizer_weight=3e-5)

    loss = {"first": loss_init, "second": loss_init} if loss_kind == "dict" else loss_init
    trainer = SparseEncoderTrainer(
        model_init=lambda: deepcopy(splade_bert_tiny_model),
        loss=None if loss_kind == "default" else loss,
        args=SparseEncoderTrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
    )
    loss = trainer.loss["second"] if loss_kind == "dict" else trainer.loss
    scheduler = next(
        callback
        for callback in trainer.callback_handler.callbacks
        if isinstance(callback, SpladeRegularizerWeightSchedulerCallback) and callback.loss is loss
    )
    trainer.remove_callback(scheduler)
    custom_scheduler = CustomScheduler(loss)
    trainer.add_callback(custom_scheduler)
    previous_callbacks = trainer.callback_handler.callbacks.copy()

    if loss_kind == "default":
        model = trainer.call_model_init()
        assert custom_scheduler.loss is trainer.loss
        assert custom_scheduler.loss.model is model
    else:
        with pytest.raises(ValueError, match="CustomScheduler.*not supported with `model_init` and loss factories"):
            trainer.call_model_init()
        assert loss.model is trainer.model
    assert trainer.callback_handler.callbacks == previous_callbacks


@pytest.mark.parametrize("during_training", [False, True])
def test_trainer_logs_eval_loss_components_under_the_metric_key_prefix(
    splade_bert_tiny_model: SparseEncoder, tmp_path: Path, during_training: bool
) -> None:
    model = splade_bert_tiny_model
    loss = SpladeLoss(
        model=model,
        loss=SparseMultipleNegativesRankingLoss(model=model),
        document_regularizer_weight=3e-5,
        query_regularizer_weight=5e-5,
    )
    datasets = {
        name: Dataset.from_dict(
            {
                "anchor": [f"{name} question {i}" for i in range(4)],
                "positive": [f"{name} answer {i} with some words" for i in range(4)],
            }
        )
        for name in ("a", "b")
    }
    trainer = SparseEncoderTrainer(
        model=model,
        args=SparseEncoderTrainingArguments(
            output_dir=str(tmp_path),
            max_steps=2,
            eval_strategy="steps",
            eval_steps=1,
            logging_steps=1,
            save_strategy="no",
            per_device_eval_batch_size=2,
            report_to="none",
        ),
        train_dataset=datasets["a"],
        eval_dataset=DatasetDict(datasets),
        loss=loss,
    )
    if during_training:
        trainer.train()
    else:
        trainer.evaluate()
    trainer.evaluate(datasets["a"], metric_key_prefix="test")
    trainer.evaluate(datasets["a"])

    components = ("base_loss", "document_regularizer_loss", "query_regularizer_loss")
    for prefix in ("eval_a", "eval_b", "test", "eval"):
        matching_logs = [logs for logs in trainer.state.log_history if f"{prefix}_loss" in logs]
        assert matching_logs
        for logs in matching_logs:
            assert sum(logs[f"{prefix}_{name}"] for name in components) == pytest.approx(
                logs[f"{prefix}_loss"], abs=1e-3
            )


def test_trainer_learning_rate_mapping_for_inference_free_splade_query_route(
    inference_free_splade_bert_tiny_model: SparseEncoder, tmp_path: Path
) -> None:
    model = inference_free_splade_bert_tiny_model
    query_weight = model[0].sub_modules["query"][0].weight
    train_dataset = Dataset.from_dict({"query": ["a query"], "answer": ["an answer"]})
    trainer = SparseEncoderTrainer(
        model=model,
        args=SparseEncoderTrainingArguments(
            output_dir=str(tmp_path),
            learning_rate=2e-5,
            learning_rate_mapping={r"sub_modules\.query\.": 1e-3},
            router_mapping={"query": "query", "answer": "document"},
            report_to="none",
        ),
        train_dataset=train_dataset,
        loss=SpladeLoss(
            model,
            SparseMultipleNegativesRankingLoss(model),
            query_regularizer_weight=0,
            document_regularizer_weight=3e-4,
        ),
    )

    optimizer = trainer.create_optimizer()

    query_groups = [group for group in optimizer.param_groups if group["lr"] == 1e-3]
    assert len(query_groups) == 1
    assert [id(p) for p in query_groups[0]["params"]] == [id(query_weight)]
    other_params = [p for group in optimizer.param_groups if group["lr"] != 1e-3 for p in group["params"]]
    assert all(p is not query_weight for p in other_params)
