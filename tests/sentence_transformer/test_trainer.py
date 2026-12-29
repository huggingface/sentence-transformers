from __future__ import annotations

import os
import re
import runpy
import tempfile
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenizers.processors import TemplateProcessing
from torch.utils.data import BatchSampler, ConcatDataset, DataLoader, SequentialSampler
from transformers.trainer_utils import EvalLoopOutput

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.base.evaluation import BaseEvaluator
from sentence_transformers.base.sampler import (
    BatchSamplers,
    DefaultBatchSampler,
    GroupByLabelBatchSampler,
    MultiDatasetBatchSamplers,
    NoDuplicatesBatchSampler,
    ProportionalBatchSampler,
    RoundRobinBatchSampler,
    SubsetRandomSampler,
)
from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator
from sentence_transformers.sentence_transformer.losses import (
    BatchAllTripletLoss,
    BatchHardSoftMarginTripletLoss,
    BatchHardTripletLoss,
    BatchSemiHardTripletLoss,
    CachedMultipleNegativesRankingLoss,
    CosineSimilarityLoss,
    MultipleNegativesRankingLoss,
    SoftmaxLoss,
)
from sentence_transformers.sentence_transformer.readers import InputExample
from sentence_transformers.sentence_transformer.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.util import is_datasets_available, is_training_available

if is_datasets_available():
    from datasets import Dataset, DatasetDict, IterableDatasetDict

if not is_training_available():
    pytest.skip(
        reason='Sentence Transformers was not installed with the `["train"]` extra.',
        allow_module_level=True,
    )


def _train_triplet_ddp(rank, init_method, output_dir, loss_class, model):
    from transformers import TrainerCallback

    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=init_method, timeout=timedelta(seconds=30))
    try:
        model = deepcopy(model)
        loss = loss_class(model)
        assert loss.model is loss.sentence_embedder is model
        initial_weights = next(model.parameters()).detach().clone()

        class CheckSynchronization(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                assert loss.model is loss.sentence_embedder is trainer.model_wrapped
                weights = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
                gathered = [torch.empty_like(weights) for _ in range(2)]
                dist.all_gather(gathered, weights)
                torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)

        trainer = SentenceTransformerTrainer(
            model=model,
            loss=loss,
            train_dataset=Dataset.from_dict(
                {
                    "sentence": [f"sentence {index} about topic {index % 4}" for index in range(64)],
                    "label": [index % 4 for index in range(64)],
                }
            ),
            args=SentenceTransformerTrainingArguments(
                output_dir=output_dir,
                use_cpu=True,
                max_steps=3,
                per_device_train_batch_size=8,
                learning_rate=1e-3,
                save_strategy="no",
                logging_strategy="no",
                report_to=[],
                disable_tqdm=True,
            ),
            callbacks=[CheckSynchronization()],
        )
        trainer.train()
        assert not torch.equal(initial_weights, next(model.parameters()))
    finally:
        # Release the callback's references to the DDP model before Gloo shuts down.
        trainer = loss = None
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize(
    "loss_class",
    [BatchAllTripletLoss, BatchHardTripletLoss, BatchHardSoftMarginTripletLoss, BatchSemiHardTripletLoss],
)
def test_batch_triplet_loss_synchronizes_model(stsb_bert_tiny_model, tmp_path, loss_class):
    pytest.importorskip("accelerate")
    pytest.importorskip("datasets")
    mp.spawn(
        _train_triplet_ddp,
        args=((tmp_path / "store").as_uri(), str(tmp_path), loss_class, stsb_bert_tiny_model.to("cpu")),
        nprocs=2,
        join=True,
    )


def _train_two_datasets_ddp(rank, output_dir, loss_class, model, split_batches, mixed_losses):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    store = dist.FileStore(str(Path(output_dir) / "store"), 2)
    dist.init_process_group("gloo", rank=rank, world_size=2, store=store, timeout=timedelta(seconds=30))
    try:
        model = deepcopy(model)
        loss = loss_class(model, gather_across_devices=True)
        sentences = [f"sentence {index}" for index in range(32)]
        pairs = Dataset.from_dict({"anchor": sentences, "positive": sentences})
        if mixed_losses:
            # The same number of columns, but only the loss of the first dataset gathers
            scored = Dataset.from_dict({"sentence1": sentences, "sentence2": sentences, "score": [0.5] * 32})
            train_dataset = DatasetDict(pairs=pairs, scored=scored)
            loss = {"pairs": loss, "scored": CosineSimilarityLoss(model)}
        else:
            triplets = Dataset.from_dict({"anchor": sentences, "positive": sentences, "negative": sentences})
            train_dataset = DatasetDict(pairs=pairs, triplets=triplets)
        trainer = SentenceTransformerTrainer(
            model=model,
            loss=loss,
            train_dataset=train_dataset,
            args=SentenceTransformerTrainingArguments(
                output_dir=output_dir,
                use_cpu=True,
                max_steps=2,
                per_device_train_batch_size=4,
                # Round robin alternates the datasets, so rank 0 gets the first and rank 1 the second,
                # unless each batch is split across the ranks.
                multi_dataset_batch_sampler=MultiDatasetBatchSamplers.ROUND_ROBIN,
                accelerator_config={"split_batches": split_batches},
                save_strategy="no",
                logging_strategy="no",
                report_to=[],
                disable_tqdm=True,
            ),
        )
        with nullcontext() if split_batches else pytest.raises(ValueError, match="same number of input columns"):
            trainer.train()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize(
    "loss_class, split_batches, mixed_losses",
    [
        (MultipleNegativesRankingLoss, False, False),
        (MultipleNegativesRankingLoss, True, False),
        (MultipleNegativesRankingLoss, False, True),
        (CachedMultipleNegativesRankingLoss, False, False),
    ],
)
def test_gather_across_devices_requires_matching_batches(
    stsb_bert_tiny_model, tmp_path, loss_class, split_batches, mixed_losses
):
    pytest.importorskip("accelerate")
    pytest.importorskip("datasets")
    mp.spawn(
        _train_two_datasets_ddp,
        args=(
            str(tmp_path),
            loss_class,
            stsb_bert_tiny_model.to("cpu"),
            split_batches,
            mixed_losses,
        ),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("name", ["activation_checkpointing", "gradient_checkpointing"])
def test_trainer_checkpointing(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path, name: str) -> None:
    dataset = Dataset.from_dict({"anchor": ["a", "b"], "positive": ["c", "d"]})
    args = SentenceTransformerTrainingArguments(
        output_dir=str(tmp_path),
        max_steps=1,
        per_device_train_batch_size=2,
        **{name: True, f"{name}_kwargs": {"use_reentrant": False}},
        report_to="none",
        save_strategy="no",
    )
    trainer = SentenceTransformerTrainer(
        model=stsb_bert_tiny_model,
        args=args,
        train_dataset=dataset,
        loss=MultipleNegativesRankingLoss(stsb_bert_tiny_model),
    )
    embeddings = stsb_bert_tiny_model.transformers_model.get_input_embeddings()
    original_weights = embeddings.weight.detach().clone()

    assert trainer.train().global_step == 1
    assert not torch.equal(embeddings.weight.detach(), original_weights)
    assert any(
        getattr(module, "gradient_checkpointing", False)
        for module in stsb_bert_tiny_model.transformers_model.modules()
    )


def test_mlm_example_trains_with_transformers_v5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertForMaskedLM, PreTrainedTokenizerFast, TrainingArguments

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "train", "##ing"]
    backend = Tokenizer(models.WordPiece({token: index for index, token in enumerate(vocab)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        model_max_length=512,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    initial_model = BertForMaskedLM(
        BertConfig(
            vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
        )
    )
    dataset = Dataset.from_dict(
        {
            "text": [
                "hello world training " * 20,
                "hello world",
                "world hello training " * 20,
                "training hello world " * 20,
                "short",
                "   ",
            ]
        }
    )
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(
        "transformers.AutoModelForMaskedLM.from_pretrained", lambda *args, **kwargs: deepcopy(initial_model)
    )
    monkeypatch.setattr(
        "transformers.TrainingArguments", lambda **kwargs: TrainingArguments(**{**kwargs, "max_steps": 3})
    )
    script = (
        Path(__file__).resolve().parents[2] / "examples/sentence_transformer/unsupervised_learning/MLM/train_mlm.py"
    )
    monkeypatch.chdir(tmp_path)
    result = runpy.run_path(str(script), run_name="__main__")

    assert len(result["train_dataset"]) == 3
    assert len(result["eval_dataset"]) == 1
    assert result["trainer"].state.global_step == 3
    assert (Path(result["output_dir"]) / "model.safetensors").exists()
    weights = result["model"].bert.embeddings.word_embeddings.weight.detach().cpu()
    assert torch.isfinite(weights).all()
    assert not torch.equal(weights, initial_model.bert.embeddings.word_embeddings.weight)
    assert torch.isfinite(torch.tensor(result["trainer"].evaluate()["eval_loss"]))
    examples = [result["train_dataset"][0], result["train_dataset"][1]]
    lengths = [len(example["input_ids"]) for example in examples]
    assert lengths[0] != lengths[1]
    batch = result["data_collator"](examples)
    assert batch["input_ids"].shape == (2, max(lengths))
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()


def test_trainer_multi_dataset_errors(
    stsb_bert_tiny_model: SentenceTransformer, stsb_dataset_dict: DatasetDict
) -> None:
    train_dataset = stsb_dataset_dict["train"]
    loss = {
        "multi_nli": CosineSimilarityLoss(model=stsb_bert_tiny_model),
        "snli": CosineSimilarityLoss(model=stsb_bert_tiny_model),
        "stsb": CosineSimilarityLoss(model=stsb_bert_tiny_model),
    }
    with pytest.raises(
        ValueError, match="If the provided `loss` is a dict, then the `train_dataset` must be a `DatasetDict`."
    ):
        SentenceTransformerTrainer(model=stsb_bert_tiny_model, train_dataset=train_dataset, loss=loss)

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
        SentenceTransformerTrainer(model=stsb_bert_tiny_model, train_dataset=train_dataset, loss=loss)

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
        SentenceTransformerTrainer(
            model=stsb_bert_tiny_model,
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
        SentenceTransformerTrainer(
            model=stsb_bert_tiny_model, train_dataset=train_dataset, eval_dataset=eval_dataset, loss=loss
        )


def test_trainer_invalid_column_names(
    stsb_bert_tiny_model: SentenceTransformer, stsb_dataset_dict: DatasetDict
) -> None:
    train_dataset = stsb_dataset_dict["train"]
    for column_name in ("return_loss", "dataset_name"):
        invalid_train_dataset = train_dataset.rename_column("sentence1", column_name)
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"The following column names are invalid in your train dataset: ['{column_name}']."
                " Avoid using these column names, as they are reserved for internal use.",
            ),
        ):
            trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, train_dataset=invalid_train_dataset)

        invalid_train_dataset = DatasetDict(
            {
                "stsb": train_dataset.rename_column("sentence1", column_name),
                "stsb-2": train_dataset,
            }
        )
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"The following column names are invalid in your stsb dataset: ['{column_name}']."
                " Avoid using these column names, as they are reserved for internal use."
            ),
        ):
            trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, train_dataset=invalid_train_dataset)

    train_dataset = stsb_dataset_dict["train"]
    eval_dataset = stsb_dataset_dict["validation"]
    for column_name in ("return_loss", "dataset_name"):
        invalid_eval_dataset = eval_dataset.rename_column("sentence1", column_name)
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"The following column names are invalid in your eval dataset: ['{column_name}']."
                " Avoid using these column names, as they are reserved for internal use."
            ),
        ):
            trainer = SentenceTransformerTrainer(
                model=stsb_bert_tiny_model, train_dataset=train_dataset, eval_dataset=invalid_eval_dataset
            )

        trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, train_dataset=train_dataset)
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"The following column names are invalid in your eval dataset: ['{column_name}']."
                " Avoid using these column names, as they are reserved for internal use."
            ),
        ):
            trainer.evaluate(eval_dataset=invalid_eval_dataset)

        invalid_eval_dataset = DatasetDict(
            {
                "stsb": eval_dataset.rename_column("sentence1", column_name),
                "stsb-2": eval_dataset,
            }
        )
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"The following column names are invalid in your stsb dataset: ['{column_name}']."
                " Avoid using these column names, as they are reserved for internal use."
            ),
        ):
            trainer = SentenceTransformerTrainer(
                model=stsb_bert_tiny_model, train_dataset=train_dataset, eval_dataset=invalid_eval_dataset
            )

        trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, train_dataset=train_dataset)
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"The following column names are invalid in your stsb dataset: ['{column_name}']."
                " Avoid using these column names, as they are reserved for internal use."
            ),
        ):
            trainer.evaluate(eval_dataset=invalid_eval_dataset)


def test_model_card_reuse(stsb_bert_tiny_model: SentenceTransformer):
    assert stsb_bert_tiny_model._model_card_text
    # Reuse the model card if no training was done
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_folder:
        model_path = Path(tmp_folder) / "tiny_model_local"
        stsb_bert_tiny_model.save(str(model_path))

        with open(model_path / "README.md", encoding="utf8") as f:
            model_card_text = f.read()
        assert model_card_text == stsb_bert_tiny_model._model_card_text

    # Create a new model card if a Trainer was initialized
    SentenceTransformerTrainer(model=stsb_bert_tiny_model)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_folder:
        model_path = Path(tmp_folder) / "tiny_model_local"
        stsb_bert_tiny_model.save(str(model_path))

        with open(model_path / "README.md", encoding="utf8") as f:
            model_card_text = f.read()
        assert model_card_text != stsb_bert_tiny_model._model_card_text


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("train_dict", [False, True])
@pytest.mark.parametrize("eval_dict", [False, True])
@pytest.mark.parametrize("loss_dict", [False, True])
def test_trainer(
    stsb_bert_tiny_model: SentenceTransformer,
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
    if loss_dict and not train_dict:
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

    model = stsb_bert_tiny_model
    original_model = deepcopy(model)
    train_dataset = stsb_dataset_dict["train"].select(range(10))
    eval_dataset = stsb_dataset_dict["validation"].select(range(10))
    loss = CosineSimilarityLoss(model=model)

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
        args = SentenceTransformerTrainingArguments(
            output_dir=str(temp_dir),
            max_steps=2,
            eval_steps=2,
            eval_strategy="steps",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
        )
        with context:
            trainer = SentenceTransformerTrainer(
                model=model,
                args=args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                loss=loss,
            )
            trainer.train()

    if isinstance(context, nullcontext):
        original_embeddings = original_model.encode("The cat is on the mat.", convert_to_tensor=True)
        new_embeddings = model.encode("The cat is on the the mat.", convert_to_tensor=True)
        assert not torch.equal(original_embeddings, new_embeddings)


def test_trainer_featureless_iterable_dataset_hint_covers_list_columns(
    stsb_bert_tiny_model: SentenceTransformer,
) -> None:
    # Streaming map without features= loses the schema. The suggested Features snippet must
    # render KD-style list columns as list features, not the invalid Value('null').
    train_dataset = Dataset.from_dict(
        {"sentence1": ["a"], "sentence2": ["b"], "scores": [[1.0, 0.5]]}
    ).to_iterable_dataset()
    train_dataset = train_dataset.map(lambda batch: batch, batched=True)
    assert train_dataset.column_names is None

    with tempfile.TemporaryDirectory() as temp_dir:
        args = SentenceTransformerTrainingArguments(output_dir=str(temp_dir))
        with pytest.raises(ValueError, match="must have Features") as excinfo:
            SentenceTransformerTrainer(
                model=stsb_bert_tiny_model,
                args=args,
                train_dataset=train_dataset,
                loss=CosineSimilarityLoss(model=stsb_bert_tiny_model),
            )

    message = str(excinfo.value)
    assert "null" not in message
    assert "'sentence1': Value('string')" in message or "'sentence1': Value(dtype='string', id=None)" in message
    assert "'scores': List(Value('float32'))" in message or "'scores': Sequence(" in message


@pytest.mark.slow
@pytest.mark.parametrize("train_dict", [False, True])
@pytest.mark.parametrize("eval_dict", [False, True])
@pytest.mark.parametrize("loss_dict", [False, True])
@pytest.mark.parametrize("pool_include_prompt", [False, True])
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
    stsb_bert_tiny_model: SentenceTransformer,
    train_dict: bool,
    eval_dict: bool,
    loss_dict: bool,
    pool_include_prompt: bool,
    add_transform: bool,
    streaming: bool,
    prompts: dict[str, dict[str, str]] | dict[str, str] | str | None,
):
    if loss_dict and (not train_dict or not eval_dict):
        pytest.skip(
            "Skipping test because loss_dict=True requires train_dict=True and eval_dict=True; already tested via test_trainer."
        )

    model = stsb_bert_tiny_model
    model[1].include_prompt = pool_include_prompt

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
    tracked_forward_keys = set()

    class EmptyLoss(MultipleNegativesRankingLoss):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def forward(self, features, *args, **kwargs):
            tracked_forward_keys.update(set(features[0].keys()))
            return super().forward(features, *args, **kwargs)

    loss = EmptyLoss(model=model)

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
    all_train_1_1 = {sentence.upper() if add_transform else sentence for sentence in train_dataset_1["sentence1"]}
    all_train_1_2 = {sentence.upper() if add_transform else sentence for sentence in train_dataset_1["sentence2"]}
    all_train_2_1 = {sentence.upper() if add_transform else sentence for sentence in train_dataset_2["sentence1"]}
    all_train_2_2 = {sentence.upper() if add_transform else sentence for sentence in train_dataset_2["sentence2"]}
    all_eval_1_1 = {sentence.upper() if add_transform else sentence for sentence in eval_dataset_1["sentence1"]}
    all_eval_1_2 = {sentence.upper() if add_transform else sentence for sentence in eval_dataset_1["sentence2"]}
    all_eval_2_1 = {sentence.upper() if add_transform else sentence for sentence in eval_dataset_2["sentence1"]}
    all_eval_2_2 = {sentence.upper() if add_transform else sentence for sentence in eval_dataset_2["sentence2"]}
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
        args = SentenceTransformerTrainingArguments(
            output_dir=str(temp_dir),
            prompts=prompts,
            max_steps=4 if train_dict else 2,
            eval_steps=4 if train_dict else 2,
            eval_strategy="steps",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            report_to=["none"],
        )
        trainer = SentenceTransformerTrainer(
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
            loss = old_compute_loss(model, inputs, **kwargs)
            return loss

        trainer.compute_loss = compute_loss_tracker
        with context:
            trainer.train()

        if not isinstance(context, nullcontext):
            return

    # prompt_length is always computed by Transformer.preprocess when a prompt is provided.
    # In this one edge case, the prompts won't be used because the datasets aren't dictionaries, so the prompts
    # are seen as column names & ignored as they don't exist.
    if prompts and not (
        prompts == {"stsb-1": "Prompt 1: ", "stsb-2": "Prompt 2: "} and (train_dict, eval_dict) == (False, False)
    ):
        assert "prompt_length" in tracked_forward_keys
    else:
        assert "prompt_length" not in tracked_forward_keys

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


@pytest.mark.parametrize("use_eval_dataset", [True, False])
@pytest.mark.parametrize("use_evaluator", [True, False])
def test_trainer_no_eval_dataset_with_eval_strategy(
    stsb_bert_tiny_model: SentenceTransformer,
    stsb_dataset_dict: DatasetDict,
    use_eval_dataset: bool,
    use_evaluator: bool,
    tmp_path: Path,
) -> None:
    # Expect a crash when `args.eval_strategy` is not "no" but neither `eval_dataset` or `evaluator` is provided
    # Otherwise, the trainer should be created without any issues
    model = stsb_bert_tiny_model
    train_dataset = stsb_dataset_dict["train"].select(range(10))
    eval_dataset = stsb_dataset_dict["validation"].select(range(10))
    evaluator = EmbeddingSimilarityEvaluator(
        sentences1=eval_dataset["sentence1"],
        sentences2=eval_dataset["sentence2"],
        scores=[score / 5 for score in eval_dataset["score"]],
        name="stsb-validation",
    )
    loss = CosineSimilarityLoss(model=model)
    args = SentenceTransformerTrainingArguments(output_dir=tmp_path, eval_strategy="steps")

    kwargs = {}
    if use_eval_dataset:
        kwargs["eval_dataset"] = eval_dataset
    if use_evaluator:
        kwargs["evaluator"] = evaluator

    if not use_eval_dataset and not use_evaluator:
        context = pytest.raises(
            ValueError,
            match=(
                "You have set `args.eval_strategy` to (IntervalStrategy.STEPS|steps), but you didn't provide an "
                "`eval_dataset` or an `evaluator`. Either provide an `eval_dataset` or an `evaluator` "
                "to `SentenceTransformerTrainer`, or set `args.eval_strategy='no'` to skip evaluation."
            ),
        )
    else:
        context = nullcontext()

    with context:
        SentenceTransformerTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            loss=loss,
            **kwargs,
        )


@pytest.mark.parametrize("has_bos_token", [True, False])
@pytest.mark.parametrize("has_eos_token", [True, False])
def test_data_collator(
    stsb_bert_tiny_model: SentenceTransformer,
    stsb_dataset_dict: DatasetDict,
    has_bos_token: bool,
    has_eos_token: bool,
    tmp_path: Path,
) -> None:
    # Test that the data collator correctly recognizes whether the tokenizer has an SEP/EOS token
    model = stsb_bert_tiny_model
    # We need to set this to False, otherwise the prompt length won't be needed:
    model.set_pooling_include_prompt(False)
    dummy_bos_token_id = 400
    dummy_eos_token_id = 500
    model.tokenizer.cls_token_id = dummy_bos_token_id if has_bos_token else None
    model.tokenizer.sep_token_id = dummy_eos_token_id if has_eos_token else None
    if has_bos_token:
        if has_eos_token:
            model.tokenizer._tokenizer.post_processor = TemplateProcessing(
                single="[CLS] $0 [SEP]",
                special_tokens=[
                    ("[CLS]", dummy_bos_token_id),
                    ("[SEP]", dummy_eos_token_id),
                ],
            )
        else:
            model.tokenizer._tokenizer.post_processor = TemplateProcessing(
                single="[CLS] $0",
                special_tokens=[("[CLS]", dummy_bos_token_id)],
            )
    else:
        if has_eos_token:
            model.tokenizer._tokenizer.post_processor = TemplateProcessing(
                single="$0 [SEP]",
                special_tokens=[("[SEP]", dummy_eos_token_id)],
            )
        else:
            model.tokenizer._tokenizer.post_processor = TemplateProcessing(
                single="$0",
                special_tokens=[],
            )

    # Check that we can update the tokenizer in this way
    if has_eos_token:
        assert model.preprocess(["dummy text"])["input_ids"].flatten()[-1] == dummy_eos_token_id
    else:
        assert model.preprocess(["dummy text"])["input_ids"].flatten()[-1] != dummy_eos_token_id

    if has_bos_token:
        assert model.preprocess(["dummy text"])["input_ids"].flatten()[0] == dummy_bos_token_id
    else:
        assert model.preprocess(["dummy text"])["input_ids"].flatten()[0] != dummy_bos_token_id

    train_dataset = stsb_dataset_dict["train"].select(range(10))
    eval_dataset = stsb_dataset_dict["validation"].select(range(10))
    loss = CosineSimilarityLoss(model=model)

    args = SentenceTransformerTrainingArguments(
        output_dir=tmp_path,
        max_steps=2,
        eval_steps=2,
        eval_strategy="steps",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        prompts="Prompt: ",  # Single prompt to all columns and all datasets
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
    )
    trainer.train()

    # Check that the transformer module correctly recognizes the prompt length
    only_prompt_length = len(model.tokenizer(["Prompt: "], add_special_tokens=False)["input_ids"][0])
    if has_bos_token:
        only_prompt_length += 1
    # The task is intentionally excluded from the cache key: prompts are measured under plain
    # tokenization, and caching once per prompt avoids redundant per-task entries.
    assert model[0]._prompt_length_mapping == {("Prompt: ",): only_prompt_length}


def test_trainer_get_batch_sampler_class(
    stsb_bert_tiny_model: SentenceTransformer, stsb_dataset_dict: DatasetDict
) -> None:
    """Test that you can specify a batch_sampler class in args."""

    train_dataset = stsb_dataset_dict["train"]

    # Test with a class
    args = SentenceTransformerTrainingArguments(
        output_dir="dummy",
        batch_sampler=GroupByLabelBatchSampler,
    )
    trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)
    batch_sampler = trainer.get_batch_sampler(
        train_dataset,
        batch_size=8,
        drop_last=False,
        valid_label_columns=trainer.data_collator.valid_label_columns,
        generator=torch.Generator(),
        seed=42,
    )
    assert isinstance(batch_sampler, GroupByLabelBatchSampler)

    # Test with another class
    args = SentenceTransformerTrainingArguments(
        output_dir="dummy",
        batch_sampler=NoDuplicatesBatchSampler,
    )
    trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)
    batch_sampler = trainer.get_batch_sampler(
        train_dataset,
        batch_size=8,
        drop_last=False,
        valid_label_columns=["label"],
        generator=torch.Generator(),
        seed=42,
    )
    assert isinstance(batch_sampler, NoDuplicatesBatchSampler)


@pytest.mark.parametrize(
    ("batch_sampler", "multi_dataset"),
    [
        (BatchSamplers.NO_DUPLICATES, False),
        (BatchSamplers.GROUP_BY_LABEL, False),
        (BatchSamplers.NO_DUPLICATES, True),
    ],
)
def test_trainer_batch_sampler_uses_args_seed(
    stsb_bert_tiny_model: SentenceTransformer, batch_sampler: BatchSamplers, multi_dataset: bool
) -> None:
    """Changing ``args.seed`` should change the batch order, as it does for the default batch sampler."""
    train_dataset = Dataset.from_dict(
        {"sentence": [f"sentence {i}" for i in range(64)], "label": [i % 4 for i in range(64)]}
    )
    if multi_dataset:
        train_dataset = DatasetDict({"a": train_dataset, "b": train_dataset})

    def get_batches(seed: int) -> list[list[int]]:
        args = SentenceTransformerTrainingArguments(
            output_dir="dummy", seed=seed, batch_sampler=batch_sampler, per_device_train_batch_size=8
        )
        trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)
        # Only the batches of the first dataset, as the multi-dataset sampler reorders datasets by itself
        return [batch for batch in trainer.get_train_dataloader().batch_sampler if max(batch) < 64]

    assert get_batches(1) == get_batches(1)
    assert get_batches(1) != get_batches(2)


def test_trainer_get_batch_sampler_function(
    stsb_bert_tiny_model: SentenceTransformer, stsb_dataset_dict: DatasetDict
) -> None:
    """Test that you can specify a batch_sampler function in args."""

    train_dataset = stsb_dataset_dict["train"]

    # Define a custom batch sampler function
    def custom_batch_sampler(dataset, batch_size, drop_last, valid_label_columns, generator, seed):
        # This function returns a GroupByLabelBatchSampler regardless of input
        return GroupByLabelBatchSampler(
            dataset=dataset,
            batch_size=batch_size,
            drop_last=drop_last,
            valid_label_columns=valid_label_columns,
            generator=generator,
            seed=seed,
        )

    args = SentenceTransformerTrainingArguments(
        output_dir="dummy",
        batch_sampler=custom_batch_sampler,
    )
    trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)

    batch_sampler = trainer.get_batch_sampler(
        train_dataset,
        batch_size=8,
        drop_last=False,
        valid_label_columns=trainer.data_collator.valid_label_columns,
        generator=torch.Generator(),
        seed=42,
    )

    # Verify that our custom function was used
    assert isinstance(batch_sampler, GroupByLabelBatchSampler)

    # Test with a different function that returns None
    def null_batch_sampler(*args, **kwargs):
        return None

    args = SentenceTransformerTrainingArguments(
        output_dir="dummy",
        batch_sampler=null_batch_sampler,
    )
    trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)

    batch_sampler = trainer.get_batch_sampler(
        train_dataset,
        batch_size=8,
        drop_last=False,
        valid_label_columns=["label"],
        generator=torch.Generator(),
        seed=42,
    )

    assert batch_sampler is None


def test_trainer_get_multi_dataset_batch_sampler_class(
    stsb_bert_tiny_model: SentenceTransformer, stsb_dataset_dict: DatasetDict
) -> None:
    """Test that you can specify a multi_dataset_batch_sampler class in args."""
    train_dataset = stsb_dataset_dict["train"]
    concat_dataset = ConcatDataset([train_dataset, train_dataset])
    batch_samplers = [
        DefaultBatchSampler(
            SubsetRandomSampler(range(len(train_dataset))),
            batch_size=8,
            drop_last=False,
            valid_label_columns=["label", "score"],
        ),
        DefaultBatchSampler(
            SubsetRandomSampler(range(len(train_dataset))),
            batch_size=8,
            drop_last=False,
            valid_label_columns=["label", "score"],
        ),
    ]

    # Test with a class
    args = SentenceTransformerTrainingArguments(
        output_dir="dummy",
        multi_dataset_batch_sampler=RoundRobinBatchSampler,
    )
    trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)

    batch_sampler = trainer.get_multi_dataset_batch_sampler(
        concat_dataset,
        batch_samplers=batch_samplers,
        generator=torch.Generator(),
        seed=42,
    )

    assert isinstance(batch_sampler, RoundRobinBatchSampler)

    class CopiedProportionalBatchSampler(ProportionalBatchSampler):
        pass

    # Test with another class
    args = SentenceTransformerTrainingArguments(
        output_dir="dummy",
        multi_dataset_batch_sampler=CopiedProportionalBatchSampler,
    )
    trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)

    batch_sampler = trainer.get_multi_dataset_batch_sampler(
        concat_dataset,
        batch_samplers=batch_samplers,
        generator=torch.Generator(),
        seed=42,
    )

    assert isinstance(batch_sampler, CopiedProportionalBatchSampler)


def test_trainer_get_multi_dataset_batch_sampler_function(
    stsb_bert_tiny_model: SentenceTransformer, stsb_dataset_dict: DatasetDict
) -> None:
    """Test that you can specify a multi_dataset_batch_sampler function in args."""
    train_dataset = stsb_dataset_dict["train"]
    concat_dataset = ConcatDataset([train_dataset, train_dataset])
    batch_samplers = [
        DefaultBatchSampler(
            SubsetRandomSampler(range(len(train_dataset))),
            batch_size=8,
            drop_last=False,
            valid_label_columns=["label", "score"],
        ),
        DefaultBatchSampler(
            SubsetRandomSampler(range(len(train_dataset))),
            batch_size=8,
            drop_last=False,
            valid_label_columns=["label", "score"],
        ),
    ]

    # Define a custom multi-dataset batch sampler function
    def custom_multi_dataset_batch_sampler(dataset, batch_samplers, generator, seed):
        # This function returns a RoundRobinBatchSampler regardless of input
        return RoundRobinBatchSampler(
            dataset=dataset,
            batch_samplers=batch_samplers,
            generator=generator,
            seed=seed,
        )

    args = SentenceTransformerTrainingArguments(
        output_dir="dummy",
        multi_dataset_batch_sampler=custom_multi_dataset_batch_sampler,
    )
    trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)

    batch_sampler = trainer.get_multi_dataset_batch_sampler(
        concat_dataset,
        batch_samplers=batch_samplers,
        generator=torch.Generator(),
        seed=42,
    )

    # Verify that our custom function was used
    assert isinstance(batch_sampler, RoundRobinBatchSampler)

    # Test with a different function that returns None
    def null_multi_dataset_batch_sampler(*args, **kwargs):
        return None

    args = SentenceTransformerTrainingArguments(
        output_dir="dummy",
        multi_dataset_batch_sampler=null_multi_dataset_batch_sampler,
    )
    trainer = SentenceTransformerTrainer(model=stsb_bert_tiny_model, args=args, train_dataset=train_dataset)

    batch_sampler = trainer.get_multi_dataset_batch_sampler(
        concat_dataset,
        batch_samplers=batch_samplers,
        generator=torch.Generator(),
        seed=42,
    )

    assert batch_sampler is None


def test_trainer_call_model_init_multi_loss(
    stsb_bert_tiny_model: SentenceTransformer, stsb_dataset_dict: DatasetDict
) -> None:
    """Test that call_model_init correctly updates the model in each loss function for multi-loss training."""
    model = stsb_bert_tiny_model
    train_dataset = DatasetDict(
        {
            "stsb-1": stsb_dataset_dict["train"].select(range(10)),
            "stsb-2": stsb_dataset_dict["train"].select(range(10)),
        }
    )
    eval_dataset = DatasetDict(
        {
            "stsb-1": stsb_dataset_dict["validation"].select(range(10)),
            "stsb-2": stsb_dataset_dict["validation"].select(range(10)),
        }
    )
    loss = {
        "stsb-1": CosineSimilarityLoss,
        "stsb-2": MultipleNegativesRankingLoss,
    }

    model_name = "sentence-transformers-testing/stsb-bert-tiny-safetensors"

    def model_init():
        return SentenceTransformer(model_name)

    with tempfile.TemporaryDirectory() as temp_dir:
        args = SentenceTransformerTrainingArguments(
            output_dir=str(temp_dir),
            max_steps=2,
            eval_steps=2,
            eval_strategy="steps",
            per_device_train_batch_size=2,
        )
        trainer = SentenceTransformerTrainer(
            model=None,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            loss=loss,
            model_init=model_init,
        )
        trainer.train()

    # Verify the loss dict is preserved with both keys and the model was updated in each
    assert isinstance(trainer.loss, dict)
    assert set(trainer.loss.keys()) == {"stsb-1", "stsb-2"}
    for key, loss_fn in trainer.loss.items():
        assert isinstance(loss_fn, torch.nn.Module), f"Loss '{key}' is not an nn.Module"
        assert loss_fn.model is trainer.model, f"Loss '{key}' model was not updated to the trainer's model"
        assert loss_fn.model is not model, f"Loss '{key}' model was not updated from the original model"


def test_trainer_same_dataset_under_multiple_names(stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path) -> None:
    model = stsb_bert_tiny_model
    dataset = Dataset.from_dict({"anchor": ["a", "b"], "positive": ["c", "d"]})
    dataset.set_transform(lambda batch: {column: [text.upper() for text in texts] for column, texts in batch.items()})

    loss = {"main": MultipleNegativesRankingLoss(model), "regularizer": MultipleNegativesRankingLoss(model)}
    args = SentenceTransformerTrainingArguments(output_dir=str(tmp_path), report_to="none")
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset={"main": dataset, "regularizer": dataset},
        eval_dataset={"main": dataset, "regularizer": dataset},
        loss=loss,
    )

    for split in (trainer.train_dataset, trainer.eval_dataset):
        for dataset_name in ("main", "regularizer"):
            assert split[dataset_name][0] == {"anchor": "A", "positive": "C", "dataset_name": dataset_name}

    assert dataset[0] == {"anchor": "A", "positive": "C"}


@pytest.mark.parametrize("persistent_workers", [True, False])
def test_trainer_get_eval_dataloader_with_persistent_workers(
    stsb_bert_tiny_model: SentenceTransformer,
    stsb_dataset_dict: DatasetDict,
    persistent_workers: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With `dataloader_persistent_workers=True`, eval dataloaders must be reused across evaluations,
    # cached per dataset name. Otherwise, every evaluation of every dataset leaks its persistent
    # worker processes, eventually exhausting file descriptors and memory.
    model = stsb_bert_tiny_model
    train_dataset = stsb_dataset_dict["train"].select(range(8))
    eval_dataset = DatasetDict(
        {
            "first": stsb_dataset_dict["validation"].select(range(8)),
            "second": stsb_dataset_dict["validation"].select(range(12)),
        }
    )
    loss = CosineSimilarityLoss(model=model)
    args = SentenceTransformerTrainingArguments(
        output_dir=tmp_path,
        dataloader_persistent_workers=persistent_workers,
        dataloader_num_workers=1,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
    )
    # Mocking the prepare method to avoid the dataloader changing with each call to get_eval_dataloader
    monkeypatch.setattr(trainer.accelerator, "prepare", lambda x: x)

    first_dataloader = trainer.get_eval_dataloader("first")
    first_dataloader_repeated = trainer.get_eval_dataloader("first")
    second_dataloader = trainer.get_eval_dataloader("second")
    second_dataloader_repeated = trainer.get_eval_dataloader("second")

    # Each dataset name must resolve to its own dataset, never another entry of the dict
    assert len(first_dataloader.dataset) == 8
    assert len(second_dataloader.dataset) == 12
    assert first_dataloader is not second_dataloader

    if persistent_workers:
        assert first_dataloader is first_dataloader_repeated
        assert second_dataloader is second_dataloader_repeated
    else:
        assert first_dataloader is not first_dataloader_repeated
        assert second_dataloader is not second_dataloader_repeated

    # Datasets passed explicitly (like the per-dataset recursion of `evaluate(eval_dataset=some_dict)`)
    # all share the "eval" cache key, so they must never be cached in place of one another
    explicit_first = trainer.get_eval_dataloader(eval_dataset["first"])
    explicit_second = trainer.get_eval_dataloader(eval_dataset["second"])
    assert len(explicit_first.dataset) == 8
    assert len(explicit_second.dataset) == 12
    if persistent_workers:
        assert sorted(trainer._eval_dataloaders) == ["first", "second"]
    else:
        assert trainer._eval_dataloaders == {}


@pytest.mark.parametrize("persistent_workers", [True, False])
def test_trainer_evaluate_caches_eval_dataloaders_per_dataset(
    stsb_bert_tiny_model: SentenceTransformer,
    stsb_dataset_dict: DatasetDict,
    persistent_workers: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # End to end variant of the test above: evaluate() must reach get_eval_dataloader with dataset
    # names via the superclass dict recursion, otherwise the per-name caching never engages
    model = stsb_bert_tiny_model
    train_dataset = stsb_dataset_dict["train"].select(range(8))
    eval_dataset = DatasetDict(
        {
            "first": stsb_dataset_dict["validation"].select(range(8)),
            "second": stsb_dataset_dict["validation"].select(range(12)),
        }
    )
    loss = CosineSimilarityLoss(model=model)
    args = SentenceTransformerTrainingArguments(
        output_dir=tmp_path,
        dataloader_persistent_workers=persistent_workers,
        dataloader_num_workers=1,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
    )

    # Stub the evaluation loop: dataloaders are still built, prepared, and cached for real, but
    # nothing is iterated, so no worker processes are spawned
    seen = {}

    def evaluation_loop_stub(dataloader, *loop_args, metric_key_prefix="eval", **loop_kwargs):
        seen.setdefault(metric_key_prefix, []).append(dataloader)
        return EvalLoopOutput(
            predictions=None,
            label_ids=None,
            metrics={f"{metric_key_prefix}_loss": 0.0},
            num_samples=len(dataloader.dataset),
        )

    monkeypatch.setattr(trainer, "evaluation_loop", evaluation_loop_stub)

    metrics = trainer.evaluate()
    trainer.evaluate()

    # Each dataset must be evaluated under its own name, on its own data, in both evaluations
    assert {prefix: [len(dl.dataset) for dl in dls] for prefix, dls in seen.items()} == {
        "eval_first": [8, 8],
        "eval_second": [12, 12],
    }
    assert "eval_first_loss" in metrics
    assert "eval_second_loss" in metrics

    if persistent_workers:
        # The second evaluate() must consume the same prepared dataloaders, not rebuild or re-prepare
        assert seen["eval_first"][0] is seen["eval_first"][1]
        assert seen["eval_second"][0] is seen["eval_second"][1]
        assert sorted(trainer._eval_dataloaders) == ["first", "second"]
    else:
        assert seen["eval_first"][0] is not seen["eval_first"][1]
        assert seen["eval_second"][0] is not seen["eval_second"][1]
        assert trainer._eval_dataloaders == {}


@pytest.mark.parametrize("compile_before_loss", [False, True])
def test_trainer_compiled_model_with_cached_loss(
    stsb_bert_tiny_model: SentenceTransformer, compile_before_loss: bool
) -> None:
    model = stsb_bert_tiny_model
    if compile_before_loss:
        model = torch.compile(model, backend="eager")
    loss = CachedMultipleNegativesRankingLoss(model=model, mini_batch_size=2)
    if not compile_before_loss:
        model = torch.compile(model, backend="eager")
    SentenceTransformerTrainer(model=model, loss=loss)


@pytest.mark.parametrize("method", ["trainer", "custom_optimizer", "fit"])
def test_training_updates_loss_weights(stsb_bert_tiny_model, tmp_path, monkeypatch, method: str) -> None:
    model = stsb_bert_tiny_model
    loss = SoftmaxLoss(model, model.get_embedding_dimension(), num_labels=3)
    classifier_weight = loss.classifier.weight.detach().clone()
    dataset = Dataset.from_dict(
        {
            "sentence1": [f"This is sentence {idx}" for idx in range(16)],
            "sentence2": [f"This is another sentence {idx}" for idx in range(16)],
            "label": [idx % 3 for idx in range(16)],
        }
    )

    if method == "fit":
        monkeypatch.chdir(tmp_path)
        examples = [InputExample(texts=[row["sentence1"], row["sentence2"]], label=row["label"]) for row in dataset]
        model.fit(
            train_objectives=[(DataLoader(examples, batch_size=4), loss)],
            epochs=1,
            warmup_steps=0,
            show_progress_bar=False,
        )
    else:
        args = SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path),
            num_train_epochs=1,
            per_device_train_batch_size=4,
            save_strategy="no",
            report_to=[],
            disable_tqdm=True,
        )
        trainer = SentenceTransformerTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            loss=loss,
            optimizer_cls_and_kwargs=(torch.optim.SGD, {"lr": 0.01}) if method == "custom_optimizer" else None,
        )
        trainer.train()

    assert not torch.equal(loss.classifier.weight.detach(), classifier_weight)
    assert all(parameter.grad is None for parameter in loss.parameters())


@pytest.mark.parametrize("num_objectives", [1, 2])
def test_fit_scheduler_covers_every_objective_step(
    stsb_bert_tiny_model, tmp_path, monkeypatch, num_objectives: int
) -> None:
    monkeypatch.chdir(tmp_path)
    model = stsb_bert_tiny_model
    learning_rates = []

    class RecordingAdamW(torch.optim.AdamW):
        def step(self, *args, **kwargs):
            learning_rates.append(self.param_groups[0]["lr"])
            return super().step(*args, **kwargs)

    train_objectives = []
    for objective in range(num_objectives):
        examples = [
            InputExample(texts=[f"This is sentence {idx} {objective}", f"This is another sentence {idx}"], label=0.5)
            for idx in range(16)
        ]
        train_objectives.append((DataLoader(examples, batch_size=4), CosineSimilarityLoss(model)))

    model.fit(
        train_objectives=train_objectives,
        epochs=1,
        warmup_steps=1,
        optimizer_class=RecordingAdamW,
        show_progress_bar=False,
    )

    assert len(learning_rates) == 4 * num_objectives
    # The first step sits at the start of the warmup, so only that one may have a zero learning rate
    assert all(learning_rate > 0 for learning_rate in learning_rates[1:])


def test_fit_with_uneven_number_of_texts(stsb_bert_tiny_model, tmp_path, monkeypatch) -> None:
    model = stsb_bert_tiny_model
    monkeypatch.chdir(tmp_path)
    examples = [
        InputExample(texts=["anchor", "positive", "negative"]),
        InputExample(texts=["anchor", "positive"]),
    ]
    with pytest.raises(ValueError, match="training objective 1 must have the same number of texts"):
        model.fit(train_objectives=[(DataLoader(examples), MultipleNegativesRankingLoss(model))])


def test_fit_with_custom_batch_sampler(stsb_bert_tiny_model, tmp_path, monkeypatch, caplog) -> None:
    model = stsb_bert_tiny_model
    monkeypatch.chdir(tmp_path)

    def check_batch_size(trainer, **kwargs):
        assert trainer.args.per_device_train_batch_size == 4

    monkeypatch.setattr(SentenceTransformerTrainer, "train", check_batch_size)

    examples = [InputExample(texts=[f"This is sentence {idx}", f"This is another sentence {idx}"]) for idx in range(8)]
    batch_sampler = BatchSampler(SequentialSampler(examples), batch_size=4, drop_last=False)
    model.fit(
        train_objectives=[(DataLoader(examples, batch_sampler=batch_sampler), MultipleNegativesRankingLoss(model))],
        epochs=1,
        show_progress_bar=False,
    )
    assert "uses a custom `batch_sampler`, whose batch grouping `fit()` does not preserve" in caplog.text


def test_fit_with_float_evaluator_saves_best_model_and_calls_callback(
    stsb_bert_tiny_model, tmp_path, monkeypatch
) -> None:
    class FloatEvaluator(BaseEvaluator):
        # Returns a single score and keeps the default `primary_metric=None`
        def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> float:
            return float(epoch)

    model = stsb_bert_tiny_model
    monkeypatch.chdir(tmp_path)
    examples = [InputExample(texts=[f"This is sentence {idx}", f"This is another sentence {idx}"]) for idx in range(8)]
    output_path = tmp_path / "output"
    callback_epochs = []
    model.fit(
        train_objectives=[(DataLoader(examples, batch_size=4), MultipleNegativesRankingLoss(model))],
        evaluator=FloatEvaluator(),
        epochs=1,
        warmup_steps=0,
        output_path=str(output_path),
        callback=lambda score, epoch, steps: callback_epochs.append(epoch),
        show_progress_bar=False,
    )

    assert callback_epochs == [1.0]
    assert (output_path / "modules.json").exists()


@pytest.mark.parametrize("dict_scores", [False, True], ids=["float", "dict"])
def test_old_fit_with_evaluator_saves_best_model_and_calls_callback(
    stsb_bert_tiny_model, tmp_path, dict_scores: bool
) -> None:
    class ScoreEvaluator(BaseEvaluator):
        # Scores each evaluation by its step: either a single float, or a dictionary with a `primary_metric`
        def __init__(self) -> None:
            super().__init__()
            self.primary_metric = "score" if dict_scores else None

        def __call__(self, model, output_path=None, epoch=-1, steps=-1):
            return {"score": float(steps), "other": 0.0} if dict_scores else float(steps)

    model = stsb_bert_tiny_model
    examples = [InputExample(texts=[f"This is sentence {idx}", f"This is another sentence {idx}"]) for idx in range(8)]
    output_path = tmp_path / "output"
    callback_scores = []
    model.old_fit(
        train_objectives=[(DataLoader(examples, batch_size=4), MultipleNegativesRankingLoss(model))],
        evaluator=ScoreEvaluator(),
        epochs=1,
        evaluation_steps=1,
        warmup_steps=0,
        output_path=str(output_path),
        callback=lambda score, epoch, steps: callback_scores.append(score),
        show_progress_bar=False,
    )

    # Evaluated after each of the 2 steps and at the end of the epoch, and always called with the primary score
    assert callback_scores == [1.0, 2.0, -1.0]
    assert model.best_score == 2.0
    assert (output_path / "modules.json").exists()


def test_old_fit_with_embedding_similarity_evaluator_saves_best_model(stsb_bert_tiny_model, tmp_path) -> None:
    model = stsb_bert_tiny_model
    sentences1 = [f"This is sentence {idx}" for idx in range(8)]
    sentences2 = [f"This is another sentence {idx}" for idx in range(8)]
    evaluator = EmbeddingSimilarityEvaluator(sentences1, sentences2, [idx / 8 for idx in range(8)], name="dev")
    examples = [InputExample(texts=[sentence1, sentence2]) for sentence1, sentence2 in zip(sentences1, sentences2)]
    output_path = tmp_path / "output"
    model.old_fit(
        train_objectives=[(DataLoader(examples, batch_size=4), MultipleNegativesRankingLoss(model))],
        evaluator=evaluator,
        epochs=1,
        warmup_steps=0,
        output_path=str(output_path),
        show_progress_bar=False,
    )

    assert (output_path / "modules.json").exists()


def test_trainer_preserves_explicit_optimizer_params(word_embeddings_model, tmp_path) -> None:
    model = word_embeddings_model
    loss = SoftmaxLoss(model, model.get_embedding_dimension(), num_labels=2)
    optimizer_kwargs = {"lr": 0.01, "params": [loss.classifier.weight]}
    trainer = SentenceTransformerTrainer(
        model=model,
        loss=loss,
        args=SentenceTransformerTrainingArguments(output_dir=str(tmp_path), report_to="none"),
        optimizer_cls_and_kwargs=(torch.optim.SGD, optimizer_kwargs),
    )

    optimizer = trainer.create_optimizer()
    assert {p for group in optimizer.param_groups for p in group["params"]} == {loss.classifier.weight}
    assert optimizer_kwargs["params"] == [loss.classifier.weight]


def test_trainer_custom_optimizer_multitask(word_embeddings_model, tmp_path) -> None:
    model = word_embeddings_model.requires_grad_(True)
    losses = {
        name: SoftmaxLoss(model, model.get_embedding_dimension(), num_labels=2) for name in ("debiasing", "sts.v1")
    }
    trainer = SentenceTransformerTrainer(
        model=model,
        loss=losses,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path),
            weight_decay=0.05,
            learning_rate_mapping={r"^sts\.v1\.classifier\.": 1e-4},
            report_to="none",
        ),
        optimizer_cls_and_kwargs=(torch.optim.SGD, {"lr": 0.01}),
    )

    optimizer = trainer.create_optimizer()
    assert isinstance(optimizer, torch.optim.SGD)
    groups = {p: group for group in optimizer.param_groups for p in group["params"]}
    assert groups[model[0].emb_layer.weight]["weight_decay"] == 0.05
    assert groups[losses["debiasing"].classifier.weight]["lr"] == 0.01
    assert groups[losses["sts.v1"].classifier.weight]["lr"] == 1e-4
    assert groups[losses["sts.v1"].classifier.bias]["weight_decay"] == 0.0


@pytest.mark.parametrize("layerwise", [False, True], ids=["model", "layerwise"])
def test_trainer_rejects_unsupported_learning_rate_mapping(
    word_embeddings_model, tmp_path, monkeypatch, layerwise: bool
) -> None:
    model = word_embeddings_model.requires_grad_(True)
    if layerwise:
        kwargs = {"params": [{"params": list(model.parameters())}], "optimizer_dict": {}}
    else:
        kwargs = {"model": model}
    monkeypatch.setattr("transformers.Trainer.get_optimizer_cls_and_kwargs", lambda *args: (torch.optim.SGD, kwargs))
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path), learning_rate_mapping={"weight": 1e-4}, report_to="none"
        ),
    )

    with pytest.raises(ValueError, match="learning_rate_mapping"):
        trainer.create_optimizer()


def test_trainer_learning_rate_mapping_excludes_frozen_params(
    stsb_bert_tiny_model: SentenceTransformer, tmp_path: Path
) -> None:
    model = stsb_bert_tiny_model
    model.transformers_model.get_input_embeddings().requires_grad_(False)
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path), learning_rate_mapping={r"embeddings\.": 1e-4}, report_to="none"
        ),
    )

    optimizer = trainer.create_optimizer()
    mapped_params = {p for group in optimizer.param_groups if group["lr"] == 1e-4 for p in group["params"]}
    assert mapped_params == {p for name, p in model.named_parameters() if "embeddings." in name and p.requires_grad}
