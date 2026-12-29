from __future__ import annotations

import multiprocessing

import pytest
from transformers import HfArgumentParser

from sentence_transformers.base.sampler import BatchSamplers, MultiDatasetBatchSamplers
from sentence_transformers.sentence_transformer.training_args import SentenceTransformerTrainingArguments


def test_hf_argument_parser():
    # See https://github.com/huggingface/sentence-transformers/issues/3090
    # Ensure that the HfArgumentParser can be used to parse SentenceTransformerTrainingArguments.
    parser = HfArgumentParser((SentenceTransformerTrainingArguments,))
    dataclasses = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "test_output_dir",
            "--prompts",
            '{"query_column": "query_prompt", "positive_column": "positive_prompt", "negative_column": "negative_prompt"}',
            "--batch_sampler",
            "no_duplicates",
            "--multi_dataset_batch_sampler",
            "proportional",
            "--router_mapping",
            '{"dataset1": {"column_A": "query", "column_B": "document"}}',
            "--learning_rate_mapping",
            '{"dataset1": 0.001, "dataset2": 0.002}',
            "--learning_rate",
            "0.0005",
        ]
    )
    args = dataclasses[0]
    assert args.output_dir == "test_output_dir"
    assert args.prompts == {
        "query_column": "query_prompt",
        "positive_column": "positive_prompt",
        "negative_column": "negative_prompt",
    }
    assert args.batch_sampler == BatchSamplers.NO_DUPLICATES
    assert args.multi_dataset_batch_sampler == MultiDatasetBatchSamplers.PROPORTIONAL
    assert args.router_mapping == {"dataset1": {"column_A": "query", "column_B": "document"}}
    assert args.learning_rate_mapping == {
        "dataset1": 0.001,
        "dataset2": 0.002,
    }
    assert args.learning_rate == 0.0005


def test_hf_argument_parser_no_duplicates_hashed():
    parser = HfArgumentParser((SentenceTransformerTrainingArguments,))
    dataclasses = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "test_output_dir",
            "--batch_sampler",
            "no_duplicates_hashed",
        ]
    )
    args = dataclasses[0]
    assert args.batch_sampler == BatchSamplers.NO_DUPLICATES_HASHED


@pytest.mark.parametrize("argument_name", ["router_mapping", "learning_rate_mapping"])
def test_hf_argument_parser_incorrect_string_arguments(argument_name):
    parser = HfArgumentParser((SentenceTransformerTrainingArguments,))
    dataclasses = parser.parse_args_into_dataclasses(
        args=[
            f"--{argument_name}",
            '{"dataset1": {"column_A": "query", "column_B": "document"}}',
        ]
    )
    args = dataclasses[0]
    assert isinstance(args, SentenceTransformerTrainingArguments)
    assert getattr(args, argument_name) == {"dataset1": {"column_A": "query", "column_B": "document"}}
    with pytest.raises(ValueError):
        parser.parse_args_into_dataclasses(
            args=[
                f"--{argument_name}",
                "this is just a string, not a valid JSON object",
            ]
        )


@pytest.mark.parametrize("argument_name", ["router_mapping", "learning_rate_mapping"])
def test_incorrect_string_arguments(argument_name):
    args = SentenceTransformerTrainingArguments(
        **{
            argument_name: '{"dataset1": {"column_A": "query", "column_B": "document"}}',
        }
    )
    assert getattr(args, argument_name) == {"dataset1": {"column_A": "query", "column_B": "document"}}
    with pytest.raises(ValueError):
        args = SentenceTransformerTrainingArguments(
            **{
                argument_name: "this is just a string, not a valid JSON object",
            }
        )


@pytest.mark.parametrize(
    "kwargs, expected_steps",
    [({}, 0), ({"warmup_ratio": 0.1}, 0.1), ({"warmup_steps": 0.1}, 0.1), ({"warmup_steps": 12}, 12)],
)
def test_warmup_arguments(kwargs, expected_steps, caplog):
    args = SentenceTransformerTrainingArguments(**kwargs)
    assert args.warmup_steps == expected_steps
    assert args.warmup_ratio is None
    warnings = [record for record in caplog.records if "warmup_ratio" in record.getMessage()]
    if "warmup_ratio" in kwargs:
        assert len(warnings) == 1
        assert warnings[0].name.startswith("sentence_transformers")
        assert "deprecated" in warnings[0].getMessage()
        assert "warmup_steps" in warnings[0].getMessage()
    else:
        assert not warnings


@pytest.mark.parametrize(
    ["start_method", "kwargs", "expect_warning"],
    [
        ("spawn", {"dataloader_num_workers": 4}, True),
        ("spawn", {"dataloader_num_workers": 4, "dataloader_persistent_workers": True}, False),
        ("spawn", {"dataloader_num_workers": 0}, False),
        ("spawn", {"dataloader_num_workers": 4, "output_dir": "unused"}, False),
        # fork and forkserver workers both inherit already imported modules, so they pay no import cost.
        ("fork", {"dataloader_num_workers": 4}, False),
        ("forkserver", {"dataloader_num_workers": 4}, False),
    ],
)
@pytest.mark.parametrize("explicit_start_method", [True, False])
def test_warns_about_non_persistent_spawned_dataloader_workers(
    start_method, kwargs, expect_warning, explicit_start_method, caplog, monkeypatch
):
    """The warning must not depend on whether the start method was set explicitly or is the platform
    default, so both routes through ``_workers_are_spawned`` are exercised with the same expectations."""
    if explicit_start_method:
        monkeypatch.setattr(multiprocessing, "get_start_method", lambda allow_none=False: start_method)
    else:
        monkeypatch.setattr(multiprocessing, "get_start_method", lambda allow_none=False: None)
        monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: [start_method, "spawn"])

    kwargs = {"output_dir": "test_output_dir", **kwargs}
    with caplog.at_level("WARNING"):
        SentenceTransformerTrainingArguments(**kwargs)

    warnings = [record for record in caplog.records if "dataloader_persistent_workers=True" in record.getMessage()]
    assert bool(warnings) is expect_warning


def test_workers_are_spawned_does_not_lock_in_the_start_method(monkeypatch):
    """Constructing training arguments must never fix the start method, which would make a later
    ``multiprocessing.set_start_method`` call raise."""
    calls = []

    def fake_get_start_method(allow_none=False):
        calls.append(allow_none)
        return None

    monkeypatch.setattr(multiprocessing, "get_start_method", fake_get_start_method)
    SentenceTransformerTrainingArguments(output_dir="test_output_dir", dataloader_num_workers=4)

    assert calls == [True]
