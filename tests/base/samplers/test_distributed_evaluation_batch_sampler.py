from __future__ import annotations

import pytest

from sentence_transformers.base.sampler import (
    DefaultBatchSampler,
    DistributedEvaluationBatchSampler,
    NoDuplicatesBatchSampler,
)

pytest.importorskip("datasets", exc_type=ModuleNotFoundError)
pytest.importorskip("accelerate", exc_type=ModuleNotFoundError)

import torch
from accelerate.data_loader import BatchSamplerShard
from datasets import Dataset


@pytest.mark.parametrize("num_processes", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "texts",
    [
        pytest.param(["a", "b", "c"], id="single_incomplete_batch"),
        pytest.param(list("abcdefgh"), id="complete_batches"),
        pytest.param(list("abcdefghij"), id="last_batch_incomplete"),
        pytest.param(list("abcdefgh") + ["a"] * 5, id="several_incomplete_batches"),
    ],
)
@pytest.mark.parametrize("sampler_class", [DefaultBatchSampler, NoDuplicatesBatchSampler])
def test_all_batches_are_shared_equally(sampler_class, texts: list[str], num_processes: int) -> None:
    dataset = Dataset.from_dict({"text": texts})
    if sampler_class is DefaultBatchSampler:
        dataset = range(len(texts))
    generator = torch.Generator()
    batch_sampler = sampler_class(dataset, batch_size=4, drop_last=False, generator=generator)
    expected_batches = list(batch_sampler)

    sampler = DistributedEvaluationBatchSampler(batch_sampler, num_processes)
    shards = [
        list(BatchSamplerShard(sampler, num_processes, process_index, even_batches=False))
        for process_index in range(num_processes)
    ]

    assert {len(shard) for shard in shards} == {len(sampler) / num_processes}
    assert len(sampler) - len(expected_batches) < num_processes
    # Interleaving the shards restores the original order, followed by the repeated batches
    batches = [batch for step in zip(*shards) for batch in step]
    assert batches[: len(expected_batches)] == expected_batches
    assert all(batch in expected_batches for batch in batches)
