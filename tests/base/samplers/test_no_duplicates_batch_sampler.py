from __future__ import annotations

import importlib.util
import io
import logging
import random
import wave
from itertools import combinations

import numpy as np
import pytest
import torch
from packaging.version import parse as parse_version
from torch.utils.data import ConcatDataset, DataLoader

import sentence_transformers.base.sampler as sampler_module
from sentence_transformers.base.sampler import NoDuplicatesBatchSampler, ProportionalBatchSampler, _sample_value_str

pytest.importorskip("datasets", exc_type=ModuleNotFoundError)

import datasets
from datasets import Audio, Dataset, Features, Value

# datasets < 4.1.0 does not support num_proc=0
PRECOMPUTE_NUM_PROC = 0 if parse_version(datasets.__version__) >= parse_version("4.1.0") else 1


def _wav_bytes(frequency: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        samples = np.sin(2 * np.pi * frequency * np.linspace(0, 0.1, 1600, endpoint=False))
        writer.writeframes((samples * 10_000).astype("<i2").tobytes())
    return buffer.getvalue()


@pytest.fixture
def dummy_dataset() -> Dataset:
    """
    Dummy dataset for testing purposes. The dataset looks as follows:
    {
        "data": [0, 47, 3, 30, 3, ... 2],
        "label": [0, 1, 0, 1, ..., 0, 1],
    }
    """

    # Create a list of two 0's, two 1's, two 2's, ... two 49's. Then shuffle.
    values = [j for i in range(50) for j in (i, i)]
    random.shuffle(values)
    data = {"data": values, "label": [i % 2 for i in range(100)]}
    return Dataset.from_dict(data)


@pytest.fixture
def dummy_duplicates_dataset() -> Dataset:
    """
    Dummy dataset for testing purposes. The dataset looks as follows:
    {
        "anchor": ["anchor_1", "anchor_1", "anchor_1", ... "anchor_2", "anchor_2"],
        "positive": ["positive_1", "positive_1", "positive_1", ... "positive_2", "positive_2"],
    }
    """
    values = [{"anchor": "anchor_1", "positive": "positive_1"}] * 10 + [
        {"anchor": "anchor_2", "positive": "positive_2"}
    ] * 8
    return Dataset.from_list(values)


def is_xxhash_available() -> bool:
    return importlib.util.find_spec("xxhash") is not None


def _reference_no_duplicates_batches(
    dataset: Dataset, batch_size: int, drop_last: bool, seed: int, valid_label_columns: list[str] | None = None
) -> list[list[int]]:
    """Reference implementation of the historical dict-based iteration logic."""
    if label_columns := set(dataset.column_names) & set(valid_label_columns or []):
        dataset = dataset.remove_columns(list(label_columns))

    generator = torch.Generator()
    generator.manual_seed(seed)

    def get_sample_values(index: int) -> set[str]:
        return {str(value) for key, value in dataset[index].items() if key != "dataset_name"}

    def has_overlap(sample_values: set[str], batch_values: set[str]) -> bool:
        return not sample_values.isdisjoint(batch_values)

    remaining_indices = dict.fromkeys(torch.randperm(len(dataset), generator=generator).tolist())
    batches: list[list[int]] = []
    while remaining_indices:
        batch_values: set[str] = set()
        batch_indices: list[int] = []
        for index in remaining_indices:
            sample_values = get_sample_values(index)
            if has_overlap(sample_values, batch_values):
                continue
            batch_indices.append(index)
            if len(batch_indices) == batch_size:
                batches.append(batch_indices)
                break
            batch_values.update(sample_values)
        else:
            if not drop_last:
                batches.append(batch_indices)

        for index in batch_indices:
            del remaining_indices[index]
    return batches


@pytest.mark.parametrize("precompute_hashes", [False, True])
def test_group_by_label_batch_sampler_label_a(dummy_dataset: Dataset, precompute_hashes: bool) -> None:
    batch_size = 10

    sampler_kwargs = {}
    if precompute_hashes:
        if not is_xxhash_available():
            pytest.skip("xxhash not installed")
        sampler_kwargs = {
            "precompute_hashes": True,
            "precompute_num_proc": PRECOMPUTE_NUM_PROC,
            "precompute_batch_size": 10,
        }

    sampler = NoDuplicatesBatchSampler(
        dataset=dummy_dataset,
        batch_size=batch_size,
        drop_last=True,
        valid_label_columns=["label"],
        **sampler_kwargs,
    )

    batches = list(iter(sampler))

    # Assert all batch sizes are correct
    assert all(len(batch) == batch_size for batch in batches)

    # Assert batches contain no duplicate values
    for batch in batches:
        batch_values = [dummy_dataset[i]["data"] for i in batch]
        assert len(batch_values) == len(set(batch_values)), f"Batch {batch} contains duplicate values: {batch_values}"


@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("precompute_hashes", [False, True])
def test_proportional_no_duplicates(
    dummy_duplicates_dataset: Dataset, drop_last: bool, precompute_hashes: bool
) -> None:
    batch_size = 2
    sampler_kwargs = {}
    if precompute_hashes:
        if not is_xxhash_available():
            pytest.skip("xxhash not installed")
        sampler_kwargs = {
            "precompute_hashes": True,
            "precompute_num_proc": PRECOMPUTE_NUM_PROC,
            "precompute_batch_size": 10,
        }
    sampler_1 = NoDuplicatesBatchSampler(
        dataset=dummy_duplicates_dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        valid_label_columns=["anchor"],
        **sampler_kwargs,
    )
    sampler_2 = NoDuplicatesBatchSampler(
        dataset=dummy_duplicates_dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        valid_label_columns=["positive"],
        **sampler_kwargs,
    )

    concat_dataset = ConcatDataset([dummy_duplicates_dataset, dummy_duplicates_dataset])

    batch_sampler = ProportionalBatchSampler(
        concat_dataset, [sampler_1, sampler_2], generator=torch.Generator(), seed=12
    )
    batches = list(iter(batch_sampler))

    if drop_last:
        # Each NoDuplicatesBatchSampler now resamples until it reaches ``__len__`` (#3348),
        # so ProportionalBatchSampler can request the full advertised count from both sides
        # without hitting StopIteration. Notably, we should not crash like reported in #2816.
        assert len(batches) == 18
        # All batches are the same size: 2
        assert all(len(batch) == batch_size for batch in batches)
        assert len(sum(batches, [])) == 36
    else:
        # If we don't drop incomplete batches, we should be able to do 18 batches, and get more data.
        # Note: we don't get all data, because the NoDuplicatesBatchSampler will estimate the number of batches
        # and it would require more (non-complete) batches to get all data.
        assert len(batches) == 18
        assert len(sum(batches, [])) == 34


@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("precompute_hashes", [False, True])
def test_no_duplicates_batch_sampler_matches_reference_algorithm(
    dummy_dataset: Dataset, drop_last: bool, precompute_hashes: bool
) -> None:
    batch_size = 10
    seed = 1337
    valid_label_columns = ["label"]
    sampler_kwargs = {}
    if precompute_hashes:
        if not is_xxhash_available():
            pytest.skip("xxhash not installed")
        sampler_kwargs = {
            "precompute_hashes": True,
            "precompute_num_proc": PRECOMPUTE_NUM_PROC,
            "precompute_batch_size": 10,
        }

    expected_batches = _reference_no_duplicates_batches(
        dataset=dummy_dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        seed=seed,
        valid_label_columns=valid_label_columns,
    )

    sampler = NoDuplicatesBatchSampler(
        dataset=dummy_dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        valid_label_columns=valid_label_columns,
        generator=torch.Generator(),
        seed=seed,
        **sampler_kwargs,
    )

    actual_batches = list(iter(sampler))
    # The first pass must match the historical algorithm. Extra batches may be
    # appended when that pass is shorter than ``__len__`` (#3348 resampling).
    assert actual_batches[: len(expected_batches)] == expected_batches
    assert len(actual_batches) >= len(expected_batches)
    if len(expected_batches) < len(sampler):
        assert len(actual_batches) == len(sampler)


@pytest.mark.parametrize("precompute_hashes", [False, True])
def test_no_duplicates_batch_sampler_resamples_to_match_len(precompute_hashes: bool) -> None:
    # 20 rows, only two distinct pairs, batch_size=2, drop_last=True:
    # a single pass can form at most 8 full [pair_1, pair_2] batches (the leftover
    # pair_1 copies cannot fill a unique batch). ``__len__`` still advertises 10.
    # Resampling must fill the 2-batch shortfall so DataLoader/Trainer step counts match.
    if precompute_hashes:
        if not is_xxhash_available():
            pytest.skip("xxhash not installed")
        sampler_kwargs = {
            "precompute_hashes": True,
            "precompute_num_proc": PRECOMPUTE_NUM_PROC,
            "precompute_batch_size": 10,
        }
    else:
        sampler_kwargs = {}

    dataset = Dataset.from_list(
        [{"anchor": "anchor_1", "positive": "positive_1"}] * 12
        + [{"anchor": "anchor_2", "positive": "positive_2"}] * 8
    )
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=2,
        drop_last=True,
        generator=torch.Generator(),
        seed=0,
        **sampler_kwargs,
    )

    expected_first_pass = _reference_no_duplicates_batches(dataset=dataset, batch_size=2, drop_last=True, seed=0)
    batches = list(iter(sampler))

    assert len(expected_first_pass) == 8
    assert len(sampler) == 10
    assert len(batches) == len(sampler)
    assert all(len(batch) == 2 for batch in batches)
    assert batches[:8] == expected_first_pass
    for batch in batches:
        values = {(dataset[i]["anchor"], dataset[i]["positive"]) for i in batch}
        assert len(values) == len(batch)


def test_no_duplicates_batch_sampler_does_not_truncate_when_first_pass_exceeds_len() -> None:
    # drop_last=False with collisions produces more (smaller) leftover batches than
    # ``__len__``. Those extra batches must still be yielded; only a shortfall is filled.
    dataset = Dataset.from_list(
        [{"anchor": "anchor_1", "positive": "positive_1"}] * 12
        + [{"anchor": "anchor_2", "positive": "positive_2"}] * 8
    )
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=2,
        drop_last=False,
        generator=torch.Generator(),
        seed=0,
    )
    expected_first_pass = _reference_no_duplicates_batches(dataset=dataset, batch_size=2, drop_last=False, seed=0)
    batches = list(iter(sampler))

    assert len(expected_first_pass) > len(sampler)
    assert batches == expected_first_pass


def test_no_duplicates_batch_sampler_unique_data_matches_len_without_resample() -> None:
    dataset = Dataset.from_dict({"text": [f"sentence_{i}" for i in range(10)]})
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=2,
        drop_last=True,
        generator=torch.Generator(),
        seed=0,
    )
    batches = list(iter(sampler))
    assert len(batches) == len(sampler) == 5
    assert sorted(sum(batches, [])) == list(range(10))


def test_no_duplicates_batch_sampler_cannot_form_batch_does_not_loop_forever() -> None:
    # Every row is identical, so a unique batch of size 2 can never be formed.
    # Resampling must stop after a pass that yields nothing, rather than hang.
    dataset = Dataset.from_list([{"anchor": "same", "positive": "same"}] * 10)
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=2,
        drop_last=True,
        generator=torch.Generator(),
        seed=0,
    )
    batches = list(iter(sampler))
    assert batches == []
    assert len(sampler) == 5


def test_no_duplicates_batch_sampler_warns_once_when_resampling(caplog) -> None:
    dataset = Dataset.from_list(
        [{"anchor": "anchor_1", "positive": "positive_1"}] * 12
        + [{"anchor": "anchor_2", "positive": "positive_2"}] * 8
    )
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=2,
        drop_last=True,
        generator=torch.Generator(),
        seed=0,
    )
    with caplog.at_level(logging.WARNING):
        batches = list(iter(sampler))
        sampler.set_epoch(1)
        batches_second_epoch = list(iter(sampler))

    assert len(batches) == len(batches_second_epoch) == len(sampler)
    warnings = [record for record in caplog.records if "repeats from earlier batches" in record.message]
    assert len(warnings) == 1
    assert "8 of the expected 10 batches" in warnings[0].message
    assert "at most 20.0%" in warnings[0].message


def test_no_duplicates_batch_sampler_caps_resample_passes(caplog) -> None:
    # A dominant duplicate value limits every pass to a single unique batch, so filling
    # ``__len__`` would cost one full pass per missing batch. The cap bounds that work
    # and the shortfall is reported instead.
    dataset = Dataset.from_list(
        [{"anchor": "same", "positive": "same"}] * 20
        + [{"anchor": f"unique_{i}", "positive": f"unique_positive_{i}"} for i in range(3)]
    )
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=4,
        drop_last=True,
        generator=torch.Generator(),
        seed=0,
    )
    with caplog.at_level(logging.WARNING):
        batches = list(iter(sampler))

    assert len(sampler) == 5
    assert len(batches) == 1 + sampler_module._MAX_RESAMPLE_PASSES
    assert all(len(batch) == 4 for batch in batches)
    assert f"yielded only {len(batches)} of the expected {len(sampler)} batches" in caplog.text


class _UnprunedSampler(NoDuplicatesBatchSampler):
    """Preserve the original greedy order and scan every leftover batch."""

    def _iter_one_pass(self, get_sample_values, has_overlap):
        order = torch.randperm(len(self.dataset), generator=self.generator, dtype=torch.int32)
        pending = dict.fromkeys(order.tolist())
        while pending:
            batch = []
            keys = set()
            for i in pending:
                values = get_sample_values(i)
                if keys.isdisjoint(values):
                    batch.append(i)
                    keys.update(values)
                    if len(batch) == self.batch_size:
                        break
            for i in batch:
                del pending[i]
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch


def _samplers(dataset, batch_size, drop_last, hashed=True, **kwargs):
    if hashed and not is_xxhash_available():
        pytest.skip("xxhash not installed")
    return [
        cls(
            dataset,
            batch_size,
            drop_last,
            generator=torch.Generator(),
            seed=42,
            precompute_hashes=hashed,
            precompute_num_proc=PRECOMPUTE_NUM_PROC,
            **kwargs,
        )
        for cls in (NoDuplicatesBatchSampler, _UnprunedSampler)
    ]


def _check_epoch(actual, reference):
    batches = list(actual)
    assert batches == list(reference)
    assert torch.equal(actual.generator.get_state(), reference.generator.get_state())
    return batches


@pytest.mark.parametrize("n", range(1, 6))
@pytest.mark.parametrize("drop_last", [False, True])
def test_all_small_conflict_graphs(n: int, drop_last: bool) -> None:
    # Assign a shared key to each edge and pad each row with its own private key.
    edges = list(combinations(range(n), 2))
    dataset = Dataset.from_dict({"id": list(range(n))})
    for size in range(1, n + 2):
        actual, reference = _samplers(dataset, size, drop_last)
        for mask in range(1 << len(edges)):
            keys = np.repeat(np.arange(n, dtype=np.int64)[:, None], max(1, n - 1), axis=1)
            for bit, (i, j) in enumerate(edges):
                if mask & (1 << bit):
                    keys[i, j - 1] = keys[j, i] = n + bit
            actual._row_hashes = reference._row_hashes = keys
            _check_epoch(actual, reference)


@pytest.mark.parametrize("drop_last", [False, True])
def test_identical_rows_skip_only_the_unusable_tail(drop_last: bool) -> None:
    dataset = Dataset.from_dict({"text": ["shared"] * 12})
    actual, reference = _samplers(dataset, 3, drop_last)
    batches = _check_epoch(actual, reference)
    assert len(batches) == (0 if drop_last else len(dataset))

    # Count reads so this test fails if the optimization disappears.
    reads = []

    def read(i):
        reads.append(i)
        return actual._row_hashes[i]

    list(actual._iter_one_pass(read, lambda row, keys: not keys.isdisjoint(row)))
    assert len(reads) == (12 if drop_last else sum(range(1, 13)))


def test_an_incomplete_batch_can_leave_a_full_batch() -> None:
    # The first row blocks both other rows, but those two rows can go together.
    first, left, right = torch.randperm(3, generator=torch.Generator().manual_seed(42), dtype=torch.int32).tolist()
    rows = [None] * 3
    rows[first] = {"a": "x", "b": "y"}
    rows[left] = {"a": "x", "b": "u"}
    rows[right] = {"a": "v", "b": "y"}
    dataset = Dataset.from_list(rows)
    assert _check_epoch(*_samplers(dataset, 2, False)) == [[first], [left, right]]
    assert _check_epoch(*_samplers(dataset, 2, True)) == [[left, right]]


@pytest.mark.parametrize("drop_last", [False, True])
def test_rows_without_keys(drop_last: bool) -> None:
    dataset = Dataset.from_dict({"dataset_name": ["ignored"] * 7})
    batches = _check_epoch(*_samplers(dataset, 3, drop_last))
    assert list(map(len, batches)) == ([3, 3] if drop_last else [3, 3, 1])


def test_empty_string_is_a_shared_key() -> None:
    dataset = Dataset.from_dict({"anchor": ["", "b", ""], "positive": ["a", "", "c"]})
    assert _check_epoch(*_samplers(dataset, 2, True)) == []


def test_unhashed_rows_can_change_between_scans() -> None:
    def dataset():
        seen = set()

        def transform(batch):
            values = [i if i in seen else -1 for i in batch["id"]]
            seen.update(batch["id"])
            return {"value": values}

        return Dataset.from_dict({"id": list(range(3))}).with_transform(transform)

    # Each row has the same value on its first read and a distinct value on its next read.
    actual, reference = _samplers(dataset(), 2, True, hashed=False)
    reference.dataset = dataset()
    order = torch.randperm(3, generator=torch.Generator().manual_seed(42), dtype=torch.int32)
    assert _check_epoch(actual, reference) == [order[1:].tolist()]


def test_short_pass_still_uses_the_resampling_budget() -> None:
    # Only one full batch fits per pass. The advertised length exceeds the pass budget.
    dataset = Dataset.from_dict({"text": ["rare"] + ["common"] * 9})
    actual, reference = _samplers(dataset, 2, True)
    batches = _check_epoch(actual, reference)
    assert len(batches) == 1 + sampler_module._MAX_RESAMPLE_PASSES < len(actual)
    assert all(0 in batch for batch in batches)
    generator = torch.Generator().manual_seed(42)
    for _ in range(1 + sampler_module._MAX_RESAMPLE_PASSES):
        torch.randperm(len(dataset), generator=generator, dtype=torch.int32)
    assert torch.equal(actual.generator.get_state(), generator.get_state())


@pytest.mark.parametrize("hashed", [False, True])
@pytest.mark.parametrize("drop_last", [False, True])
def test_dataloader_replays_multicolumn_epochs(hashed: bool, drop_last: bool) -> None:
    dataset = Dataset.from_dict(
        {
            "id": list(range(16)),
            "anchor": ["x", "y", "z", "x"] * 4,
            "positive": ["a", "x", "c", "d"] * 4,
            "negative": ["c", "e", "b", "d"] * 4,
        }
    )
    actual, reference = _samplers(dataset, 2, drop_last, hashed, valid_label_columns=["id"])
    loaders = [
        DataLoader(dataset, batch_sampler=sampler, generator=torch.Generator().manual_seed(7))
        for sampler in (actual, reference)
    ]
    for epoch in (0, 1, 3, 0):
        actual.set_epoch(epoch)
        reference.set_epoch(epoch)
        left, right = [[batch["id"].tolist() for batch in loader] for loader in loaders]
        assert left == right
        assert torch.equal(actual.generator.get_state(), reference.generator.get_state())
        assert torch.equal(loaders[0].generator.get_state(), loaders[1].generator.get_state())


@pytest.mark.skipif(not is_xxhash_available(), reason="xxhash not installed")
def test_no_duplicates_batch_sampler_precomputed_hashes_are_int64(dummy_dataset: Dataset) -> None:
    sampler = NoDuplicatesBatchSampler(
        dataset=dummy_dataset,
        batch_size=10,
        drop_last=True,
        valid_label_columns=["label"],
        precompute_hashes=True,
        precompute_num_proc=PRECOMPUTE_NUM_PROC,
        precompute_batch_size=10,
    )
    sampler._build_hashes()

    assert sampler._row_hashes is not None
    assert sampler._row_hashes.dtype == np.int64


@pytest.mark.skipif(not is_xxhash_available(), reason="xxhash not installed")
def test_no_duplicates_batch_sampler_list_values_match_between_hash_and_non_hash() -> None:
    # This shape intentionally creates cross-column overlap:
    # row0 has list value ["a", "b"], row1 has scalar "a" in another column.
    # Hash/non-hash modes must still produce identical batching decisions.
    dataset = Dataset.from_list(
        [
            {"anchor": ["a", "b"], "positive": "p0"},
            {"anchor": ["c", "d"], "positive": "a"},
        ]
    )

    sampler_kwargs = {
        "dataset": dataset,
        "batch_size": 2,
        "drop_last": False,
        "generator": torch.Generator(),
        "seed": 1337,
    }
    default_sampler = NoDuplicatesBatchSampler(**sampler_kwargs)
    hashed_sampler = NoDuplicatesBatchSampler(
        **sampler_kwargs,
        precompute_hashes=True,
        precompute_num_proc=PRECOMPUTE_NUM_PROC,
        precompute_batch_size=2,
    )

    default_batches = list(iter(default_sampler))
    hashed_batches = list(iter(hashed_sampler))

    assert hashed_batches == default_batches
    assert len(default_batches) == 1
    assert len(default_batches[0]) == 2


@pytest.mark.parametrize("precompute_hashes", [False, True])
def test_no_duplicates_batch_sampler_deduplicates_images(precompute_hashes: bool) -> None:
    # PIL images stringify to a fresh object address on every dataset access, so without
    # content digests every image row looks unique and the dedup silently no-ops.
    pil_image = pytest.importorskip("PIL.Image")
    sampler_kwargs = {}
    if precompute_hashes:
        if not is_xxhash_available():
            pytest.skip("xxhash not installed")
        sampler_kwargs = {
            "precompute_hashes": True,
            "precompute_num_proc": PRECOMPUTE_NUM_PROC,
            "precompute_batch_size": 10,
        }

    images = [pil_image.new("RGB", (4, 4), color) for color in ("red", "green", "blue", "yellow")]
    dataset = Dataset.from_dict(
        {"query": [f"query_{i}" for i in range(16)], "image": [images[i % 4] for i in range(16)]}
    )
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=8,
        drop_last=False,
        generator=torch.Generator(),
        seed=0,
        **sampler_kwargs,
    )

    batches = list(iter(sampler))

    assert sum(len(batch) for batch in batches) == 16
    for batch in batches:
        # Only 4 unique images exist, so a batch of 8 must stop at 4 distinct rows.
        assert len(batch) == 4
        pixels = {dataset[i]["image"].tobytes() for i in batch}
        assert len(pixels) == len(batch)


@pytest.mark.parametrize("precompute_hashes", [False, True])
def test_no_duplicates_batch_sampler_deduplicates_audio(precompute_hashes: bool) -> None:
    # Audio / Video features return torchcodec decoders whose pickle embeds a torch storage key
    # taken from the object address, so digesting the decoder itself is fresh on every access.
    pytest.importorskip("torchcodec")
    sampler_kwargs = {}
    if precompute_hashes:
        if not is_xxhash_available():
            pytest.skip("xxhash not installed")
        sampler_kwargs = {
            "precompute_hashes": True,
            "precompute_num_proc": PRECOMPUTE_NUM_PROC,
            "precompute_batch_size": 10,
        }

    clips = [_wav_bytes(frequency) for frequency in (440, 660, 880, 1100)]
    dataset = Dataset.from_dict(
        {
            "query": [f"query_{i}" for i in range(16)],
            "audio": [{"bytes": clips[i % 4], "path": None} for i in range(16)],
        },
        features=Features({"query": Value("string"), "audio": Audio()}),
    )
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=8,
        drop_last=False,
        generator=torch.Generator(),
        seed=0,
        **sampler_kwargs,
    )

    batches = list(iter(sampler))

    assert sum(len(batch) for batch in batches) == 16
    for batch in batches:
        # Only 4 unique clips exist, so a batch of 8 must stop at 4 distinct rows.
        assert len(batch) == 4


def test_sample_value_str_decoder_digest_is_stable_across_accesses() -> None:
    # The decoder is rebuilt per access, so its digest must come from the encoded source it wraps.
    pytest.importorskip("torchcodec")
    dataset = Dataset.from_dict(
        {"audio": [{"bytes": _wav_bytes(440), "path": None}, {"bytes": _wav_bytes(880), "path": None}]},
        features=Features({"audio": Audio()}),
    )
    assert _sample_value_str(dataset[0]["audio"]) == _sample_value_str(dataset[0]["audio"])
    assert _sample_value_str(dataset[0]["audio"]) != _sample_value_str(dataset[1]["audio"])


def test_sample_value_str_plain_values_keep_str() -> None:
    # The historical text/number dedup keys must stay byte-identical.
    assert _sample_value_str("a sentence") == "a sentence"
    assert _sample_value_str(5) == "5"
    assert _sample_value_str(["a", "b"]) == str(["a", "b"])
    assert _sample_value_str([1.0, 0.5]) == str([1.0, 0.5])


def test_sample_value_str_numpy_scalars_match_python_scalars() -> None:
    # Every value went through str() before this function existed, so numpy scalars shared a key
    # with their python counterparts. Arrays stay on the digest path.
    assert _sample_value_str(np.int64(5)) == _sample_value_str(5)
    assert _sample_value_str(np.float64(0.5)) == _sample_value_str(0.5)
    assert _sample_value_str(np.bool_(True)) == _sample_value_str(True)
    assert _sample_value_str(np.arange(3)) != str(np.arange(3))


def test_sample_value_str_digests_object_content() -> None:
    # str() of a large array is truncated to its head and tail, so distinct arrays could collide.
    # Content digests keep equal content equal and distinct content distinct.
    same_a = np.arange(10_000)
    same_b = np.arange(10_000)
    different = np.arange(10_000)
    different[5_000] = -1
    assert str(same_a) == str(different)
    assert _sample_value_str(same_a) == _sample_value_str(same_b)
    assert _sample_value_str(same_a) != _sample_value_str(different)


def test_sample_value_str_unpicklable_falls_back_to_str() -> None:
    unpicklable = lambda: None  # noqa: E731
    assert _sample_value_str(unpicklable) == str(unpicklable)


def test_no_duplicates_batch_sampler_uses_int64_indices_when_int32_range_is_exceeded(
    dummy_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate "too many rows for int32" without allocating a huge dataset.
    real_iinfo = sampler_module.np.iinfo

    class _FakeIInfo:
        def __init__(self, max_value: int) -> None:
            self.max = max_value

    def fake_iinfo(dtype):
        if dtype is np.int32:
            return _FakeIInfo(max_value=8)
        return real_iinfo(dtype)

    captured_dtypes: dict[str, object] = {}
    real_randperm = sampler_module.torch.randperm

    def fake_randperm(*args, **kwargs):
        # Capture dtype selected for shuffled row indices.
        captured_dtypes["index_dtype"] = kwargs.get("dtype")
        return real_randperm(*args, **kwargs)

    monkeypatch.setattr(sampler_module.np, "iinfo", fake_iinfo)
    monkeypatch.setattr(sampler_module.torch, "randperm", fake_randperm)

    sampler = NoDuplicatesBatchSampler(
        dataset=dummy_dataset,
        batch_size=10,
        drop_last=True,
        valid_label_columns=["label"],
        generator=torch.Generator(),
        seed=123,
    )
    _ = list(iter(sampler))

    assert captured_dtypes["index_dtype"] == torch.int64
