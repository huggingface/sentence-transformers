from __future__ import annotations

import importlib.util
import io
import logging
import random
import wave
from unittest.mock import patch

import numpy as np
import pytest
import torch
from packaging.version import parse as parse_version
from torch.utils.data import ConcatDataset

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


@pytest.mark.skipif(not is_xxhash_available(), reason="xxhash not installed")
def test_no_duplicates_batch_sampler_scans_identical_hashes_once() -> None:
    dataset = Dataset.from_dict({"text": ["shared"] * 12})
    sampler = NoDuplicatesBatchSampler(
        dataset, batch_size=3, drop_last=True, precompute_hashes=True, precompute_num_proc=PRECOMPUTE_NUM_PROC
    )
    sampler._build_hashes()
    row_hashes = sampler._row_hashes
    with patch.object(sampler, "_row_hashes") as hashes:
        hashes.__getitem__.side_effect = row_hashes.__getitem__
        assert list(sampler) == []
        assert hashes.__getitem__.call_count == len(dataset)


@pytest.mark.skipif(not is_xxhash_available(), reason="xxhash not installed")
def test_no_duplicates_batch_sampler_can_fill_a_batch_after_an_incomplete_one() -> None:
    # The first row blocks both other rows, but those two rows can go together.
    dataset = Dataset.from_dict({"anchor": ["x", "x", "v"], "positive": ["y", "u", "y"]})
    sampler = NoDuplicatesBatchSampler(
        dataset, batch_size=2, drop_last=True, precompute_hashes=True, precompute_num_proc=PRECOMPUTE_NUM_PROC
    )
    with patch.object(torch, "randperm", return_value=torch.arange(3)):
        assert list(sampler) == [[1, 2]]


def test_no_duplicates_batch_sampler_unhashed_rows_can_change_between_scans() -> None:
    seen = set()

    def transform(batch):
        values = [i if i in seen else -1 for i in batch["id"]]
        seen.update(batch["id"])
        return {"value": values}

    dataset = Dataset.from_dict({"id": [0, 1, 2]}).with_transform(transform)
    sampler = NoDuplicatesBatchSampler(dataset, batch_size=2, drop_last=True)
    assert [len(batch) for batch in sampler] == [2]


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


@pytest.mark.parametrize("dataset_format", [None, "torch"])
@pytest.mark.parametrize("precompute_hashes", [False, True])
def test_no_duplicates_batch_sampler_deduplicates_images(precompute_hashes: bool, dataset_format: str | None) -> None:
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
    ).with_format(dataset_format)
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
        pixels = {np.asarray(dataset[i]["image"]).tobytes() for i in batch}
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


def test_sample_value_str_uses_tensor_content() -> None:
    images = torch.zeros(2, 32, 32, dtype=torch.bfloat16)
    images[1, 12, 16] = 1
    image = images[1].T
    assert _sample_value_str(image) == _sample_value_str(image.contiguous())
    assert _sample_value_str(image) != _sample_value_str(images[0].T)
    assert _sample_value_str(image) != _sample_value_str(image.flatten())
    assert _sample_value_str(image) != _sample_value_str(image.view(torch.int16))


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


@pytest.mark.parametrize("precompute_hashes", [False, True])
@pytest.mark.parametrize("label", [None, "stored", "added"])
def test_no_duplicates_batch_sampler_uses_transformed_columns(label: str | None, precompute_hashes: bool) -> None:
    if precompute_hashes and not is_xxhash_available():
        pytest.skip("xxhash not installed")

    # Every text occurs twice, but only the transform turns the ids into texts.
    dataset = Dataset.from_dict({"text_id": [i % 8 for i in range(16)], "score": [1.0] * 16})

    def transform(batch: dict) -> dict:
        output = {"text": [f"text {text_id}" for text_id in batch["text_id"]]}
        if label == "stored":
            output["score"] = batch["score"]
        elif label == "added":
            output["label"] = [1.0] * len(batch["text_id"])
        return output

    dataset.set_transform(transform)
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=4,
        drop_last=False,
        valid_label_columns=["label", "score"],
        generator=torch.Generator(),
        precompute_hashes=precompute_hashes,
        precompute_num_proc=PRECOMPUTE_NUM_PROC,
    )

    batches = list(sampler)

    assert sorted(index for batch in batches for index in batch) == list(range(16))
    # Equal labels are not duplicates, equal texts are.
    assert max(len(batch) for batch in batches) == 4
    for batch in batches:
        texts = dataset[batch]["text"]
        assert len(set(texts)) == len(texts)


@pytest.mark.parametrize("precompute_hashes", [False, True])
def test_no_duplicates_batch_sampler_compares_columns_next_to_a_transform(precompute_hashes: bool) -> None:
    if precompute_hashes and not is_xxhash_available():
        pytest.skip("xxhash not installed")

    # The transform only gets the ids, and output_all_columns adds the positives to its output.
    dataset = Dataset.from_dict({"id": list(range(16)), "positive": [f"text {i % 8}" for i in range(16)]})
    dataset.set_transform(
        lambda batch: {"anchor": [f"anchor {i}" for i in batch["id"]]}, columns=["id"], output_all_columns=True
    )
    sampler = NoDuplicatesBatchSampler(
        dataset=dataset,
        batch_size=4,
        drop_last=False,
        generator=torch.Generator(),
        precompute_hashes=precompute_hashes,
        precompute_num_proc=PRECOMPUTE_NUM_PROC,
    )

    batches = list(sampler)

    assert sorted(index for batch in batches for index in batch) == list(range(16))
    for batch in batches:
        assert len({index % 8 for index in batch}) == len(batch)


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
