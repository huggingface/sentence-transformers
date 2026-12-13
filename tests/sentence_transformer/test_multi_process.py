from __future__ import annotations

import os
import queue
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.util.environment import get_device_count
from tests.utils import CrashingModel

# These tests fail if optimum.intel.openvino is imported, because openvinotoolkit/nncf
# patches torch._C._nn.gelu in a way that breaks pickling. As a result, we may have issues
# when running both backend tests and multi-process tests in the same session.


def test_encode_rejects_concurrent_calls_to_the_same_pool() -> None:
    model = SentenceTransformer(modules=[torch.nn.Identity()], device="cpu")
    waiting_for_result, release_result = Event(), Event()

    class HeldResults(queue.Queue):
        def get(self, *args, **kwargs):
            if not waiting_for_result.is_set():
                waiting_for_result.set()
                assert release_result.wait(timeout=10)
            return super().get(*args, **kwargs)

    pool = {"input": queue.Queue(), "output": HeldResults(), "processes": [None]}
    pool["output"].put([0, torch.tensor([[1.0]])])
    pool["output"].put([0, torch.tensor([[2.0]])])
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(model.encode, ["first"], pool=pool)
        try:
            assert waiting_for_result.wait(timeout=10)
            with pytest.raises(RuntimeError, match="already in use"):
                model.encode(["second"], pool=pool)
            assert pool["input"].qsize() == 1
        finally:
            release_result.set()
        np.testing.assert_array_equal(first.result(timeout=10), [[1.0]])

    result = model.encode(["second"], pool=pool)
    np.testing.assert_array_equal(result, [[2.0]])


@pytest.mark.parametrize("failed_worker", [0, 1])
@pytest.mark.parametrize("failure_stage", ["create", "start"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_multi_process_pool_cleans_up_after_startup_failure(
    monkeypatch, failed_worker, failure_stage, error_type
) -> None:
    model = SentenceTransformer(modules=[torch.nn.Identity()], device="cpu")
    input_queue, output_queue = Mock(), Mock()
    context = Mock()
    context.Queue.side_effect = [input_queue, output_queue]
    workers = [Mock(), Mock()]
    error = error_type("startup failed")
    if failure_stage == "create":
        context.Process.side_effect = workers[:failed_worker] + [error]
    else:
        context.Process.side_effect = workers
        workers[failed_worker].start.side_effect = error
    monkeypatch.setattr(torch.multiprocessing, "get_context", lambda method: context)

    with pytest.raises(error_type, match="startup failed"):
        model.start_multi_process_pool(["cpu", "cpu"])

    for worker in workers[:failed_worker]:
        worker.terminate.assert_called_once_with()
        worker.join.assert_called_once_with()
        worker.close.assert_called_once_with()
    for worker in workers[failed_worker:]:
        worker.terminate.assert_not_called()
    input_queue.close.assert_called_once_with()
    output_queue.close.assert_called_once_with()


@pytest.mark.parametrize("unpicklable", (False, True))
def test_multi_process_worker_reports_encode_failure(unpicklable: bool) -> None:
    ctx = torch.multiprocessing.get_context("spawn")
    input_queue = ctx.Queue()
    output_queue = ctx.Queue()
    input_queue.put([0, ["text"], {}])
    process = ctx.Process(
        target=SentenceTransformer._multi_process_worker,
        args=("cpu", CrashingModel(unpicklable=unpicklable), input_queue, output_queue),
        daemon=True,
    )
    process.start()
    try:
        chunk_id, result = output_queue.get(timeout=60)
    except queue.Empty:
        pytest.fail("the worker did not report the failure, so _multi_process would block forever")
    finally:
        process.terminate()
        process.join(timeout=10)

    assert chunk_id == 0
    assert isinstance(result, Exception)
    assert "simulated worker crash" in str(result)
    # The replacement for an exception that could not be pickled carries the worker-side frames
    if unpicklable:
        assert "in _crash" in str(result)


def test_multi_process_raises_reported_worker_failure() -> None:
    # _multi_process only reaches self when it has to create or tear down the pool itself, which a
    # caller-provided pool skips, so plain queues and an uninitialized model are enough here.
    pool = {"input": queue.Queue(), "output": queue.Queue(), "processes": [None]}
    pool["output"].put([0, [[0.0]]])
    pool["output"].put([1, RuntimeError("simulated worker crash")])

    with pytest.raises(RuntimeError, match="simulated worker crash"):
        SentenceTransformer._multi_process(
            SentenceTransformer.__new__(SentenceTransformer),
            inputs=["ok", "poison"],
            pool=pool,
            chunk_size=1,
            show_progress_bar=False,
        )


@pytest.mark.slow
@pytest.mark.parametrize("normalize_embeddings", (False, True))
@pytest.mark.parametrize("prompt_name", (None, "retrieval"))
def test_encode_multi_process(
    stsb_bert_tiny_model: SentenceTransformer, normalize_embeddings: bool, prompt_name: str | None
) -> None:
    model = stsb_bert_tiny_model
    model.prompts = {"retrieval": "Represent this sentence for searching relevant passages: "}
    sentences = [f"This is sentence {i}" for i in range(40)]

    # Start the multi-process pool on e.g. two CPU devices & compute the embeddings using the pool
    pool = model.start_multi_process_pool(["cpu", "cpu"])
    emb = model.encode(
        sentences, normalize_embeddings=normalize_embeddings, prompt_name=prompt_name, pool=pool, chunk_size=10
    )
    model.stop_multi_process_pool(pool)
    assert emb.shape == (len(sentences), 128)

    # Make sure the embeddings aren't just all 0
    assert emb.sum() != 0.0

    # Compare against normal embeddings
    emb_normal = model.encode(sentences, normalize_embeddings=normalize_embeddings, prompt_name=prompt_name)
    diff = np.max(np.abs(emb - emb_normal))
    assert diff < 0.001

    # Ensure that after normalizing, the means are all almost 0, and otherwise not
    assert np.all(np.abs(emb.mean(1)) < 0.01) == normalize_embeddings


@pytest.mark.slow
def test_multi_process_encode_same_as_standard_encode(inference_device: str):
    model = SentenceTransformer("sentence-transformers-testing/stsb-bert-tiny-safetensors", device="cpu")
    # Test that multi-process encoding gives the same result as standard encoding
    texts = ["First sentence.", "Second sentence.", "Third sentence."] * 5

    # Standard encode
    embeddings_standard = model.encode(texts, device="cpu")

    if inference_device == "cpu":
        devices = ["cpu"] * 2
    else:
        count = get_device_count(inference_device)
        # Spread up to four workers across the visible devices.
        devices = [f"{inference_device}:{i}" for i in range(0, count, max(1, count // 4))][:4]
    pool = model.start_multi_process_pool(devices)
    try:
        embeddings_multi = model.encode(texts, pool=pool, chunk_size=2, batch_size=2)
    finally:
        model.stop_multi_process_pool(pool)

    # Should produce the same embeddings. TPU workers start with TorchTPU's default bfloat16 matmul precision.
    atol = {"neuron": 1e-3, "tpu": 3e-2}.get(inference_device, 1e-6)
    np.testing.assert_allclose(embeddings_standard, embeddings_multi, atol=atol, rtol=1e-5)


@pytest.mark.slow
def test_multi_process_pool(stsb_bert_tiny_model: SentenceTransformer):
    # Test the start_multi_process_pool and stop_multi_process_pool functions
    model = stsb_bert_tiny_model
    texts = ["First sentence.", "Second sentence.", "Third sentence."] * 5

    # Standard encode
    embeddings_standard = model.encode(texts)

    pool = model.start_multi_process_pool(["cpu"] * 2)
    try:
        # Encode using the pool
        embeddings_multi = model.encode(texts, pool=pool)

    finally:
        model.stop_multi_process_pool(pool)

    # Should be numpy array with correct shape and the same embeddings
    assert isinstance(embeddings_multi, np.ndarray)
    assert embeddings_multi.shape == (len(texts), model.get_embedding_dimension())
    assert np.allclose(embeddings_standard, embeddings_multi, atol=1e-6)


@pytest.mark.slow
def test_multi_process_with_args(stsb_bert_tiny_model: SentenceTransformer):
    # Test multi-process encoding with various arguments
    model = stsb_bert_tiny_model
    texts = ["First sentence.", "Second sentence."]

    # Create a pool
    pool = model.start_multi_process_pool(["cpu"] * 2)

    try:
        # Test with normalize_embeddings and convert_to_tensor
        embeddings = model.encode(texts, pool=pool, normalize_embeddings=True, convert_to_tensor=True)

        # Should be a tensor with normalized vectors
        assert isinstance(embeddings, torch.Tensor)
        # Verify that embeddings are normalized (unit vectors) when normalize_embeddings=True
        norm = torch.norm(embeddings, p=2, dim=1)
        assert torch.allclose(norm, torch.ones_like(norm), atol=1e-6)

        # Test with precision options
        embeddings_int8 = model.encode(texts, pool=pool, precision="int8")

        # Should be quantized
        assert embeddings_int8.dtype == np.int8
    finally:
        model.stop_multi_process_pool(pool)


@pytest.mark.slow
def test_multi_process_int8_matches_single_process(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """int8/uint8 calibration ranges are computed from the batch: quantizing per worker chunk would
    give different buckets, so the pool path must quantize once after merging."""
    model = stsb_bert_tiny_model
    texts = [f"This is sentence number {i}, about topic {i % 3}." for i in range(16)]

    direct = model.encode(texts, precision="int8")
    # chunk_size=4 forces multiple chunks per worker, so per-chunk calibration would show up.
    pooled = model.encode(texts, precision="int8", device=["cpu"] * 2, chunk_size=4)

    assert isinstance(pooled, np.ndarray)
    assert pooled.dtype == direct.dtype
    # Chunking changes batch composition, so values on a bucket edge can flip by 1 from float
    # rounding. Per-chunk calibration (the bug this guards against) is off by many buckets.
    assert np.abs(direct.astype(np.int64) - pooled.astype(np.int64)).max() <= 1

    # quantize_embeddings returns numpy: the requested tensor output must be restored.
    pooled_tensor = model.encode(texts, precision="int8", device=["cpu"] * 2, chunk_size=4, convert_to_tensor=True)
    assert isinstance(pooled_tensor, torch.Tensor)
    assert pooled_tensor.dtype == torch.int8


@pytest.mark.slow
def test_multi_process_output_values(stsb_bert_tiny_model: SentenceTransformer):
    # Test that different output_value options work with multi-process
    model = stsb_bert_tiny_model
    texts = ["First sentence.", "Second sentence."]

    # Regular encoding with output_value=None
    embeddings_standard = model.encode(texts, output_value=None)

    # Multi-process encoding with output_value=None
    embeddings_multi = model.encode(texts, device=["cpu"] * 2, output_value=None)

    # Both should return a list of dictionaries
    assert isinstance(embeddings_standard, list)
    assert isinstance(embeddings_multi, list)
    assert isinstance(embeddings_standard[0], dict)
    assert isinstance(embeddings_multi[0], dict)
    assert "sentence_embedding" in embeddings_standard[0]
    assert "sentence_embedding" in embeddings_multi[0]

    # Make sure the sentence embeddings match
    for i in range(len(texts)):
        assert torch.allclose(
            embeddings_standard[i]["sentence_embedding"].cpu(),
            embeddings_multi[i]["sentence_embedding"],
            atol=1e-6,
        )


@pytest.mark.slow
def test_multi_process_chunk_size(stsb_bert_tiny_model: SentenceTransformer):
    # Test explicit chunk_size parameter
    model = stsb_bert_tiny_model
    texts = ["First sentence.", "Second sentence.", "Third sentence."] * 10

    # Test with explicit chunk size
    embeddings = model.encode(texts, device=["cpu"] * 2, chunk_size=5)

    # Should produce correct embeddings
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (len(texts), model.get_embedding_dimension())


@pytest.mark.slow
def test_multi_process_with_prompt(stsb_bert_tiny_model: SentenceTransformer):
    # Test multi-process encoding with prompts
    model = stsb_bert_tiny_model
    model.prompts = {"retrieval": "Represent this sentence for searching relevant passages: "}
    texts = ["First sentence.", "Second sentence."] * 5

    standard_embeddings = model.encode(texts, prompt_name="retrieval", normalize_embeddings=True)

    # Create a pool
    pool = model.start_multi_process_pool(["cpu"] * 2)

    try:
        # Encode with prompt
        multi_embeddings = model.encode(texts, pool=pool, prompt_name="retrieval", normalize_embeddings=True)
    finally:
        model.stop_multi_process_pool(pool)

    # Should be a numpy array with correct shape
    assert isinstance(multi_embeddings, np.ndarray)
    assert multi_embeddings.shape == (len(texts), 128)

    # Verify normalization
    norm = np.linalg.norm(multi_embeddings, axis=1)
    assert np.allclose(norm, 1.0, atol=1e-6)

    # Compare with standard encoding
    assert np.allclose(standard_embeddings, multi_embeddings, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("convert_to_tensor", [True, False])
@pytest.mark.parametrize("convert_to_numpy", [True, False])
@pytest.mark.parametrize("output_value", [None, "sentence_embedding", "token_embeddings"])
def test_multi_process_with_empty_texts(
    stsb_bert_tiny_model: SentenceTransformer,
    convert_to_tensor: bool,
    convert_to_numpy: bool,
    output_value: str | None,
):
    # Test encoding with empty texts
    model = stsb_bert_tiny_model
    texts = []

    # Encode with empty texts
    standard_embeddings = model.encode(
        texts, convert_to_tensor=convert_to_tensor, convert_to_numpy=convert_to_numpy, output_value=output_value
    )
    multi_embeddings = model.encode(
        texts,
        device=["cpu"] * 2,
        convert_to_tensor=convert_to_tensor,
        convert_to_numpy=convert_to_numpy,
        output_value=output_value,
    )

    # Should return empty arrays, identical types as without multi-processing
    assert type(standard_embeddings) is type(multi_embeddings)
    assert len(standard_embeddings) == 0
    assert len(multi_embeddings) == 0


@pytest.mark.slow
@pytest.mark.parametrize("convert_to_tensor", [True, False])
@pytest.mark.parametrize("convert_to_numpy", [True, False])
@pytest.mark.parametrize("output_value", [None, "sentence_embedding", "token_embeddings"])
def test_multi_process_with_one_single_string(
    stsb_bert_tiny_model: SentenceTransformer,
    convert_to_tensor: bool,
    convert_to_numpy: bool,
    output_value: str | None,
):
    # Test encoding with a single text
    model = stsb_bert_tiny_model
    texts = "This is a single sentence."

    # Encode with single text
    standard_embeddings = model.encode(
        texts, convert_to_tensor=convert_to_tensor, convert_to_numpy=convert_to_numpy, output_value=output_value
    )
    multi_embeddings = model.encode(
        texts,
        device=["cpu"] * 2,
        convert_to_tensor=convert_to_tensor,
        convert_to_numpy=convert_to_numpy,
        output_value=output_value,
    )

    # Assert that the embeddings are the same type and shape
    assert type(standard_embeddings) is type(multi_embeddings)
    if isinstance(standard_embeddings, (np.ndarray, torch.Tensor)):
        assert standard_embeddings.shape == multi_embeddings.shape
    else:
        assert len(standard_embeddings) == len(multi_embeddings)
        # Check that dictionary items are the same
        if isinstance(standard_embeddings, dict):
            assert standard_embeddings.keys() == multi_embeddings.keys()
            for key in standard_embeddings:
                if isinstance(standard_embeddings[key], torch.Tensor):
                    assert torch.allclose(standard_embeddings[key].cpu(), multi_embeddings[key], atol=1e-5)
                elif isinstance(standard_embeddings[key], np.ndarray):
                    assert np.allclose(standard_embeddings[key], multi_embeddings[key], atol=1e-5)
                else:
                    assert standard_embeddings[key] == multi_embeddings[key]
        elif isinstance(standard_embeddings, list) and len(standard_embeddings) > 0:
            for std_item, multi_item in zip(standard_embeddings, multi_embeddings):
                assert set(std_item.keys()) == set(multi_item.keys())
                for key in std_item:
                    if isinstance(std_item[key], torch.Tensor):
                        assert torch.allclose(std_item[key].cpu(), multi_item[key], atol=1e-5)
                    elif isinstance(std_item[key], np.ndarray):
                        assert np.allclose(std_item[key], multi_item[key], atol=1e-5)
                    else:
                        assert std_item[key] == multi_item[key]


@pytest.mark.slow
def test_multi_process_more_workers_than_texts(stsb_bert_tiny_model: SentenceTransformer):
    # Test with more workers than texts
    model = stsb_bert_tiny_model
    texts = ["First sentence.", "Second sentence."]

    embeddings = model.encode(texts, device=["cpu"] * 3)

    # Should be numpy array with correct shape
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (len(texts), model.get_embedding_dimension())


@pytest.mark.slow
def test_multi_process_with_large_chunk_size(stsb_bert_tiny_model: SentenceTransformer):
    # Test with a large chunk size
    model = stsb_bert_tiny_model
    texts = ["First sentence.", "Second sentence."] * 10  # 20 sentences

    # Use a large chunk size
    embeddings = model.encode(texts, device=["cpu"] * 2, chunk_size=30)

    # Should produce correct embeddings
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (len(texts), model.get_embedding_dimension())


@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA must be available to experiment with 2 separate devices"
)
def test_multi_process_output_tensors_two_devices(stsb_bert_tiny_model: SentenceTransformer):
    # Test with two separate devices
    model = stsb_bert_tiny_model
    texts = ["First sentence.", "Second sentence."]

    # Ensure that embeddings are moved to CPU so they can be concatenated
    embeddings = model.encode(texts, device=["cpu", "cuda"], convert_to_tensor=True)
    assert isinstance(embeddings, torch.Tensor)
    assert embeddings.device.type == "cpu"
    assert embeddings.shape == (len(texts), model.get_embedding_dimension())

    # But the default is still just numpy
    embeddings = model.encode(texts, device=["cpu", "cuda"])
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (len(texts), model.get_embedding_dimension())

    # The two list-shaped results make the same trip, and a device tensor would only stay readable
    # for as long as the worker that produced it is alive
    embeddings = model.encode(texts, device=["cpu", "cuda"], convert_to_numpy=False, convert_to_tensor=False)
    assert isinstance(embeddings, list)
    assert len(embeddings) == len(texts)
    assert all(emb.device.type == "cpu" for emb in embeddings)

    features = model.encode(texts, device=["cpu", "cuda"], output_value=None)
    assert len(features) == len(texts)
    for feature in features:
        assert all(value.device.type == "cpu" for value in feature.values() if isinstance(value, torch.Tensor))


def test_multi_process_pool_selects_all_xpus(monkeypatch) -> None:
    model = SentenceTransformer(modules=[torch.nn.Identity()], device="cpu")
    context = Mock()
    monkeypatch.setattr(model, "get_device_name", lambda: "xpu")
    monkeypatch.setattr(torch, "xpu", Mock(device_count=lambda: 2), raising=False)
    monkeypatch.setattr(torch.multiprocessing, "get_context", lambda method: context)

    model.start_multi_process_pool()

    assert [call.kwargs["args"][0] for call in context.Process.call_args_list] == ["xpu:0", "xpu:1"]


def _mock_tpu_pool_context(monkeypatch: pytest.MonkeyPatch, device_count: int = 4, initialized: bool = False):
    """Mock TorchTPU and the spawn context, recording the TPU visibility each worker is started with."""
    monkeypatch.setattr(torch, "tpu", Mock(is_initialized=lambda: initialized), raising=False)
    monkeypatch.setattr("sentence_transformers.base.model.get_device_count", lambda device_type: device_count)
    context = Mock()
    visible_at_start = []
    context.Process.return_value.start.side_effect = lambda: visible_at_start.append(
        os.environ.get("TPU_VISIBLE_DEVICES")
    )
    monkeypatch.setattr(torch.multiprocessing, "get_context", lambda method: context)
    return context, visible_at_start


def test_multi_process_pool_selects_all_tpus(monkeypatch: pytest.MonkeyPatch) -> None:
    model = SentenceTransformer(modules=[torch.nn.Identity()], device="cpu")
    monkeypatch.setattr(model, "get_device_name", lambda: "tpu")
    monkeypatch.delenv("TPU_VISIBLE_DEVICES", raising=False)
    context, visible_at_start = _mock_tpu_pool_context(monkeypatch, device_count=4)

    model.start_multi_process_pool()

    # Every worker sees only its own chip, as its first device
    assert [call.kwargs["args"][0] for call in context.Process.call_args_list] == ["tpu:0"] * 4
    assert visible_at_start == ["0", "1", "2", "3"]
    assert "TPU_VISIBLE_DEVICES" not in os.environ


def test_multi_process_pool_tpu_respects_visible_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    model = SentenceTransformer(modules=[torch.nn.Identity()], device="cpu")
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "1,3")
    context, visible_at_start = _mock_tpu_pool_context(monkeypatch, device_count=2)

    model.start_multi_process_pool(["tpu:0", "tpu:1"])

    assert visible_at_start == ["1", "3"]
    assert os.environ["TPU_VISIBLE_DEVICES"] == "1,3"


@pytest.mark.parametrize(
    ("target_devices", "initialized", "match"),
    [
        (["tpu:0", "tpu:1"], True, "fresh parent process"),
        (["tpu:0", "tpu:4"], False, "TPU device index 4 exceeds the 4 visible chips"),
        (["tpu:1", "tpu:1"], False, "Each TPU worker must use a different chip"),
    ],
)
def test_multi_process_pool_tpu_validation(
    monkeypatch: pytest.MonkeyPatch, target_devices: list[str], initialized: bool, match: str
) -> None:
    model = SentenceTransformer(modules=[torch.nn.Identity()], device="cpu")
    monkeypatch.delenv("TPU_VISIBLE_DEVICES", raising=False)
    context, _ = _mock_tpu_pool_context(monkeypatch, device_count=4, initialized=initialized)

    with pytest.raises(ValueError, match=match):
        model.start_multi_process_pool(target_devices)
    context.Process.assert_not_called()
