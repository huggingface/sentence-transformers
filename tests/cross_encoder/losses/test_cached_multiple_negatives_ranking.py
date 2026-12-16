from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer
from sentence_transformers.cross_encoder.losses import CachedMultipleNegativesRankingLoss, MultipleNegativesRankingLoss
from sentence_transformers.cross_encoder.losses.pair_scoring import (
    slice_features,
    split_by_token_budget,
    tokenize_by_token_budget,
)
from tests.sentence_transformer.losses.utils import disable_dropout

QUERIES = ["query a", "query b", "query c", "query d", "query e", "query f"]
ANSWERS = [f"answer {letter}" + " and more" * extra for letter, extra in zip("abcdef", [2, 40, 0, 15, 1, 25])]
NEGATIVES = ["wrong a", "wrong b", "wrong c", "wrong d", "wrong e", "wrong f"]


def _gradients(model: CrossEncoder) -> dict[str, torch.Tensor]:
    return {name: param.grad.clone() for name, param in model.model.named_parameters() if param.grad is not None}


def _loss_and_grads(model: CrossEncoder, loss_fn: torch.nn.Module, inputs: list[list[str]]) -> tuple[float, dict]:
    # The in-batch negatives are sampled randomly inside forward, so seed for comparability.
    model.model.zero_grad()
    torch.manual_seed(12)
    loss = loss_fn(inputs, None)
    loss.backward()
    return loss.item(), _gradients(model)


def _disable_dropout(model: CrossEncoder) -> None:
    disable_dropout(model, canary_inputs=[["a canary query", "a canary answer"], ["another query", "another answer"]])


@pytest.mark.parametrize("inputs", [[QUERIES, ANSWERS], [QUERIES, ANSWERS, NEGATIVES]])
@pytest.mark.parametrize("mini_batch_size", [2, 7, 64])
def test_cached_ce_mnrl_matches_mnrl(
    reranker_bert_tiny_model_v54: CrossEncoder, inputs: list[list[str]], mini_batch_size: int
) -> None:
    """``mini_batch_size`` only bounds memory: the cached loss must reproduce MultipleNegativesRankingLoss's
    loss and gradient, whether or not it divides the pair count."""
    model = reranker_bert_tiny_model_v54
    _disable_dropout(model)
    model.model.train()

    cached_loss, cached_grads = _loss_and_grads(
        model, CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini_batch_size), inputs
    )
    plain_loss, plain_grads = _loss_and_grads(model, MultipleNegativesRankingLoss(model), inputs)

    assert cached_grads, "no parameter received a gradient"
    assert sum(grad.abs().sum() for grad in cached_grads.values()) > 0
    assert cached_loss == pytest.approx(plain_loss, rel=1e-4, abs=1e-5)
    for name, grad in cached_grads.items():
        torch.testing.assert_close(grad, plain_grads[name], rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the device RNG replay can only regress on an accelerator")
def test_cached_ce_mnrl_replays_dropout_on_cuda(reranker_bert_tiny_model_v54: CrossEncoder) -> None:
    """The backward pass must re-predict exactly the logits of the forward pass, dropout included.

    ``RandContext`` can only capture the RNG state of devices it sees tensors for. It used to be handed
    the raw string pairs, before tokenization, so it captured no device state at all, and on CUDA the
    backward hook's second forward pass drew different dropout masks than the logits the cached gradients
    belong to: silently wrong gradients for every reranker trained with dropout on a GPU.

    Note that the project CI has no GPU job, so this regression test only guards the fix on machines
    with CUDA. The CPU equivalence tests cannot catch it: the bug only manifests on an accelerator.
    """
    model = reranker_bert_tiny_model_v54
    model.model.to("cuda")
    model.model.train()
    assert any(module.p > 0 for module in model.model.modules() if isinstance(module, torch.nn.Dropout)), (
        "the model has no active dropout, so this test would be vacuous"
    )

    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=3)
    forward_logits: list[torch.Tensor] = []
    backward_logits: list[torch.Tensor] = []
    sink = forward_logits
    predict_minibatch = loss_fn.predict_minibatch

    def spy(**kwargs):
        logits, random_state = predict_minibatch(**kwargs)
        sink.append(logits.detach().clone())
        return logits, random_state

    loss_fn.predict_minibatch = spy

    loss = loss_fn([QUERIES, ANSWERS], None)
    sink = backward_logits  # the hook's re-prediction lands here
    loss.backward()

    assert len(forward_logits) == len(backward_logits) > 0
    for index, (forward, backward) in enumerate(zip(forward_logits, backward_logits)):
        assert torch.equal(forward, backward), (
            f"mini-batch {index} was re-predicted with different dropout: "
            f"max|diff|={(forward - backward).abs().max().item():.3e}"
        )


@pytest.mark.parametrize("budget", [None, 60])
def test_cached_ce_mnrl_two_forwards_before_one_backward(
    reranker_bert_tiny_model_v54: CrossEncoder, budget: int | None
) -> None:
    """Each forward pass must hand its own cached gradients to its own backward hook. The cache used to
    live on the loss module, where a second forward pass overwrote it."""
    model = reranker_bert_tiny_model_v54
    _disable_dropout(model)
    model.model.train()

    def losses(loss_fn_first: torch.nn.Module, loss_fn_second: torch.nn.Module) -> dict[str, torch.Tensor]:
        model.model.zero_grad()
        torch.manual_seed(12)
        first = loss_fn_first([QUERIES[:3], ANSWERS[:3]], None)
        torch.manual_seed(34)
        second = loss_fn_second([QUERIES[3:], ANSWERS[3:]], None)
        (first + second).backward()
        return _gradients(model)

    def loss_fn() -> CachedMultipleNegativesRankingLoss:
        return CachedMultipleNegativesRankingLoss(model, mini_batch_size=2, mini_batch_num_tokens=budget)

    shared = loss_fn()
    shared_grads = losses(shared, shared)
    reference_grads = losses(loss_fn(), loss_fn())

    assert shared_grads and sum(grad.abs().sum() for grad in shared_grads.values()) > 0
    for name, grad in shared_grads.items():
        torch.testing.assert_close(grad, reference_grads[name], rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("budget", [None, 100])
@pytest.mark.parametrize("grad_accum_steps", [2, 4])
def test_cached_ce_mnrl_scales_with_the_outer_backward(
    reranker_bert_tiny_model_v54: CrossEncoder, grad_accum_steps: int, budget: int | None
) -> None:
    """Scaling the returned loss (gradient accumulation, fp16 loss scaling) must scale the whole gradient."""
    model = reranker_bert_tiny_model_v54
    _disable_dropout(model)
    model.model.train()

    def grads(scale: float) -> dict[str, torch.Tensor]:
        model.model.zero_grad()
        torch.manual_seed(12)
        loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2, mini_batch_num_tokens=budget)
        (loss_fn([QUERIES, ANSWERS], None) * scale).backward()
        return _gradients(model)

    unscaled = grads(1.0)
    scaled = grads(1 / grad_accum_steps)

    assert unscaled and sum(grad.abs().sum() for grad in unscaled.values()) > 0
    for name, grad in scaled.items():
        torch.testing.assert_close(grad, unscaled[name] / grad_accum_steps, rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("budget", [None, 100])
def test_cached_ce_mnrl_under_no_grad(reranker_bert_tiny_model_v54: CrossEncoder, budget: int | None) -> None:
    """The loss must be computable under ``torch.no_grad``, as the trainer does for the eval loss."""
    model = reranker_bert_tiny_model_v54
    _disable_dropout(model)
    model.model.eval()

    with torch.no_grad():
        torch.manual_seed(12)
        cached_loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2, mini_batch_num_tokens=budget)
        cached = cached_loss_fn([QUERIES, ANSWERS], None)
        torch.manual_seed(12)
        plain = MultipleNegativesRankingLoss(model)([QUERIES, ANSWERS], None)

    assert cached.item() == pytest.approx(plain.item(), rel=1e-4, abs=1e-5)


def test_cached_ce_mnrl_prompt_reaches_the_backward_pass(reranker_bert_tiny_model_v54: CrossEncoder) -> None:
    """The prompt (and task) must be carried into the backward hook's re-prediction: they change the
    tokenization, so if the hook's bundle dropped them, the re-predicted logits would belong to
    different inputs than the cached gradients."""
    model = reranker_bert_tiny_model_v54
    _disable_dropout(model)
    model.model.train()

    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2)
    forward_logits: list[torch.Tensor] = []
    backward_logits: list[torch.Tensor] = []
    sink = forward_logits
    predict_minibatch = loss_fn.predict_minibatch

    def spy(**kwargs):
        logits, random_state = predict_minibatch(**kwargs)
        sink.append(logits.detach().clone())
        return logits, random_state

    loss_fn.predict_minibatch = spy

    torch.manual_seed(12)
    loss = loss_fn([QUERIES, ANSWERS], None, prompt="Rerank this passage: ")
    sink = backward_logits
    loss.backward()

    assert len(forward_logits) == len(backward_logits) > 0
    for index, (forward, backward) in enumerate(zip(forward_logits, backward_logits)):
        assert torch.equal(forward, backward), f"mini-batch {index} was re-predicted with different inputs"
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in model.model.parameters())


@pytest.mark.parametrize("batch_sizes, longest_first", [([2, 2, 2], True), ([2, 2, 1], False)])
def test_cached_ce_mnrl_reduces_padding(
    reranker_bert_tiny_model_v54: CrossEncoder, batch_sizes: list[int], longest_first: bool
) -> None:
    model = reranker_bert_tiny_model_v54
    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2)
    answers = [["short"], ["long " * 40], ["medium " * 10], ["brief"], ["another " * 10], ["long " * 40]]
    masks = []
    with model.register_forward_pre_hook(lambda _, args: masks.append(args[0]["attention_mask"])):
        loss_fn([["query"], *answers[: sum(batch_sizes)]], None)

    assert [len(mask) for mask in masks] == batch_sizes
    assert all(mask.all() for mask in masks)
    lengths = [mask.size(1) for mask in masks]
    assert lengths == sorted(lengths, reverse=longest_first)


@pytest.mark.parametrize("mini_batch_size, flattened", [(1, False), (64, False), (2, True)])
def test_cached_ce_mnrl_keeps_order_without_padding_savings(
    reranker_bert_tiny_model_v54: CrossEncoder, mini_batch_size: int, flattened: bool
) -> None:
    model = reranker_bert_tiny_model_v54
    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini_batch_size)
    answers = ["short", "very long " * 10, "medium length"]
    with (
        patch.object(model, "_can_flatten_inputs", return_value=flattened),
        patch.object(model, "preprocess", wraps=model.preprocess) as preprocess,
    ):
        loss_fn([["query"], *[[answer] for answer in answers]], None)

    pairs = [pair for call in preprocess.call_args_list for pair in call.args[0]]
    assert pairs == [("query", answer) for answer in answers]


def test_cached_ce_mnrl_restores_logit_order(reranker_bert_tiny_model_v54: CrossEncoder) -> None:
    model = reranker_bert_tiny_model_v54
    _disable_dropout(model)
    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=7)
    with patch.object(loss_fn, "calculate_loss", wraps=loss_fn.calculate_loss) as calculate_loss:
        loss_fn([QUERIES, ANSWERS], None).backward()

    logits, _ = calculate_loss.call_args.args
    positives = model.predict(list(zip(QUERIES, ANSWERS)), activation_fn=torch.nn.Identity(), convert_to_tensor=True)
    torch.testing.assert_close(logits[: len(QUERIES)], positives, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("budget", [None, 100])
def test_cached_ce_mnrl_with_a_wrapped_model(reranker_bert_tiny_model_v54: CrossEncoder, budget: int | None) -> None:
    model = reranker_bert_tiny_model_v54
    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2, mini_batch_num_tokens=budget)
    wrapped = torch.nn.Sequential(model)
    wrapped.device = model.device
    trainer = CrossEncoderTrainer.__new__(CrossEncoderTrainer)
    trainer.override_model_in_loss(loss_fn, wrapped)

    loss_fn([QUERIES, ANSWERS], None).backward()

    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in model.model.parameters())


@pytest.mark.parametrize(
    ("budget", "expected"),
    [
        (1, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]),
        (100, [(0, 1), (1, 2), (2, 4), (4, 6)]),
        (174, [(0, 2), (2, 6)]),
        (174.5, [(0, 2), (2, 6)]),
        (100_000, [(0, 6)]),
    ],
)
def test_split_by_token_budget(budget: float, expected: list[tuple[int, int]]) -> None:
    assert split_by_token_budget([87, 57, 37, 11, 9, 0], budget) == expected


def _spy_on_features(loss_fn: CachedMultipleNegativesRankingLoss) -> list[tuple[dict, torch.Tensor]]:
    seen = []
    predict_features = loss_fn._predict_features

    def spy(features, *args, **kwargs):
        logits, random_state = predict_features(features, *args, **kwargs)
        seen.append((features, logits.detach().clone()))
        return logits, random_state

    loss_fn._predict_features = spy
    return seen


@pytest.mark.parametrize("inputs", [[QUERIES, ANSWERS], [QUERIES, ANSWERS, NEGATIVES]])
@pytest.mark.parametrize("budget", [1, 100, 100_000])
def test_cached_ce_mnrl_token_budget_matches_mnrl(
    reranker_bert_tiny_model_v54: CrossEncoder, budget: int, inputs: list[list[str]]
) -> None:
    """The token budget only bounds memory: loss and gradients must match MultipleNegativesRankingLoss, and every
    mini-batch must stay within the budget, padding included, unless it holds a single pair."""
    model = reranker_bert_tiny_model_v54
    _disable_dropout(model)
    model.model.train()

    def loss_and_grads(loss_fn: torch.nn.Module) -> tuple[float, dict]:
        model.model.zero_grad()
        torch.manual_seed(12)
        loss = loss_fn(inputs, None, prompt="Rerank: ")
        loss.backward()
        return loss.item(), _gradients(model)

    cached_loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=budget)
    seen = _spy_on_features(cached_loss_fn)
    cached_loss, cached_grads = loss_and_grads(cached_loss_fn)
    plain_loss, plain_grads = loss_and_grads(MultipleNegativesRankingLoss(model))

    shapes = [tuple(features["input_ids"].shape) for features, _ in seen]
    num_mini_batches = len(shapes) // 2
    assert shapes[:num_mini_batches] == shapes[num_mini_batches:]
    assert all(rows == 1 or rows * columns <= budget for rows, columns in shapes)
    if budget == 100:
        assert num_mini_batches > 1 and max(rows for rows, _ in shapes) > 1
    assert cached_grads and sum(grad.abs().sum() for grad in cached_grads.values()) > 0
    assert cached_loss == pytest.approx(plain_loss, rel=1e-4, abs=1e-5)
    for name, grad in cached_grads.items():
        torch.testing.assert_close(grad, plain_grads[name], rtol=1e-4, atol=1e-5, msg=name)


def test_cached_ce_mnrl_token_budget_replays_dropout(reranker_bert_tiny_model_v54: CrossEncoder) -> None:
    model = reranker_bert_tiny_model_v54
    model.model.train()
    assert any(module.p > 0 for module in model.model.modules() if isinstance(module, torch.nn.Dropout))
    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=100)
    seen = _spy_on_features(loss_fn)

    loss_fn([QUERIES, ANSWERS], None).backward()

    logits = [logits for _, logits in seen]
    num_mini_batches = len(logits) // 2
    assert num_mini_batches > 1
    for forward, backward in zip(logits[:num_mini_batches], logits[num_mini_batches:], strict=True):
        assert torch.equal(forward, backward)


def test_cached_ce_mnrl_token_budget_replays_a_single_mini_batch(reranker_bert_tiny_model_v54: CrossEncoder) -> None:
    """Under DDP, the backward hook can replay one mini-batch on its own, passing only its range."""
    model = reranker_bert_tiny_model_v54
    model.model.train()
    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=100)
    features, _, ranges = tokenize_by_token_budget(model, list(zip(QUERIES, ANSWERS)), 100, None, None)
    with torch.no_grad():
        outputs = list(loss_fn.embed_minibatch_iter(features, with_grad=False, copy_random_state=True, ranges=ranges))

    assert len(ranges) > 1
    for i, (logits, random_state) in enumerate(outputs):
        with torch.no_grad():
            [(replayed, _)] = loss_fn.embed_minibatch_iter(
                features, with_grad=False, copy_random_state=False, random_states=[random_state], ranges=[ranges[i]]
            )
        assert torch.equal(replayed, logits)


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_cached_ce_mnrl_token_budget_removes_shared_padding(
    reranker_bert_tiny_model_v54: CrossEncoder, padding_side: str
) -> None:
    """Each mini-batch must be what tokenizing its own pairs gives, with padding on either side (without
    ``pad_to_multiple_of``, whose padding is removed too)."""
    model = reranker_bert_tiny_model_v54
    model.tokenizer.padding_side = padding_side
    pairs = list(zip(QUERIES, ANSWERS))

    features, order, ranges = tokenize_by_token_budget(model, pairs, 100, None, None)

    assert len(ranges) > 1
    for begin, end in ranges:
        actual = slice_features(features, begin, end)
        expected = model.preprocess([pairs[idx] for idx in order[begin:end].tolist()])
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert torch.equal(actual[key], value) if isinstance(value, torch.Tensor) else actual[key] == value


def test_slice_features_of_empty_pairs() -> None:
    features = {
        "input_ids": torch.zeros(3, 40, dtype=torch.long),
        "attention_mask": torch.zeros(3, 40, dtype=torch.long),
    }

    assert slice_features(features, 1, 3)["input_ids"].shape == (2, 1)


def test_cached_ce_mnrl_token_budget_keeps_the_order_of_ties(reranker_bert_tiny_model_v54: CrossEncoder) -> None:
    pairs = [(query, "same answer") for query in QUERIES]

    _, order, ranges = tokenize_by_token_budget(reranker_bert_tiny_model_v54, pairs, 20, None, None)

    assert order.tolist() == list(range(len(pairs)))
    assert len(ranges) > 1


def test_cached_ce_mnrl_token_budget_tokenizes_once(
    reranker_bert_tiny_model_v54: CrossEncoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = reranker_bert_tiny_model_v54
    seen = []
    preprocess = model.preprocess
    monkeypatch.setattr(
        model, "preprocess", lambda pairs, **kwargs: seen.append(kwargs) or preprocess(pairs, **kwargs)
    )

    CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=100)(
        [QUERIES, ANSWERS], None, prompt="Rerank: ", task="query"
    ).backward()

    assert seen == [{"prompt": "Rerank: ", "task": "query"}]


def test_cached_ce_mnrl_token_budget_with_flattened_inputs(
    reranker_bert_tiny_model_v54: CrossEncoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = reranker_bert_tiny_model_v54
    flattened = {"input_ids": torch.arange(12)[None], "cu_seq_lens_q": torch.tensor([0, 3, 5, 12])}
    monkeypatch.setattr(model, "preprocess", lambda *args, **kwargs: flattened)

    features, order, ranges = tokenize_by_token_budget(model, [("q", "a")] * 3, 5, None, None)

    assert order is None
    assert ranges == [(0, 2), (2, 3)]
    assert slice_features(features, 2, 3)["input_ids"].tolist() == [list(range(5, 12))]


def test_cached_ce_mnrl_token_budget_rejects_images(
    reranker_bert_tiny_model_v54: CrossEncoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = reranker_bert_tiny_model_v54
    preprocess = model.preprocess
    monkeypatch.setattr(
        model,
        "preprocess",
        lambda pairs, **kwargs: {**preprocess(pairs, **kwargs), "pixel_values": torch.zeros(len(pairs), 3, 4, 4)},
    )

    with pytest.raises(ValueError, match="only supports text pairs"):
        CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=100)([QUERIES, ANSWERS], None)


@pytest.mark.parametrize("budget", [0, -1])
def test_cached_ce_mnrl_rejects_invalid_token_budget(reranker_bert_tiny_model_v54: CrossEncoder, budget: int) -> None:
    with pytest.raises(ValueError, match="mini_batch_num_tokens must be a positive integer or None"):
        CachedMultipleNegativesRankingLoss(reranker_bert_tiny_model_v54, mini_batch_num_tokens=budget)


def test_cached_ce_mnrl_config_has_token_budget(reranker_bert_tiny_model_v54: CrossEncoder) -> None:
    loss_fn = CachedMultipleNegativesRankingLoss(reranker_bert_tiny_model_v54, mini_batch_num_tokens=100)

    assert loss_fn.get_config_dict()["mini_batch_num_tokens"] == 100
