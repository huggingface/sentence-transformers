"""Tests for the shared GradCache engine (sentence_transformers/base/losses/gradcache.py), exercised
through CachedMultipleNegativesRankingLoss, its thinnest consumer. Loss-specific behavior lives in the
per-loss test files. This file pins the engine invariants: gradient equivalence, RNG replay,
per-forward cache isolation, grad_output scaling, token-budget boundaries, and mask non-mutation."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from sentence_transformers import SentenceTransformer
from sentence_transformers.base.losses.gradcache import CachedLossMixin, _create_minibatch, _minibatch_ranges
from sentence_transformers.sentence_transformer.losses import (
    AdaptiveLayerLoss,
    CachedMultipleNegativesRankingLoss,
    MultipleNegativesRankingLoss,
)
from tests.sentence_transformer.losses.utils import assert_trained, disable_dropout, gradients
from tests.utils import skip_bfloat16_cpu_crash

COLUMN_A = ["anchor a", "anchor b", "anchor c", "anchor d", "anchor e", "anchor f", "anchor g"]
COLUMN_B = ["positive a", "positive b", "positive c", "positive d", "positive e", "positive f", "positive g"]

# Variable-length columns, so token-budget boundaries genuinely differ from fixed-size ones.
VARIED_A = ["a", "anchor b with quite a few more words in it", "c and d", "final anchor sentence", "e", "f g h"]
VARIED_B = ["short", "positive b also has a longer surface form here", "p", "another positive text", "q r", "s"]


def _loss_and_grads(
    model: SentenceTransformer, loss_fn: torch.nn.Module, columns: tuple[list[str], list[str]], labels: Tensor
) -> tuple[Tensor, dict[str, Tensor]]:
    model.zero_grad()
    loss_value = loss_fn([model.preprocess(column) for column in columns], labels)
    loss_value.backward()
    return loss_value.detach(), gradients(model)


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"scale": 50.0, "directions": ("query_to_doc", "doc_to_query"), "partition_mode": "per_direction"},
        {"directions": ("query_to_doc", "query_to_query", "doc_to_query", "doc_to_doc")},
        {"hardness_mode": "in_batch_negatives", "hardness_strength": 9.0},
        {"hardness_mode": "all_negatives", "hardness_strength": 5.0},
    ],
)
@pytest.mark.parametrize("mini_batch_size", [3, 50])
def test_cached_mnrl_matches_mnrl(
    stsb_bert_tiny_model: SentenceTransformer, config: dict, mini_batch_size: int
) -> None:
    """Gradient caching must produce the loss and gradient of the non-cached loss, for any
    configuration and whether or not ``mini_batch_size`` divides (or exceeds) the batch size."""
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    labels = torch.zeros(7, dtype=torch.long)

    cached = CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini_batch_size, **config)
    cached_loss, cached_grads = _loss_and_grads(model, cached, (COLUMN_A, COLUMN_B), labels)
    plain = MultipleNegativesRankingLoss(model, **config)
    plain_loss, plain_grads = _loss_and_grads(model, plain, (COLUMN_A, COLUMN_B), labels)

    assert_trained(cached_grads)
    assert_trained(plain_grads)
    assert cached_loss.item() == pytest.approx(plain_loss.item(), rel=1e-4, abs=1e-5)
    for name, grad in cached_grads.items():
        torch.testing.assert_close(grad, plain_grads[name], rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.parametrize("mini_batch_size", [3, 50])
def test_gradcache_preserves_fp64_gradients(stsb_bert_tiny_model: SentenceTransformer, mini_batch_size: int) -> None:
    model = stsb_bert_tiny_model.to("cpu").double()
    disable_dropout(model)
    model.train()
    labels = torch.zeros(7, dtype=torch.long)

    cached = CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini_batch_size)
    cached_loss, cached_grads = _loss_and_grads(model, cached, (COLUMN_A, COLUMN_B), labels)
    plain = MultipleNegativesRankingLoss(model)
    plain_loss, plain_grads = _loss_and_grads(model, plain, (COLUMN_A, COLUMN_B), labels)

    assert_trained(cached_grads)
    assert_trained(plain_grads)
    assert cached_loss.item() == pytest.approx(plain_loss.item(), rel=1e-10, abs=1e-12)
    torch.testing.assert_close(cached_grads, plain_grads, rtol=1e-10, atol=1e-12)


def test_gradcache_replays_dropout_in_the_backward_pass(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """The backward pass must re-embed exactly what the forward pass embedded, dropout included. The
    cached gradients belong to the first pass's embeddings, so the two must agree bit-for-bit."""
    model = stsb_bert_tiny_model.to("cpu")
    model.train()
    assert any(module.p > 0 for module in model.modules() if isinstance(module, torch.nn.Dropout)), (
        "the model has no active dropout, so this test would be vacuous"
    )

    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=3)
    forward_reps: list[Tensor] = []
    backward_reps: list[Tensor] = []
    sink = forward_reps
    embed_minibatch = loss.embed_minibatch

    def spy(**kwargs):
        reps, random_state = embed_minibatch(**kwargs)
        sink.append(reps.detach().clone())
        return reps, random_state

    loss.embed_minibatch = spy

    loss_value = loss([model.preprocess(COLUMN_A), model.preprocess(COLUMN_B)], torch.zeros(7, dtype=torch.long))
    sink = backward_reps  # the hook's re-embedding lands here
    loss_value.backward()

    # 2 columns x ceil(7 / 3) mini-batches, embedded once per pass
    assert len(forward_reps) == len(backward_reps) == 6
    for index, (forward_rep, backward_rep) in enumerate(zip(forward_reps, backward_reps)):
        assert torch.equal(forward_rep, backward_rep), f"mini-batch {index} was re-embedded with different dropout"


def test_gradcache_two_forwards_before_one_backward(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """Each forward pass must hand its own cached gradients to its own backward hook, so summing two
    forward passes of one loss object must equal using two separate loss objects."""
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()

    first = [model.preprocess(COLUMN_A[:4]), model.preprocess(COLUMN_B[:4])]
    second = [model.preprocess(COLUMN_A[3:]), model.preprocess(COLUMN_B[3:])]
    labels = torch.zeros(4, dtype=torch.long)

    model.zero_grad()
    shared = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2)
    (shared(first, labels) + shared(second, labels)).backward()
    shared_grads = gradients(model)

    model.zero_grad()
    first_loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2)(first, labels)
    second_loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2)(second, labels)
    (first_loss + second_loss).backward()
    reference_grads = gradients(model)

    assert_trained(shared_grads)
    for name, grad in shared_grads.items():
        torch.testing.assert_close(grad, reference_grads[name], rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("grad_accum_steps", [2, 4])
def test_gradcache_scales_with_the_outer_backward(
    stsb_bert_tiny_model: SentenceTransformer, grad_accum_steps: int
) -> None:
    """Scaling the returned loss (gradient accumulation, fp16 loss scaling) must scale the whole
    gradient: the backward hook is what carries ``grad_output`` to every mini-batch."""
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    features = [model.preprocess(COLUMN_A[:6]), model.preprocess(COLUMN_B[:6])]
    labels = torch.zeros(6, dtype=torch.long)

    def grads(scale: float) -> dict[str, Tensor]:
        model.zero_grad()
        (CachedMultipleNegativesRankingLoss(model, mini_batch_size=2)(features, labels) * scale).backward()
        return gradients(model)

    unscaled = grads(1.0)
    scaled = grads(1 / grad_accum_steps)

    # Without these, a backward hook that never fires produces no gradient at all, both dicts come
    # back empty, and the comparison below asserts nothing.
    assert_trained(unscaled)
    assert_trained(scaled)
    for name, grad in scaled.items():
        torch.testing.assert_close(grad, unscaled[name] / grad_accum_steps, rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("training", [True, False])
def test_gradcache_under_no_grad(stsb_bert_tiny_model: SentenceTransformer, training: bool) -> None:
    """The loss must be computable under ``torch.no_grad``, as the trainer does for the eval loss."""
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train(training)
    labels = torch.zeros(6, dtype=torch.long)

    with torch.no_grad():
        cached_loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2)(
            [model.preprocess(COLUMN_A[:6]), model.preprocess(COLUMN_B[:6])], labels
        )
        plain_loss = MultipleNegativesRankingLoss(model)(
            [model.preprocess(COLUMN_A[:6]), model.preprocess(COLUMN_B[:6])], labels
        )

    assert cached_loss.item() == pytest.approx(plain_loss.item(), rel=1e-4, abs=1e-5)


@skip_bfloat16_cpu_crash
def test_gradcache_under_autocast(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """Under autocast, the cached gradients are reduced-precision while the backward hook's
    re-embedding runs outside autocast in fp32, so the surrogate must bridge the dtypes.

    A LayerNorm-final model exits autocast in fp32 and would pass vacuously, so append a Dense
    module: its Linear runs in bf16, making the cached embeddings (and their gradients) bf16.
    """
    from sentence_transformers.sentence_transformer.modules import Dense

    model = stsb_bert_tiny_model.to("cpu")
    model.append(Dense(model.get_embedding_dimension(), 64, activation_function=torch.nn.Tanh()))
    disable_dropout(model)
    model.train()
    labels = torch.zeros(6, dtype=torch.long)

    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=2)
    model.zero_grad()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = loss_fn([model.preprocess(COLUMN_A[:6]), model.preprocess(COLUMN_B[:6])], labels)
        assert loss.dtype == torch.bfloat16, "the test premise requires reduced-precision embeddings"
    assert torch.isfinite(loss)
    loss.backward()

    grads = gradients(model)
    assert_trained(grads)
    assert all(torch.isfinite(grad).all() for grad in grads.values())


def test_adaptive_layer_warns_for_gradient_cached_losses(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """AdaptiveLayerLoss calls its base loss once per layer, which gradient caching cannot support. The
    ``uses_gradient_cache`` capability check must catch any engine consumer, not a hardcoded list."""
    model = stsb_bert_tiny_model.to("cpu")
    with pytest.warns(UserWarning, match="AdaptiveLayerLoss is not compatible with CachedMultipleNegatives"):
        AdaptiveLayerLoss(model, CachedMultipleNegativesRankingLoss(model))


def test_gradcache_names_the_unused_column(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A ``calculate_loss`` that ignores an input column leaves its embeddings without gradients. The
    mixin must raise a pointed error at forward time, not crash on a None gradient inside
    ``loss.backward()``. None of the first-party losses ignore columns, so pin the engine guard with a
    minimal consumer."""

    class FirstColumnOnlyLoss(CachedLossMixin, nn.Module):
        def __init__(self, model: SentenceTransformer) -> None:
            super().__init__()
            self.model = model
            self.mini_batch_size = 2

        def calculate_loss(self, reps, labels=None, *, with_backward=False):
            loss = torch.cat(reps[0]).pow(2).mean()  # ignores reps[1]
            if with_backward:
                loss.backward()
                loss = loss.detach()
            return loss

        def forward(self, sentence_features, labels):
            return self.forward_cached(sentence_features, labels)

    model = stsb_bert_tiny_model.to("cpu")
    model.train()
    loss = FirstColumnOnlyLoss(model)

    with pytest.raises(ValueError, match=r"did not use input column\(s\) 1"):
        loss([model.preprocess(COLUMN_A[:4]), model.preprocess(COLUMN_B[:4])], None)


class TestMinibatchRanges:
    """Unit tests for the token-budget mini-batch boundary computation."""

    def _padded(self, lengths: list[int]) -> dict[str, torch.Tensor]:
        width = max(lengths)
        mask = torch.zeros(len(lengths), width, dtype=torch.long)
        for row, length in enumerate(lengths):
            mask[row, :length] = 1
        return {"input_ids": torch.ones_like(mask), "attention_mask": mask}

    def _flattened(self, lengths: list[int]) -> dict[str, torch.Tensor]:
        cu_seq_lens = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)), dtype=torch.long)
        return {"input_ids": torch.ones(1, int(cu_seq_lens[-1])), "cu_seq_lens_q": cu_seq_lens}

    def test_fixed_size_splitting_unchanged(self) -> None:
        ranges = _minibatch_ranges(self._padded([3] * 7), mini_batch_size=3)
        assert ranges == [(0, 3), (3, 6), (6, 7)]

    def test_padded_and_flattened_agree(self) -> None:
        lengths = [5, 3, 8, 2, 9, 1, 4]
        padded = _minibatch_ranges(self._padded(lengths), 2, mini_batch_num_tokens=10)
        flattened = _minibatch_ranges(self._flattened(lengths), 2, mini_batch_num_tokens=10)
        # 5+3=8, then 8+2=10 and 9+1=10 fill the budget exactly, and 4 remains
        assert padded == flattened == [(0, 2), (2, 4), (4, 6), (6, 7)]

    def test_padding_does_not_count(self) -> None:
        # Rows are padded to width 9, but only the real tokens fill the budget.
        ranges = _minibatch_ranges(self._padded([2, 2, 9, 2]), 1, mini_batch_num_tokens=4)
        assert ranges == [(0, 2), (2, 3), (3, 4)]

    def test_oversized_sequence_gets_its_own_minibatch(self) -> None:
        ranges = _minibatch_ranges(self._padded([2, 50, 2]), 1, mini_batch_num_tokens=4)
        assert ranges == [(0, 1), (1, 2), (2, 3)]

    def test_budget_larger_than_the_batch(self) -> None:
        ranges = _minibatch_ranges(self._padded([3, 3, 3]), 1, mini_batch_num_tokens=1000)
        assert ranges == [(0, 3)]

    def test_ranges_cover_the_batch_exactly(self) -> None:
        lengths = [7, 1, 3, 9, 2, 2, 5, 8]
        ranges = _minibatch_ranges(self._padded(lengths), 3, mini_batch_num_tokens=9)
        assert ranges[0][0] == 0 and ranges[-1][1] == len(lengths)
        assert all(previous[1] == current[0] for previous, current in zip(ranges, ranges[1:]))

    def test_missing_token_counts_raise(self) -> None:
        with pytest.raises(ValueError, match="neither 'cu_seq_lens_q' .* nor 'attention_mask'"):
            _minibatch_ranges({"pixel_values": torch.ones(4, 3)}, 2, mini_batch_num_tokens=8)

    def test_non_positive_budget_rejected_at_construction(self, stsb_bert_tiny_model: SentenceTransformer) -> None:
        model = stsb_bert_tiny_model.to("cpu")
        with pytest.raises(ValueError, match="mini_batch_num_tokens must be a positive integer or None."):
            CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=0)


def test_gradcache_token_budget_replays_dropout(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """The backward hook must replay the exact (uneven) token-budget boundaries of the forward pass.
    With dropout active, any boundary drift would surface as differing re-embeddings."""
    model = stsb_bert_tiny_model.to("cpu")
    model.train()

    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=16)
    forward_reps: list[Tensor] = []
    backward_reps: list[Tensor] = []
    sink = forward_reps
    embed_minibatch = loss.embed_minibatch

    def spy(**kwargs):
        reps, random_state = embed_minibatch(**kwargs)
        sink.append(reps.detach().clone())
        return reps, random_state

    loss.embed_minibatch = spy

    loss_value = loss([model.preprocess(VARIED_A), model.preprocess(VARIED_B)], torch.zeros(6, dtype=torch.long))
    number_of_forward_minibatches = len(forward_reps)
    sink = backward_reps
    loss_value.backward()

    assert number_of_forward_minibatches == len(backward_reps) > 2, "expected several uneven mini-batches"
    for index, (forward_rep, backward_rep) in enumerate(zip(forward_reps, backward_reps)):
        assert forward_rep.shape == backward_rep.shape, f"mini-batch {index} was re-embedded with other boundaries"
        assert torch.equal(forward_rep, backward_rep), f"mini-batch {index} was re-embedded differently"


@pytest.mark.parametrize("minibatching", [{"mini_batch_size": 2}, {"mini_batch_num_tokens": 16}])
def test_gradcache_replays_through_prompt_exclusion(
    stsb_bert_tiny_model: SentenceTransformer, minibatching: dict
) -> None:
    """``Pooling(include_prompt=False)`` zeroes prompt positions in the attention mask. It used to do so
    in place on the caller's features, through the mini-batch views. The backward pass then re-embedded
    with a *different* mask than the forward pass (silently wrong gradients), and recomputed token-budget
    boundaries no longer matched the cached gradients. The mask is now pruned on a copy, so both
    mini-batching modes must replay bitwise and match the non-cached loss."""
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    model[1].include_prompt = False
    labels = torch.zeros(6, dtype=torch.long)

    def features() -> list[dict[str, Tensor]]:
        columns = []
        for column in (VARIED_A, VARIED_B):
            feature = model.preprocess(column)
            feature["prompt_length"] = 2  # as Transformer.preprocess sets it when a prompt is used
            columns.append(feature)
        return columns

    loss = CachedMultipleNegativesRankingLoss(model, **minibatching)
    forward_reps: list[Tensor] = []
    backward_reps: list[Tensor] = []
    sink = forward_reps
    embed_minibatch = loss.embed_minibatch

    def spy(**kwargs):
        reps, random_state = embed_minibatch(**kwargs)
        sink.append(reps.detach().clone())
        return reps, random_state

    loss.embed_minibatch = spy

    model.zero_grad()
    batch = features()
    pristine_mask = batch[0]["attention_mask"].clone()
    loss_value = loss(batch, labels)
    assert torch.equal(pristine_mask, batch[0]["attention_mask"]), "Pooling must not mutate the features' mask"
    sink = backward_reps
    loss_value.backward()
    cached_grads = gradients(model)

    for index, (forward_rep, backward_rep) in enumerate(zip(forward_reps, backward_reps)):
        assert torch.equal(forward_rep, backward_rep), f"mini-batch {index} was re-embedded differently"

    model.zero_grad()
    plain_loss = MultipleNegativesRankingLoss(model)(features(), labels)
    plain_loss.backward()
    plain_grads = gradients(model)

    assert_trained(cached_grads)
    assert loss_value.item() == pytest.approx(plain_loss.item(), rel=1e-4, abs=1e-5)
    for name, grad in cached_grads.items():
        torch.testing.assert_close(grad, plain_grads[name], rtol=1e-4, atol=1e-5, msg=name)


def test_gradcache_backward_releases_the_hook_state(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """The backward hook partial holds each forward's cache and tokenized features. Dropping
    the loss tensor after backward must release them, or a trainer that keeps a (detached)
    reference per step would still pin every step's caches until its logging flush."""
    import gc
    import weakref

    model = stsb_bert_tiny_model.to("cpu")
    model.train()
    loss_fn = CachedMultipleNegativesRankingLoss(model, mini_batch_size=3)

    features = [model.preprocess(COLUMN_A[:4]), model.preprocess(COLUMN_B[:4])]
    refs = [weakref.ref(value) for feature in features for value in feature.values() if isinstance(value, Tensor)]
    assert refs, "expected tokenized tensors to track"
    loss = loss_fn(features, torch.zeros(4, dtype=torch.long))
    loss.backward()
    detached = loss.detach()

    del features
    gc.collect()
    assert any(ref() is not None for ref in refs), "the hook must hold the features until the loss is dropped"

    del loss
    gc.collect()
    assert all(ref() is None for ref in refs), "dropping the loss tensor must release the hook state"
    assert torch.isfinite(detached)


def test_gradcache_token_budget_two_forwards_before_one_backward(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """The per-forward boundaries must ride each forward pass's backward hook: two batches with
    different length distributions produce different ranges, and mixing them up would misalign the
    cached gradients."""
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    labels = torch.zeros(3, dtype=torch.long)

    first = [model.preprocess(VARIED_A[:3]), model.preprocess(VARIED_B[:3])]
    second = [model.preprocess(VARIED_A[3:]), model.preprocess(VARIED_B[3:])]

    model.zero_grad()
    shared = CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=16)
    (shared(first, labels) + shared(second, labels)).backward()
    shared_grads = gradients(model)

    model.zero_grad()
    first_loss = CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=16)(first, labels)
    second_loss = CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=16)(second, labels)
    (first_loss + second_loss).backward()
    reference_grads = gradients(model)

    assert_trained(shared_grads)
    for name, grad in shared_grads.items():
        torch.testing.assert_close(grad, reference_grads[name], rtol=1e-4, atol=1e-6, msg=name)


def test_create_minibatch_trims_trailing_padding() -> None:
    """A padded mini-batch of short sequences must be embedded at its own width, not the whole batch's
    padded width, or mini_batch_num_tokens would not bound the activation memory."""
    width = 20
    lengths = [20, 3, 5, 2, 4]
    mask = torch.zeros(len(lengths), width, dtype=torch.long)
    for row, length in enumerate(lengths):
        mask[row, :length] = 1
    feature = {"input_ids": torch.arange(len(lengths) * width).reshape(len(lengths), width), "attention_mask": mask}

    # Rows 1..4 hold sequences of length <= 5, so the mini-batch is trimmed to width 5.
    short = _create_minibatch(feature, 1, 5)
    assert short["attention_mask"].shape[1] == 5
    assert short["input_ids"].shape[1] == 5
    torch.testing.assert_close(short["input_ids"], feature["input_ids"][1:5, :5])

    # A mini-batch that includes the longest sequence keeps the full width.
    assert _create_minibatch(feature, 0, 5)["attention_mask"].shape[1] == width


def test_create_minibatch_keeps_left_padding() -> None:
    """Leading padding is left in place: trimming it would shift the positions a model derives from the
    sequence length."""
    width = 10
    mask = torch.zeros(3, width, dtype=torch.long)
    for row, length in enumerate([4, 3, 2]):
        mask[row, width - length :] = 1  # left-padded
    feature = {"input_ids": torch.ones(3, width, dtype=torch.long), "attention_mask": mask}
    assert _create_minibatch(feature, 0, 3)["attention_mask"].shape[1] == width


def test_create_minibatch_keeps_query_expansion_positions() -> None:
    """ColBERT expansion positions carry attention_mask 0 but are still scored, so the trailing trim
    must not drop them: doing so silently shrinks a 32-token query to its handful of real tokens."""
    width, floor = 8, 8
    mask = torch.zeros(4, width, dtype=torch.long)
    for row, length in enumerate([3, 4, 2, 3]):
        mask[row, :length] = 1
    expansion_positions = (mask == 0) & (torch.arange(width) < floor)
    feature = {
        "input_ids": torch.ones(4, width, dtype=torch.long),
        "attention_mask": mask,
        "query_expansion_positions": expansion_positions,
    }

    for begin, end in ((0, 4), (0, 2), (2, 4)):
        minibatch = _create_minibatch(feature, begin, end)
        assert minibatch["attention_mask"].shape[1] == width
        torch.testing.assert_close(minibatch["query_expansion_positions"], expansion_positions[begin:end])


def test_gradcache_token_budget_trims_but_matches_mnrl(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """Trimming padded mini-batches to their own width must not change the loss or gradient: the dropped
    columns are padding for every sequence in the mini-batch, so the transformer ignores them anyway."""
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    labels = torch.zeros(len(VARIED_A), dtype=torch.long)

    cached = CachedMultipleNegativesRankingLoss(model, mini_batch_num_tokens=16)
    cached_loss, cached_grads = _loss_and_grads(model, cached, (VARIED_A, VARIED_B), labels)
    plain = MultipleNegativesRankingLoss(model)
    plain_loss, plain_grads = _loss_and_grads(model, plain, (VARIED_A, VARIED_B), labels)

    assert_trained(cached_grads)
    assert cached_loss.item() == pytest.approx(plain_loss.item(), rel=1e-4, abs=1e-5)
    for name, grad in cached_grads.items():
        torch.testing.assert_close(grad, plain_grads[name], rtol=1e-4, atol=1e-5, msg=name)


class TestFlattenedMinibatchSlicing:
    """``_create_minibatch``'s flattened branch, which the range tests above never reach: they only
    compute boundaries, while this rebuilds the per-mini-batch token slices and FA2 metadata."""

    def _flattened(self, lengths: list[int]) -> dict[str, torch.Tensor]:
        cu_seq_lens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long)
        total = int(cu_seq_lens[-1])
        return {
            "input_ids": torch.arange(total).unsqueeze(0),
            "cu_seq_lens_q": cu_seq_lens,
            "cu_seq_lens_k": cu_seq_lens.clone(),
            "max_length_q": max(lengths),
            "seq_idx": torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).unsqueeze(0),
        }

    def test_slices_tokens_and_rebuilds_metadata(self) -> None:
        features = self._flattened([3, 5, 2])
        middle = _create_minibatch(features, 1, 3)

        # Sequences 1 and 2 span tokens 3..10 of the flat batch.
        assert middle["input_ids"].tolist() == [list(range(3, 10))]
        # Offsets restart at 0 so the mini-batch stands alone, and max_length_q follows its own rows.
        assert middle["cu_seq_lens_q"].tolist() == [0, 5, 7]
        assert middle["cu_seq_lens_k"].tolist() == [0, 5, 7]
        assert middle["max_length_q"] == 5
        # seq_idx is rebased to the mini-batch, not left pointing at global sequence ids.
        assert middle["seq_idx"].tolist() == [[0] * 5 + [1] * 2]

    def test_end_is_clamped_to_the_sequence_count(self) -> None:
        features = self._flattened([4, 6])
        assert _create_minibatch(features, 0, 99)["input_ids"].tolist() == [list(range(10))]


class TestCreateMinibatchMultimodalGuards:
    """Trailing-padding trimming must only slice text token-axis tensors, never multimodal
    feature tensors whose axis 1 happens to match the padded text sequence width."""

    def test_does_not_slice_non_token_multimodal_tensors_when_axis1_matches_seq_width(self) -> None:
        # Case 1: seq_width == 3 matches RGB channel count in pixel_values (B, 3, H, W)
        # and image_grid_thw (B, 3) when grid_key is absent from custom_ranges.
        sf_rgb = {
            "input_ids": torch.tensor([[1, 2, 0], [3, 4, 0], [5, 6, 7], [8, 9, 10]]),
            "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1]]),
            "token_type_ids": torch.zeros(4, 3, dtype=torch.long),
            "mm_token_type_ids": torch.ones(4, 3, dtype=torch.long),
            "position_ids": torch.arange(3).unsqueeze(0).expand(4, 3).clone(),
            "pixel_values": torch.randn(4, 3, 8, 8),
        }
        mb_rgb = _create_minibatch(sf_rgb, 0, 2)
        assert mb_rgb["input_ids"].shape == (2, 2)
        assert mb_rgb["attention_mask"].shape == (2, 2)
        assert mb_rgb["token_type_ids"].shape == (2, 2)
        assert mb_rgb["mm_token_type_ids"].shape == (2, 2)
        assert mb_rgb["position_ids"].shape == (2, 2)
        assert mb_rgb["pixel_values"].shape == (2, 3, 8, 8)
        torch.testing.assert_close(mb_rgb["pixel_values"], sf_rgb["pixel_values"][:2])

        # Case 2: seq_width == 2 matches image_sizes (B, 2), aspect_ratio_ids (B, 2),
        # and sample-first pixel_attention_mask (B, 2, H, W) / pixel_values (B, 2, 3, H, W).
        sf_sample_first = {
            "input_ids": torch.tensor([[1, 0], [2, 0], [3, 4], [5, 6]]),
            "attention_mask": torch.tensor([[1, 0], [1, 0], [1, 1], [1, 1]]),
            "cross_attention_mask": torch.ones(4, 2, 2, 1, dtype=torch.long),
            "image_sizes": torch.tensor([[8, 8], [8, 8], [16, 16], [16, 16]]),
            "aspect_ratio_ids": torch.tensor([[1, 0], [2, 0], [1, 1], [2, 2]]),
            "pixel_attention_mask": torch.ones(4, 2, 4, 4, dtype=torch.long),
            "pixel_values": torch.randn(4, 2, 3, 4, 4),
        }
        mb_sf = _create_minibatch(sf_sample_first, 0, 2)
        assert mb_sf["input_ids"].shape == (2, 1)
        assert mb_sf["cross_attention_mask"].shape == (2, 1, 2, 1)
        assert mb_sf["image_sizes"].shape == (2, 2)
        assert mb_sf["aspect_ratio_ids"].shape == (2, 2)
        assert mb_sf["pixel_attention_mask"].shape == (2, 2, 4, 4)
        assert mb_sf["pixel_values"].shape == (2, 2, 3, 4, 4)

        # Case 3: seq_width == 4 matches video frame count (B, 4, 3, H, W) and audio mel bins / mask.
        sf_av = {
            "input_ids": torch.tensor([[1, 2, 0, 0], [3, 4, 0, 0], [5, 6, 7, 8], [9, 10, 11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]),
            "pixel_values_videos": torch.randn(4, 4, 3, 4, 4),
            "input_features": torch.randn(4, 4, 10),
            "feature_attention_mask": torch.ones(4, 4, dtype=torch.long),
        }
        mb_av = _create_minibatch(sf_av, 0, 2)
        assert mb_av["input_ids"].shape == (2, 2)
        assert mb_av["pixel_values_videos"].shape == (2, 4, 3, 4, 4)
        assert mb_av["input_features"].shape == (2, 4, 10)
        assert mb_av["feature_attention_mask"].shape == (2, 4)

    def test_cached_mnrl_and_chunked_forward_preserve_rgb_and_video_features(self) -> None:
        from sentence_transformers.base.losses.merged_forward import chunked_padded_forward

        class TinyImageTextMod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
                self.emb = nn.Embedding(20, 8)

            def forward(self, features: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
                img_feat = self.conv(features["pixel_values"]).mean(dim=(2, 3))
                mask = features["attention_mask"].unsqueeze(-1).float()
                txt_feat = (self.emb(features["input_ids"]) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                return {
                    "sentence_embedding": img_feat + txt_feat,
                    "token_embeddings": (img_feat + txt_feat).unsqueeze(1),
                    "attention_mask": torch.ones(img_feat.shape[0], 1, dtype=torch.long),
                }

        torch.manual_seed(0)
        sf_img = {
            "input_ids": torch.tensor([[1, 2, 0], [3, 4, 0], [5, 6, 7], [8, 9, 10]]),
            "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1]]),
            "pixel_values": torch.randn(4, 3, 8, 8),
        }
        img_model = nn.Sequential(TinyImageTextMod())
        loss_img = CachedMultipleNegativesRankingLoss(img_model, mini_batch_size=2)(
            [sf_img, {k: v.clone() for k, v in sf_img.items()}], labels=None
        )
        assert torch.isfinite(loss_img)
        tok_embs, tok_mask = chunked_padded_forward(img_model, sf_img, task=None, mini_batch_size=2)
        assert tok_embs.shape == (4, 1, 8)
        assert tok_mask.shape == (4, 1)

        class TinyVideoTextMod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
                self.emb = nn.Embedding(20, 8)

            def forward(self, features: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
                pv = features["pixel_values_videos"]
                bsz, frames, ch, h, w = pv.shape
                vid_feat = (
                    self.conv(pv.reshape(bsz * frames, ch, h, w)).mean(dim=(2, 3)).reshape(bsz, frames, -1).mean(dim=1)
                )
                mask = features["attention_mask"].unsqueeze(-1).float()
                txt_feat = (self.emb(features["input_ids"]) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                return {"sentence_embedding": vid_feat + txt_feat}

        torch.manual_seed(1)
        sf_q = {
            "input_ids": torch.tensor([[1, 2, 0, 0], [3, 4, 0, 0], [5, 6, 7, 8], [9, 10, 11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]),
            "pixel_values_videos": torch.randn(4, 4, 3, 6, 6),
        }
        sf_p = {
            "input_ids": torch.tensor([[2, 3, 0, 0], [4, 5, 0, 0], [6, 7, 8, 9], [10, 11, 12, 13]]),
            "attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]),
            "pixel_values_videos": torch.randn(4, 4, 3, 6, 6),
        }

        def run(mini_batch_size: int) -> tuple[Tensor, Tensor]:
            torch.manual_seed(0)
            model = nn.Sequential(TinyVideoTextMod())
            loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini_batch_size)(
                [sf_q, sf_p], labels=None
            )
            loss.backward()
            return loss.detach(), model[0].conv.weight.grad.clone()

        loss_full, grad_full = run(4)
        loss_chunked, grad_chunked = run(2)
        torch.testing.assert_close(loss_chunked, loss_full, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(grad_chunked, grad_full, rtol=1e-5, atol=1e-6)
