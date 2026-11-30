from __future__ import annotations

from sentence_transformers.sentence_transformer.datasets import SentenceLabelDataset
from sentence_transformers.sentence_transformer.readers.input_example import InputExample


def _examples() -> list[InputExample]:
    return [InputExample(texts=[f"A{i}"], label=0) for i in range(4)] + [
        InputExample(texts=[f"B{i}"], label=1) for i in range(4)
    ]


def test_without_replacement_draws_each_sample_once_per_epoch():
    # Regression test: `with_replacement=False` used to be a no-op. `already_seen` was reset
    # at every wrap of the label range, but each label is visited exactly once per pass, so
    # `already_seen[label]` was always empty when a label was visited and the filter never
    # excluded anything. Samples could repeat across draws, exactly like `with_replacement=True`.
    for _ in range(20):
        dataset = SentenceLabelDataset(_examples(), samples_per_label=2, with_replacement=False)
        seen = [example.texts[0] for example in dataset]
        assert len(seen) == 8
        assert len(set(seen)) == 8, f"without replacement, each sample must be drawn once per epoch, got {seen}"


def test_with_replacement_still_samples_with_replacement():
    dataset = SentenceLabelDataset(_examples(), samples_per_label=2, with_replacement=True)
    seen = [example.texts[0] for example in dataset]
    assert len(seen) == 8


def test_without_replacement_terminates_with_odd_group_sizes():
    # 5 examples, 2 per draw: one epoch yields 4 distinct samples, then the epoch restarts.
    examples = [InputExample(texts=[f"s{i}"], label=0) for i in range(5)]
    dataset = SentenceLabelDataset(examples, samples_per_label=2, with_replacement=False)
    seen = [example.texts[0] for example in dataset]
    assert len(set(seen[:4])) == 4
