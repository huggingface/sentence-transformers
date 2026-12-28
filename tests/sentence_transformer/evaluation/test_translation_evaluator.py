"""
Tests the correct computation of evaluation scores from TranslationEvaluator
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import TranslationEvaluator
from sentence_transformers.sentence_transformer.modules import BoW, Pooling, WordEmbeddings
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer
from sentence_transformers.sparse_encoder.evaluation import SparseTranslationEvaluator
from sentence_transformers.util import cos_sim


def test_translation_scores_in_blocks_and_keeps_first_match(capsys):
    model = SentenceTransformer(modules=[BoW(["alpha", "beta"])], device="cpu")
    sources = ["alpha"] * 512 + ["beta beta"] * 512 + ["alpha unknown", "beta"]
    targets = ["alpha"] * 512 + ["beta"] * 514
    block_sizes = []

    def similarity_fct(source, target):
        assert not torch.is_grad_enabled()
        block_sizes.append(len(source))
        return source @ target.T

    metrics = TranslationEvaluator(sources, targets, print_wrong_matches=True, similarity_fct=similarity_fct)(model)

    assert block_sizes == [512, 512, 2]
    assert metrics["src2trg_accuracy"] == 1025 / 1026
    assert metrics["trg2src_accuracy"] == 1024 / 1026
    output = capsys.readouterr().out
    assert "Source 1024 is most similar to target 0 instead of target 1024" in output
    assert "True Target: beta (Score: 0.0000)" in output


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_translation_low_precision_near_matches(dtype):
    words = WordEmbeddings(WhitespaceTokenizer(vocab=["alpha", "near"]), torch.tensor([[1.0, 0.0], [1.0, 0.01]]))
    model = SentenceTransformer(modules=[words, Pooling(2)], device="cpu").to(dtype=dtype)
    sentences = ["alpha"] * 512 + ["near"]

    metrics = TranslationEvaluator(sentences, sentences)(model)

    assert metrics["src2trg_accuracy"] == metrics["trg2src_accuracy"] == 1.0


@pytest.mark.parametrize(
    "similarity_fn_name,similarity_fct,expected", [("cosine", None, 0.5), ("dot", None, 0.0), ("dot", cos_sim, 0.5)]
)
def test_translation_configured_similarity_under_autocast(similarity_fn_name, similarity_fct, expected):
    model = SentenceTransformer(modules=[BoW(["alpha", "beta"])], similarity_fn_name=similarity_fn_name, device="cpu")
    evaluator = TranslationEvaluator(["alpha", "beta"], ["alpha", "alpha alpha"], similarity_fct=similarity_fct)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        metrics = evaluator(model)

    assert metrics["src2trg_accuracy"] == expected
    assert metrics["trg2src_accuracy"] == 0.5


def test_repeated_sentences_count_as_correct_matches(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """A repeated sentence ties with its own copy, and argmax takes the lowest index, so every
    later copy was counted wrong. Both indices are correct: the sentences are the same string."""
    model = stsb_bert_tiny_model
    sentences = ["the cat sat on the mat", "hello there", "a dog barked loudly", "hello there"]

    evaluator = TranslationEvaluator(source_sentences=sentences, target_sentences=sentences)
    metrics = evaluator(model)

    assert metrics["src2trg_accuracy"] == 1.0
    assert metrics["trg2src_accuracy"] == 1.0


def test_mismatched_pairs_still_count_as_wrong(stsb_bert_tiny_model: SentenceTransformer) -> None:
    model = stsb_bert_tiny_model
    sources = ["the cat sat on the mat", "a dog barked loudly"]
    targets = ["a dog barked loudly", "the cat sat on the mat"]

    evaluator = TranslationEvaluator(source_sentences=sources, target_sentences=targets)
    metrics = evaluator(model)

    assert metrics["src2trg_accuracy"] == 0.0
    assert metrics["trg2src_accuracy"] == 0.0


@pytest.mark.parametrize(
    ("sources", "targets", "expected_src2trg", "expected_trg2src"),
    [
        (["hi", "hello", "bye"], ["salut", "bonjour", "au revoir"], 1 / 3, 1 / 3),
        (["hello", "hello", "bye"], ["salut", "bonjour", "au revoir"], 1 / 3, 2 / 3),
        (["hi", "hello", "bye"], ["salut", "salut", "au revoir"], 2 / 3, 1 / 3),
    ],
)
def test_tied_scores_only_credit_matching_text(sources, targets, expected_src2trg, expected_trg2src):
    model = Mock()
    model.encode.return_value = [torch.ones(2) for _ in sources]
    model.similarity = cos_sim

    metrics = TranslationEvaluator(source_sentences=sources, target_sentences=targets)(model)

    assert metrics["src2trg_accuracy"] == expected_src2trg
    assert metrics["trg2src_accuracy"] == expected_trg2src


@pytest.mark.parametrize("evaluator_cls", [TranslationEvaluator, SparseTranslationEvaluator])
@pytest.mark.parametrize(
    ("sources", "targets", "message"),
    [
        ([], [], "at least one"),
        (["a"], ["b", "c"], "must have the same length"),
    ],
)
def test_translation_rejects_invalid_inputs(evaluator_cls, sources, targets, message) -> None:
    with pytest.raises(ValueError, match=message):
        evaluator_cls(sources, targets)
