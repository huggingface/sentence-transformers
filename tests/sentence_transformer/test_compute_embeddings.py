"""
Computes embeddings
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sentence_transformers import SentenceTransformer


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_encode_token_embeddings(stsb_bert_tiny_model: SentenceTransformer, padding_side: str) -> None:
    """
    Test that encode(output_value='token_embeddings') works
    """
    model = stsb_bert_tiny_model
    model.tokenizer.padding_side = padding_side
    sent = [
        "Hello Word, a test sentence",
        "Here comes another sentence",
        "My final sentence",
        "Sentences",
        "Sentence five five five five five five five",
    ]
    emb = model.encode(sent, output_value="token_embeddings", batch_size=2)
    assert len(emb) == len(sent)

    for s, e in zip(sent, emb):
        assert len(model.preprocess([s])["input_ids"][0]) == e.shape[0]


@pytest.mark.parametrize(
    ("model_name", "inputs"),
    [
        (
            "hf-internal-testing/tiny-random-ViTModel",
            [np.zeros((30, 30, 3), dtype=np.uint8), np.full((30, 30, 3), 255, dtype=np.uint8)],
        ),
        (
            "hf-internal-testing/tiny-random-Wav2Vec2Model",
            [
                {"array": np.linspace(-1, 1, 16000, dtype=np.float32), "sampling_rate": 16000},
                {"array": np.linspace(1, -1, 8000, dtype=np.float32), "sampling_rate": 16000},
            ],
        ),
    ],
    ids=["image", "audio"],
)
def test_encode_token_embeddings_without_attention_mask(model_name: str, inputs: list) -> None:
    """
    Image and audio inputs carry no attention_mask, so every token embedding is returned, as Pooling uses them all
    """
    from PIL import Image

    inputs = [Image.fromarray(item) if isinstance(item, np.ndarray) else item for item in inputs]
    model = SentenceTransformer(model_name)
    raw = model.encode(inputs, output_value=None)
    assert "attention_mask" not in raw[0]

    emb = model.encode(inputs, output_value="token_embeddings")
    assert len(emb) == len(inputs)
    for e, r in zip(emb, raw):
        torch.testing.assert_close(e, r["token_embeddings"])


def test_encode_single_sentences(stsb_bert_tiny_model: SentenceTransformer) -> None:
    model = stsb_bert_tiny_model
    dimension = model.get_embedding_dimension()
    # Single sentence
    emb = model.encode("Hello Word, a test sentence")
    assert emb.shape == (dimension,)
    single_embedding = emb

    # Single sentence as list
    emb = model.encode(["Hello Word, a test sentence"])
    assert emb.shape == (1, dimension)
    np.testing.assert_allclose(emb[0], single_embedding, atol=1e-5)

    # Sentence list
    sentences = ["Hello Word, a test sentence", "Here comes another sentence", "My final sentence"]
    emb = model.encode(sentences)
    assert emb.shape == (3, dimension)
    np.testing.assert_allclose(emb.sum(axis=1), [-5.098289, -4.975013, -6.540779], rtol=0, atol=0.002)
    np.testing.assert_allclose(emb, np.stack([model.encode(sentence) for sentence in sentences]), atol=1e-5)


@pytest.mark.parametrize("convert_to_tensor", [False, True])
def test_encode_normalize(
    stsb_bert_tiny_model: SentenceTransformer, inference_device: str, convert_to_tensor: bool
) -> None:
    model = stsb_bert_tiny_model
    sentences = ["Hello Word, a test sentence", "Here comes another sentence", "My final sentence"]
    reference = model.encode(sentences, device="cpu", normalize_embeddings=True, batch_size=2)
    emb = model.encode(
        sentences,
        device=inference_device,
        normalize_embeddings=True,
        batch_size=2,
        convert_to_tensor=convert_to_tensor,
    )
    assert model.device.type == inference_device
    if convert_to_tensor:
        assert isinstance(emb, torch.Tensor)
        assert emb.device.type == inference_device
        emb = emb.cpu().numpy()
    else:
        assert isinstance(emb, np.ndarray)
    assert emb.shape == (3, model.get_embedding_dimension())
    np.testing.assert_allclose(emb, reference, atol=1e-3, rtol=1e-3)
    for norm in np.linalg.norm(emb, axis=1):
        assert abs(norm - 1) < 0.001


def test_encode_tuple_sentences(stsb_bert_tiny_model: SentenceTransformer) -> None:
    model = stsb_bert_tiny_model
    dimension = model.get_embedding_dimension()
    # Input a sentence tuple
    emb = model.encode([("Hello Word, a test sentence", "Second input for model")])
    assert emb.shape == (1, dimension)
    single_embedding = emb[0]
    assert not np.allclose(single_embedding, model.encode("Hello Word, a test sentence"))

    # List of sentence tuples
    pairs = [
        ("Hello Word, a test sentence", "Second input for model"),
        ("My second tuple", "With two inputs"),
        ("Final tuple", "final test"),
    ]
    emb = model.encode(pairs)
    assert emb.shape == (3, dimension)
    np.testing.assert_allclose(emb.sum(axis=1), [-5.307772, -6.655279, -6.159927], rtol=0, atol=0.002)
    np.testing.assert_allclose(emb[0], single_embedding, atol=1e-5)
    np.testing.assert_allclose(emb, np.concatenate([model.encode([pair]) for pair in pairs]), atol=1e-5)


def test_encode_routes_through_module_call(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """encode() must run the forward pass via __call__ so that model.compile() applies to inference."""
    model = stsb_bert_tiny_model
    calls = []
    handle = model.register_forward_hook(lambda module, args, output: calls.append(True))
    try:
        model.encode("Hello world")
    finally:
        handle.remove()
    assert calls, "encode() should invoke the model via __call__, not call forward() directly"
