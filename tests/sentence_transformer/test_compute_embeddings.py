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


def test_audio_embedding_ignores_padded_frames(tmp_path) -> None:
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    config = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_conv_pos_embedding_groups=2,
        conv_dim=(8, 8, 8),
        conv_kernel=(10, 3, 3),
        conv_stride=(5, 2, 2),
        feat_extract_norm="layer",
    )
    Wav2Vec2Model(config).save_pretrained(tmp_path)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save_pretrained(tmp_path)
    (tmp_path / "vocab.json").write_text('{"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4}')

    model = SentenceTransformer(str(tmp_path), device="cpu")
    rng = np.random.default_rng(42)
    clips = [{"array": rng.standard_normal(n).astype(np.float32), "sampling_rate": 16000} for n in (800, 2400)]

    solo = model.encode(clips[:1], convert_to_tensor=True)
    batched = model.encode(clips, convert_to_tensor=True)
    torch.testing.assert_close(batched[0], solo[0], atol=1e-5, rtol=1e-5)

    # The shorter clip should retain exactly its own frames in token output.
    solo_frames = model.encode(clips[:1], output_value="token_embeddings")
    batch_frames = model.encode(clips, output_value="token_embeddings")
    torch.testing.assert_close(batch_frames[0], solo_frames[0], atol=1e-5, rtol=1e-5)
