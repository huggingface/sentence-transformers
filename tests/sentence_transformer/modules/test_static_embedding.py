from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from packaging.version import Version
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from transformers import __version__ as transformers_version

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules.static_embedding import StaticEmbedding

skip_if_transformers_5_or_higher = pytest.mark.skipif(
    Version(transformers_version) >= Version("5.0.0rc0"), reason="Transformers version is v5.0.0rc0 or higher."
)


def test_initialization_with_embedding_weights(tokenizer: Tokenizer, embedding_weights) -> None:
    model = StaticEmbedding(tokenizer, embedding_weights=embedding_weights)
    assert model.embedding.weight.shape == (30522, 768)


def test_initialization_with_embedding_dim(tokenizer: Tokenizer) -> None:
    model = StaticEmbedding(tokenizer, embedding_dim=768)
    assert model.embedding.weight.shape == (30522, 768)


def test_tokenize(static_embedding: StaticEmbedding) -> None:
    texts = ["Hello world!", "", "How are you?"]
    first, _, last = static_embedding.tokenizer.encode_batch(texts, add_special_tokens=False)
    tokens = static_embedding.preprocess(texts)
    torch.testing.assert_close(tokens["input_ids"], torch.tensor(first.ids + last.ids))
    torch.testing.assert_close(tokens["offsets"], torch.tensor([0, len(first), len(first)]))


def test_tokenize_empty_batch(static_embedding: StaticEmbedding) -> None:
    tokens = static_embedding.preprocess([])
    assert tokens["input_ids"].shape == (0,)
    assert tokens["offsets"].shape == (0,)


def test_tokenize_after_transformers_tokenizer_call(tokenizer: Tokenizer) -> None:
    transformers_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]")
    texts = ["Hello", "This sentence is a bit longer than the first one."]
    static_embedding = StaticEmbedding(transformers_tokenizer, embedding_dim=32)
    expected = static_embedding.preprocess(texts)

    transformers_tokenizer(texts, padding=True, truncation=True, max_length=4)
    torch.testing.assert_close(static_embedding.preprocess(texts), expected)
    new_embedding = StaticEmbedding(transformers_tokenizer, embedding_dim=32)
    torch.testing.assert_close(new_embedding.preprocess(texts), expected)


def test_replace_tokenizer_and_save(tmp_path: Path) -> None:
    model = StaticEmbedding(Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]")), embedding_dim=2)
    vocab = {"[UNK]": 0, "b": 1, "a": 2}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    if hasattr(tokenizer, "compile"):
        from tokenizers import Padding, Truncation

        tokenizer.padding = Padding(length=4)
        tokenizer.truncation = Truncation(max_length=2)
    else:
        tokenizer.enable_padding(length=4)
        tokenizer.enable_truncation(max_length=2)

    model.tokenizer = tokenizer
    model.save(str(tmp_path))
    for module in (model, StaticEmbedding.load(str(tmp_path))):
        assert module.tokenizer.get_vocab() == vocab
        features = module.preprocess(["a", "b a b"])
        assert features["input_ids"].tolist() == [2, 1, 2]
        assert features["offsets"].tolist() == [0, 1]


def test_forward(static_embedding: StaticEmbedding) -> None:
    texts = ["Hello world!", "How are you?"]
    tokens = static_embedding.preprocess(texts)
    output = static_embedding(tokens)
    assert "sentence_embedding" in output


def test_save_and_load(tmp_path: Path, static_embedding: StaticEmbedding) -> None:
    save_dir = tmp_path / "model"
    save_dir.mkdir()
    static_embedding.save(str(save_dir))

    loaded_model = StaticEmbedding.load(str(save_dir))
    assert loaded_model.embedding.weight.shape == static_embedding.embedding.weight.shape


@skip_if_transformers_5_or_higher()  # Model2vec distillation is not yet compatible with transformers v5+
def test_from_distillation() -> None:
    pytest.importorskip("model2vec", exc_type=ImportError)
    model = StaticEmbedding.from_distillation("sentence-transformers-testing/stsb-bert-tiny-safetensors", pca_dims=32)
    # The shape has been 29528 for <0.5.0, 29525 for 0.5.0, and 29524 for >=0.6.0, so let's make a safer test
    # that checks the first dimension is close to 29525 and the second dimension is 32.
    assert abs(model.embedding.weight.shape[0] - 29525) < 5
    assert model.embedding.weight.shape[1] == 32


@pytest.mark.parametrize(
    "device_kwargs", [{}, {"device": None}, {"device": "cpu"}, {"device": "cuda:1"}, {"device": "mps"}]
)
def test_from_distillation_passes_device_to_model2vec(
    monkeypatch: pytest.MonkeyPatch, device_kwargs: dict[str, str | None]
) -> None:
    captured: dict[str, Any] = {}
    dummy = SimpleNamespace(
        embedding=np.zeros((1, 3), dtype=np.float32),
        tokenizer=Tokenizer(WordLevel({"test": 0})),
    )

    def fake_distill(
        model_name: str,
        vocabulary: list[str] | None = None,
        device: str | None = None,
        pca_dims: int | None = 256,
        apply_zipf: bool = True,
        use_subword: bool = True,
        quantize_to: str = "float32",
        sif_coefficient: float | None = 1e-4,
        token_remove_pattern: str | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        captured["model_name"] = model_name
        captured["device"] = device
        return dummy

    distill_mod = SimpleNamespace(distill=fake_distill)
    monkeypatch.setitem(sys.modules, "model2vec.distill", distill_mod)

    StaticEmbedding.from_distillation("dummy-teacher", **device_kwargs)
    assert captured == {"model_name": "dummy-teacher", "device": device_kwargs.get("device")}


def test_from_model2vec() -> None:
    pytest.importorskip("model2vec", exc_type=ImportError)
    model = StaticEmbedding.from_model2vec("minishlab/M2V_base_output")
    assert model.embedding.weight.shape == (29528, 256)


def test_load_model2vec_mapping_and_weights(tmp_path: Path) -> None:
    # model2vec stores vocabulary-quantized / weighted models as "embeddings" plus a per-token "mapping" into
    # those rows and per-token "weights", and averages embeddings[mapping[token_id]] * weights[token_id].
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "foo": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    mapping = torch.tensor([0, 2, 1, 2])
    weights = torch.tensor([1.0, 0.5, 2.0, 4.0], dtype=torch.float64)
    save_file({"embeddings": embeddings, "mapping": mapping, "weights": weights}, str(tmp_path / "model.safetensors"))

    static_embedding = StaticEmbedding.load(str(tmp_path))
    expected = (embeddings[mapping] * weights[:, None]).float()
    assert torch.equal(static_embedding.embedding.weight.data, expected)

    texts = ["hello world", "foo"]
    output = static_embedding(static_embedding.preprocess(texts))
    assert torch.allclose(output["sentence_embedding"], torch.tensor([[0.25, 1.25], [4.0, 4.0]]))

    static_embedding.save(str(tmp_path))
    reloaded = StaticEmbedding.load(str(tmp_path))
    reloaded_output = reloaded(reloaded.preprocess(texts))
    torch.testing.assert_close(reloaded_output["sentence_embedding"], output["sentence_embedding"], rtol=0, atol=0)


@pytest.mark.parametrize("embedding_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.float32])
def test_load_model2vec_small_weights(tmp_path: Path, embedding_dtype: torch.dtype, weight_dtype: torch.dtype) -> None:
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    embeddings = torch.tensor([[0.0, 0.0], [1e-4, 2e-4]], dtype=embedding_dtype)
    weights = torch.tensor([1.0, 1e-4], dtype=weight_dtype)
    save_file({"embeddings": embeddings, "weights": weights}, str(tmp_path / "model.safetensors"))

    model = StaticEmbedding.load(str(tmp_path))
    output = model(model.preprocess(["hello"]))["sentence_embedding"]
    expected_dtype = torch.float64 if embedding_dtype == torch.float64 else torch.float32
    expected = (embeddings[1:].double() * weights[1].double()).to(expected_dtype)
    torch.testing.assert_close(output, expected, rtol=1e-6, atol=0)


def test_load_model2vec_int8_embeddings(tmp_path: Path) -> None:
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    embeddings = torch.tensor([[0, 0], [127, -3], [-64, 9]], dtype=torch.int8)
    save_file({"embeddings": embeddings}, str(tmp_path / "model.safetensors"))

    model = StaticEmbedding.load(str(tmp_path))
    assert model.embedding.weight.dtype == torch.float32
    output = model(model.preprocess(["hello world", "world"]))["sentence_embedding"]
    torch.testing.assert_close(output, torch.tensor([[31.5, 3.0], [-64.0, 9.0]]))


def test_from_model2vec_mapping_and_weights(tmp_path: Path) -> None:
    pytest.importorskip("model2vec", exc_type=ImportError)

    import numpy as np
    from model2vec import StaticModel

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "foo": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    static_model = StaticModel(
        vectors=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32),
        tokenizer=tokenizer,
        weights=np.array([1.0, 0.5, 2.0, 4.0]),
        token_mapping=np.array([0, 2, 1, 2]),
    )
    static_model.save_pretrained(str(tmp_path))

    model = SentenceTransformer(modules=[StaticEmbedding.from_model2vec(str(tmp_path))], device="cpu")
    texts = ["hello world", "foo", "world foo hello"]
    expected = np.stack([StaticModel.from_pretrained(str(tmp_path)).encode(text) for text in texts])
    assert np.allclose(model.encode(texts), expected)


def test_unsupported_modality(static_embedding: StaticEmbedding) -> None:
    from PIL import Image

    model = SentenceTransformer(modules=[static_embedding])
    dummy_image = Image.new("RGB", (10, 10))

    # Image-only input
    with pytest.raises(
        ValueError,
        match="Modality 'image' is not supported by this SentenceTransformer model. Supported modalities: text",
    ):
        model.encode([dummy_image])

    # Mixed text+image input via multimodal dict
    with pytest.raises(
        ValueError,
        match="Modality 'image\\+text' is not supported by this SentenceTransformer model. Supported modalities: text",
    ):
        model.encode([{"text": "a cat", "image": dummy_image}])

    # Mixed-modality batch (a multimodal dict alongside a text-only dict) is inferred as 'message'.
    # The model genuinely cannot handle image, so it is named as the unsupported modality.
    with pytest.raises(
        ValueError,
        match=(
            r"This batch mixes multiple modalities \(image\+text, text\), but this SentenceTransformer "
            r"model does not support image\. Supported modalities: text"
        ),
    ):
        model.encode([{"text": "a cat", "image": dummy_image}, {"text": "a dog"}])


def test_loading_model2vec() -> None:
    model = SentenceTransformer("minishlab/potion-base-8M")
    assert model.get_embedding_dimension() == 256
    assert model.max_seq_length == math.inf

    test_sentences = ["It's so sunny outside!", "The sun is shining outside!"]
    embeddings = model.encode(test_sentences)
    assert embeddings.shape == (2, 256)
    similarity = model.similarity(embeddings[0], embeddings[1])
    assert similarity.item() > 0.7
