from __future__ import annotations

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import LSTM, Pooling, Transformer


@pytest.mark.parametrize("bidirectional", [False, True])
def test_transformer_lstm_encode(tmp_path, bidirectional):
    config = BertConfig(vocab_size=7, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    BertModel(config).save_pretrained(tmp_path)
    BertTokenizer(
        vocab={token: i for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"])}
    ).save_pretrained(tmp_path)
    lstm = LSTM(8, 4, bidirectional=bidirectional)
    model = SentenceTransformer(
        modules=[Transformer(str(tmp_path)), lstm, Pooling(lstm.get_embedding_dimension())], device="cpu"
    )
    texts = ["hello world", "hello", ""]
    embeddings = model.encode(texts, convert_to_tensor=True)
    assert embeddings.shape == (3, lstm.get_embedding_dimension())
    assert torch.isfinite(embeddings).all()
    torch.testing.assert_close(embeddings, model.encode(texts, batch_size=1, convert_to_tensor=True))

    features = model.preprocess(texts)
    features["sentence_lengths"] = features["attention_mask"].sum(dim=1)
    with torch.no_grad():
        expected = model(features)["sentence_embedding"]
    torch.testing.assert_close(embeddings, expected)
