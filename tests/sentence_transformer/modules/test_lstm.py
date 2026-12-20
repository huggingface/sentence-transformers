from __future__ import annotations

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import LSTM, Pooling, Transformer


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_transformer_lstm_encode(tmp_path, bidirectional, padding_side):
    config = BertConfig(vocab_size=7, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    BertModel(config).save_pretrained(tmp_path)
    BertTokenizer(
        vocab={token: i for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"])}
    ).save_pretrained(tmp_path)
    lstm = LSTM(8, 4, bidirectional=bidirectional)
    model = SentenceTransformer(
        modules=[Transformer(str(tmp_path)), lstm, Pooling(lstm.get_embedding_dimension())], device="cpu"
    )
    model.tokenizer.padding_side = padding_side
    texts = ["hello world", "hello", ""]
    embeddings = model.encode(texts, convert_to_tensor=True)
    assert embeddings.shape == (3, lstm.get_embedding_dimension())
    assert torch.isfinite(embeddings).all()
    if padding_side == "right":
        torch.testing.assert_close(embeddings, model.encode(texts, batch_size=1, convert_to_tensor=True))

    # Keep BERT's position-dependent embeddings fixed when comparing padded and unpadded LSTM inputs.
    with torch.no_grad():
        features = model[0](model.preprocess(texts))
        mask = features["attention_mask"].bool()
        assert not mask[-1, 0 if padding_side == "left" else -1]
        expected = []
        for tokens, valid in zip(features["token_embeddings"], mask):
            output, _ = lstm.encoder(tokens[valid].unsqueeze(0))
            expected.append(output.mean(dim=1))
    torch.testing.assert_close(embeddings, torch.cat(expected))
