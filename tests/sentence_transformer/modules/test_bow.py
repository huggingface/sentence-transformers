from __future__ import annotations

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import BoW, Dense


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bow_precision_with_dense_projection(dtype: torch.dtype) -> None:
    bow = BoW(["apple", "pear"], word_weights={"apple": 0.1})
    dense = Dense(2, 2, bias=False, activation_function=None, init_weight=torch.eye(2))
    model = SentenceTransformer(modules=[bow, dense], device="cpu").to(dtype)

    embeddings = model.encode(["apple " * 100 + "pear", "pear"], convert_to_tensor=True)

    torch.testing.assert_close(embeddings, torch.tensor([[10, 1], [0, 1]], dtype=dtype))
