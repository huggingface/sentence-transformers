# Hard Negative Mining with External Embeddings

If you use a hosted embedding service, you can mine training triplets with `mine_hard_negatives` by wrapping its embedding function in a small adapter. The following example uses a local Transformers model to simulate a service that accepts a batch of texts and returns a list of embedding vectors, so you can run it without an API key.

```python
import numpy as np
import torch
from datasets import Dataset
from transformers import AutoModel, AutoTokenizer

from sentence_transformers.util import dot_score, mine_hard_negatives, pairwise_dot_score

model_id = "sentence-transformers/multi-qa-MiniLM-L6-dot-v1"
tokenizer = AutoTokenizer.from_pretrained(model_id)
encoder = AutoModel.from_pretrained(model_id).eval()


@torch.inference_mode()
def embed_texts(texts: list[str]) -> list[list[float]]:
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    return encoder(**inputs).last_hidden_state[:, 0].tolist()


class ExternalEmbeddingModel:
    device = torch.device("cpu")
    similarity_fn_name = "dot"
    similarity = staticmethod(dot_score)
    similarity_pairwise = staticmethod(pairwise_dot_score)

    def encode(self, texts, batch_size=32, prompt=None, **kwargs):
        embeddings = []
        for start in range(0, len(texts), batch_size):
            batch = [(prompt or "") + text for text in texts[start : start + batch_size]]
            embeddings.extend(embed_texts(batch))
        return np.asarray(embeddings, dtype=np.float32)

    encode_query = encode
    encode_document = encode


dataset = Dataset.from_dict({"query": ["red", "book"], "positive": ["red book", "python book"]})
corpus = ["red book", "python book", "blue book", "python code"]

triplets = mine_hard_negatives(
    dataset,
    ExternalEmbeddingModel(),
    corpus=corpus,
    num_negatives=2,
    batch_size=2,
    output_scores=True,
    use_faiss=False,
)
print(triplets[:])
```

The output contains four triplets, with `scores` holding the positive and negative similarity scores in that order.

To use your own service, replace `embed_texts` and the local model setup with a function that calls the service and returns one embedding per input text in the original order. Set `similarity_fn_name`, `similarity`, and `similarity_pairwise` to match the embedding model's scoring method. This example uses unnormalized CLS embeddings and dot-product similarity, including for the positive and negative scores in each triplet.

The adapter handles explicit prefixes passed via `query_prompt` and `corpus_prompt` (for example, `query_prompt="query: "` and `corpus_prompt="doc: "`). If your service takes separate query and document input types, implement `encode_query` and `encode_document` separately to pass the appropriate input type.

Run this example with Sentence Transformers and `datasets` installed. The first run downloads the public model weights. This minimal adapter is intended for single-process mining with `use_faiss=False`, no embedding cache, and no named prompts.
