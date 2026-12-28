# Applications

SentenceTransformers can be used for various use-cases. In these folders, you find several example scripts that showcase how SentenceTransformers can be used

## Computing Embeddings

The [computing-embeddings](computing-embeddings/) folder contains examples how to compute sentence embeddings using SentenceTransformers.

## Clustering

The [clustering](clustering/) folder shows how SentenceTransformers can be used for text clustering, i.e., grouping sentences together based on their similarity.

## Cross-Encoder

SentenceTransformers also support training and inference of [Cross-Encoders](../../cross_encoder/applications/). There, two sentences are presented simultaneously to the transformer network and a score (0...1) is derived indicating the similarity or a label.

## Parallel Sentence Mining

The [parallel-sentence-mining](parallel-sentence-mining/) folder contains examples of how parallel (translated) sentences can be found in two corpora of different languages. For example, you take the English and the Spanish Wikipedia and the script finds and returns all translated English-Spanish sentence pairs.

## Paraphrase Mining

The [paraphrase-mining](paraphrase-mining/) folder contains examples to find all paraphrase sentences in a large set of sentences. The example can be used to find e.g. duplicate questions or duplicate sentences in a set of Millions of questions / sentences.

## Semantic Search

The [semantic-search](semantic-search/) folder shows examples for semantic search: Given a sentence, find in a large collection semantically similar sentences.

## Retrieve & Rerank

The [retrieve_rerank](retrieve_rerank/) folder shows how to combine a bi-encoder for semantic search retrieval and a more powerful re-ranking stage with a cross-encoder.

## Image Search

The [image-search](image-search/) folder shows how to use the image&text-models, which can map images and text to the same vector space. This allows for an image search given a user query.

## Text Summarization

The [text-summarization](text-summarization/) folder shows how SentenceTransformers can be used for extractive summarization: Give a long document, find the k sentences that give a good and short summary of the content.

## Hard Negative Mining with External Embeddings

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

To use your own service, replace `embed_texts` and the local model setup with a function that calls the service and returns one embedding per input text in the original order. Choose the similarity function that matches the embedding model. This example uses unnormalized CLS embeddings and dot-product similarity, including for the positive and negative scores in each triplet.

The adapter handles explicit prefixes passed via `query_prompt` and `corpus_prompt` (for example, `query_prompt="query: "` and `corpus_prompt="doc: "`). If your service takes separate query and document input types, implement `encode_query` and `encode_document` separately to pass the appropriate input type.

Run this example with Sentence Transformers and `datasets` installed. The first run downloads the public model weights. This minimal adapter is intended for single-process mining with `use_faiss=False`, no embedding cache, and no named prompts.
