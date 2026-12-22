# Pretrained Models

```{eval-rst}
Several Sparse Encoder models have been publicly released on the Hugging Face Hub:

* **Community models**: `All Sparse Encoder models on Hugging Face <https://huggingface.co/models?library=sentence-transformers&other=sparse>`_.

.. note::
    The ``sentence-transformers`` library tag is shared by all four model types, so pair it with the ``sparse`` tag to find only the models that load with :class:`~sentence_transformers.sparse_encoder.model.SparseEncoder`. ``cross-encoder`` and ``multi-vector`` are the equivalents for Cross Encoder and Multi-Vector Encoder models, while dense Sentence Transformer models make up the bulk of what the library tag returns on its own.

Models integrate seamlessly with this simple interface:

.. sidebar:: Loading Models

    Log in with ``hf auth login`` for higher Hugging Face Hub rate limits and access to private or gated models your account can read. See the `login instructions <../installation.html#log-in-to-hugging-face>`_.
```


```python
from sentence_transformers import SparseEncoder

# Download from the 🤗 Hub
model = SparseEncoder("naver/splade-v3")
# Run inference
queries = ["what causes aging fast"]
documents = [
    "UV-A light, specifically, is what mainly causes tanning, skin aging, and cataracts, UV-B causes sunburn, skin aging and skin cancer, and UV-C is the strongest, and therefore most effective at killing microorganisms. Again â\x80\x93 single words and multiple bullets.",
    "Answers from Ronald Petersen, M.D. Yes, Alzheimer's disease usually worsens slowly. But its speed of progression varies, depending on a person's genetic makeup, environmental factors, age at diagnosis and other medical conditions. Still, anyone diagnosed with Alzheimer's whose symptoms seem to be progressing quickly â\x80\x94 or who experiences a sudden decline â\x80\x94 should see his or her doctor.",
    "Bell's palsy and Extreme tiredness and Extreme fatigue (2 causes) Bell's palsy and Extreme tiredness and Hepatitis (2 causes) Bell's palsy and Extreme tiredness and Liver pain (2 causes) Bell's palsy and Extreme tiredness and Lymph node swelling in children (2 causes)",
]
query_embeddings = model.encode_query(queries)
document_embeddings = model.encode_document(documents)
print(query_embeddings.shape, document_embeddings.shape)
# [1, 30522] [3, 30522]

# Get the similarity scores for the embeddings
similarities = model.similarity(query_embeddings, document_embeddings)
print(similarities)
# tensor([[11.3768, 10.8296,  4.3457]])
```


## Core Sparse Encoder Models

[MS MARCO Passage Retrieval](https://github.com/microsoft/MSMARCO-Passage-Ranking) serves as the gold standard dataset, featuring authentic user queries from Bing search engine paired with expertly annotated relevant text passages. Models trained on this benchmark demonstrate exceptional effectiveness as embedding models for production search systems. Performance scores reflect evaluation on this dataset, it's a good indication but shouldn't be the only parameters to take into account.

[BEIR (Benchmarking IR)](https://github.com/beir-cellar/beir) provides a heterogeneous benchmark for evaluation of information retrieval models across in our case 13 diverse datasets. The avg nDCG@10 scores represent the average performance across all 13 datasets.

The scores below come from published evaluations. These models represent the backbone of sparse neural retrieval:

| Model Name                                                                                                                                                | MS MARCO MRR@10 | BEIR-13 avg nDCG@10 | Parameters           |
|-----------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------:|:-------------------:|---------------------:|
| [Linkup-Platform/linkup-racine-sparse](https://huggingface.co/Linkup-Platform/linkup-racine-sparse)                                                       | NA              | **59.3**            | 150M                 |
| [lightonai/SlideOn](https://huggingface.co/lightonai/SlideOn)                                                                                             | NA              | 58.7                | 174M                 |
| [nlpai-lab/KURE-Sparse-base](https://huggingface.co/nlpai-lab/KURE-Sparse-base)                                                                           | NA              | 58.6                | 593M                 |
| [lightonai/mSlideOn](https://huggingface.co/lightonai/mSlideOn)                                                                                           | NA              | 58.1                | 339M                 |
| [Linkup-Platform/linkup-sparseup-embed-v1](https://huggingface.co/Linkup-Platform/linkup-sparseup-embed-v1)                                               | NA              | 56.4                | 150M                 |
| [Linkup-Platform/linkup-racine-sparse-xs](https://huggingface.co/Linkup-Platform/linkup-racine-sparse-xs)                                                 | NA              | 55.5                | 17M                  |
| [omai-research/milco-650m](https://huggingface.co/omai-research/milco-650m)                                                                               | NA              | 55.5                | 593M                 |
| [opensearch-project/opensearch-neural-sparse-encoding-asym-v1](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-asym-v1)       | NA              | 55.5                | 41M query / 137M doc |
| [nlpai-lab/KURE-Sparse-nano](https://huggingface.co/nlpai-lab/KURE-Sparse-nano)                                                                           | NA              | 53.2                | 149M                 |
| [opensearch-project/opensearch-neural-sparse-encoding-v2-distill](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-v2-distill) | NA              | 52.8                | 67M                  |
| [opensearch-project/opensearch-neural-sparse-encoding-v1](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-v1)                 | NA              | 52.4                | 133M                 |
| [naver/splade-v3](https://huggingface.co/naver/splade-v3)                                                                                                 | **40.2**        | 51.7                | 109M                 |
| [ibm-granite/granite-embedding-30m-sparse](https://huggingface.co/ibm-granite/granite-embedding-30m-sparse)                                               | NA              | 50.8                | 30M                  |
| [naver/splade-cocondenser-selfdistil](https://huggingface.co/naver/splade-cocondenser-selfdistil)                                                         | 37.6            | 50.7                | 109M                 |
| [naver/splade_v2_distil](https://huggingface.co/naver/splade_v2_distil)                                                                                   | 36.8            | 50.6                | 67M                  |
| [naver/splade-cocondenser-ensembledistil](https://huggingface.co/naver/splade-cocondenser-ensembledistil)                                                 | 38.0            | 50.5                | 109M                 |
| [naver/splade-v3-distilbert](https://huggingface.co/naver/splade-v3-distilbert)                                                                           | 38.7            | 50.0                | 67M                  |
| [prithivida/Splade_PP_en_v2](https://huggingface.co/prithivida/Splade_PP_en_v2)                                                                           | 37.8            | 49.4                | 109M                 |
| [naver/splade-v3-lexical](https://huggingface.co/naver/splade-v3-lexical)                                                                                 | 40.0            | 49.1                | 109M                 |
| [prithivida/Splade_PP_en_v1](https://huggingface.co/prithivida/Splade_PP_en_v1)                                                                           | 37.2            | 48.7                | 109M                 |
| [naver/splade_v2_max](https://huggingface.co/naver/splade_v2_max)                                                                                         | 34.0            | 46.4                | 67M                  |
| [rasyosef/splade-mini](https://huggingface.co/rasyosef/splade-mini)                                                                                       | 34.1            | 44.5                | 11M                  |
| [rasyosef/splade-tiny](https://huggingface.co/rasyosef/splade-tiny)                                                                                       | 30.9            | 40.6                | 4M                   |
| BM25 (Baseline)                                                                                                                                           | 18.4            | 45.6                | NA                   |

The table omits sparsity and retrieval FLOPS, which affect index storage costs and retrieval latency.

## Inference-Free SPLADE Models

```{eval-rst}
Inference-free Splade uses for the documents part a traditional Splade architecture and for the query part is an :class:`~sentence_transformers.sparse_encoder.modules.SparseStaticEmbedding` module, which just returns a pre-computed score for every token in the query. So for these models we lose the query expansion, but query inference becomes near instant, which is very valuable for speed optimization.
```

| Model Name                                                                                                                                                        | BEIR-13 avg nDCG@10 | Parameters          |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------:|--------------------:|
| [opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte)         | **54.6**            | 0M query / 137M doc |
| [opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill) | 51.7                | 0M query / 67M doc  |
| [opensearch-project/opensearch-neural-sparse-encoding-doc-v2-distill](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v2-distill) | 50.4                | 0M query / 67M doc  |
| [opensearch-project/opensearch-neural-sparse-encoding-doc-v2-mini](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v2-mini)       | 49.7                | 0M query / 23M doc  |
| [opensearch-project/opensearch-neural-sparse-encoding-doc-v1](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v1)                 | 49.0                | 0M query / 133M doc |
| [naver/splade-v3-doc](https://huggingface.co/naver/splade-v3-doc)                                                                                                 | 47.0                | 0M query / 109M doc |

## Model Collections

These are collections of models that are available on the Hugging Face Hub:

- [**SPLADE Models**](https://huggingface.co/collections/sparse-encoder/splade-models-6862be100374b320d826eeaa)
- [**Inference-Free SPLADE Models**](https://huggingface.co/collections/sparse-encoder/inference-free-splade-models-6862be3a1d72eab38920bc6a)
