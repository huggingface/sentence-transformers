<!--- BADGES: START --->

[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97-models-yellow)](https://huggingface.co/models?library=sentence-transformers)
[![GitHub - License](https://img.shields.io/github/license/huggingface/sentence-transformers?logo=github&style=flat&color=green)][#github-license]
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/sentence-transformers?logo=pypi&style=flat&color=blue)][#pypi-package]
[![PyPI - Package Version](https://img.shields.io/pypi/v/sentence-transformers?logo=pypi&style=flat&color=orange)][#pypi-package]
[![Docs - GitHub.io](https://img.shields.io/static/v1?logo=github&style=flat&color=pink&label=docs&message=sentence-transformers)][#docs-package]

<!-- [![PyPI - Downloads](https://img.shields.io/pypi/dm/sentence-transformers?logo=pypi&style=flat&color=green)][#pypi-package] -->

<!--- BADGES: END --->

# Sentence Transformers：向量表示、检索与重排

[English](README.md) · 简体中文

用 Sentence Transformers，你可以把文本编码成向量、检索相关文档，再按相关程度给结果排序。框架提供四类模型，既可以直接调用预训练模型，也可以用自己的数据微调。

| 你想做什么 | 选择哪类模型 |
| --- | --- |
| 为每段文本生成一个稠密向量，方便批量比较相似度 | [Sentence Transformer](https://sbert.net/docs/quickstart.html#sentence-transformer) |
| 把查询和候选段落放在一起打分，给检索结果重新排序 | [Cross Encoder](https://sbert.net/docs/quickstart.html#cross-encoder) |
| 用词表中的词元及其权重表示文本，生成稀疏向量 | [Sparse Encoder](https://sbert.net/docs/quickstart.html#sparse-encoder) |
| 为每个词元保留一个向量，在检索时逐个匹配（如 ColBERT） | [Multi-Vector Encoder](https://sbert.net/docs/quickstart.html#multi-vector-encoder) |

常见应用包括[语义搜索](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)、[文本语义相似度计算](https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html)和[查找同义句](https://sbert.net/examples/sentence_transformer/applications/paraphrase-mining/README.html)。

🤗 Hugging Face 上有超过 [15,000 个预训练模型](https://huggingface.co/models?library=sentence-transformers)可直接使用，其中许多在 [MTEB 文本向量评测榜](https://huggingface.co/spaces/mteb/leaderboard)上名列前茅。要适配自己的任务，可以训练或微调[稠密向量模型](https://sbert.net/docs/sentence_transformer/training_overview.html)、[重排模型](https://sbert.net/docs/cross_encoder/training_overview.html)、[稀疏向量模型](https://sbert.net/docs/sparse_encoder/training_overview.html)和[多向量模型](https://sbert.net/docs/multi_vector_encoder/training_overview.html)。

完整文档见 [www.SBERT.net](https://www.sbert.net)。

## 安装

推荐使用 **Python 3.10 及以上版本**、**[PyTorch 2.2 及以上版本](https://pytorch.org/get-started/locally/)** 和 **[Transformers 5.0 及以上版本](https://github.com/huggingface/transformers)**。

```bash
pip install -U sentence-transformers
```

[安装指南](https://www.sbert.net/docs/installation.html)介绍了如何用 uv、conda 或源码安装，如何配置可编辑安装和 CUDA，以及如何添加可选依赖（`[image]`、`[audio]`、`[video]`、`[train]`、`[onnx]`、`[openvino]` 和 `[dev]`）。

## 快速上手

下面用四个例子介绍各类模型的输入和输出。更多用法见[快速入门](https://www.sbert.net/docs/quickstart.html)。

运行 `hf auth login` 登录 Hugging Face Hub 后，可以获得更高的请求额度，还能访问账号有权读取的私有模型和受限模型。详见[登录说明](https://www.sbert.net/docs/installation.html#log-in-to-hugging-face)。

### 用稠密向量比较句子

先加载预训练的 Sentence Transformer 模型。

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
```

把三个句子一起传给 `encode`。前两句都在说天气，第三句说的是开车去体育场。

```python
sentences = [
    "The weather is lovely today.",
    "It's so sunny outside!",
    "He drove to the stadium.",
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# => (3, 384)
```

返回的 NumPy 数组有三行，每行是一个句子的 384 维向量。把这组向量和自身做两两比较，就能得到相似度矩阵。

```python
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[1.0000, 0.6660, 0.1046],
#         [0.6660, 1.0000, 0.1411],
#         [0.1046, 0.1411, 1.0000]])
```

从矩阵第一行可以看出，第一句与第二句的相似度约为 0.67，与第三句的相似度约为 0.10。

### 给检索结果重新排序

Cross Encoder 会同时读取查询和候选段落，给每一对文本打分。先加载一个预训练的重排模型。

```python
from sentence_transformers import CrossEncoder

# 1. 加载预训练的 CrossEncoder 模型
model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
```

假设有人问“柏林有多少人口？”，我们检索到了三段都提到柏林和人数的文字。用 `predict` 可以按输入顺序拿到每段文字的得分。

```python
# 查询和待打分的候选段落
query = "How many people live in Berlin?"
passages = [
    "Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers.",
    "Berlin has a yearly total of about 135 million day visitors, making it one of the most-visited cities in the European Union.",
    "In 2013 around 600,000 Berliners were registered in one of the more than 2,300 sport and fitness clubs.",
]

# 2a. 逐一计算查询与各段落的相关性
scores = model.predict([(query, passage) for passage in passages])
print(scores)
# => [8.607139 5.506266 6.352977]
```

要直接获取排好序的结果，可以调用 [`model.rank`](https://sbert.net/docs/package_reference/cross_encoder/model.html#sentence_transformers.cross_encoder.model.CrossEncoder.rank)。设置 `return_documents=True` 后，结果里还会包含段落原文。

```python
# 2b. 按与查询的相关程度给段落排序
ranks = model.rank(query, passages, return_documents=True)

print("Query:", query)
for rank in ranks:
    print(f"- #{rank['corpus_id']} ({rank['score']:.2f}): {rank['text']}")
"""
Query: How many people live in Berlin?
- #0 (8.61): Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers.
- #2 (6.35): In 2013 around 600,000 Berliners were registered in one of the more than 2,300 sport and fitness clubs.
- #1 (5.51): Berlin has a yearly total of about 135 million day visitors, making it one of the most-visited cities in the European Union.
"""
```

### 生成稀疏向量

这个例子用 Sparse Encoder 编码同样的三个句子。每个向量有 30,522 维，对应模型的词表。绝大多数位置的值为零，可以用 `SparseEncoder.sparsity` 查看它们所占的比例。

```python

from sentence_transformers import SparseEncoder

# 1. 加载预训练的 SparseEncoder 模型
model = SparseEncoder("naver/splade-cocondenser-ensembledistil")

# 待编码的句子
sentences = [
    "The weather is lovely today.",
    "It's so sunny outside!",
    "He drove to the stadium.",
]

# 2. 调用 model.encode() 生成稀疏向量
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 30522] - 每个向量的维数等于词表大小

# 3. 计算向量之间的相似度
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[   35.629,     9.154,     0.098],
#         [    9.154,    27.478,     0.019],
#         [    0.098,     0.019,    29.553]])

# 4. 查看稀疏度
stats = SparseEncoder.sparsity(embeddings)
print(f"Sparsity: {stats['sparsity_ratio']:.2%}")
# Sparsity: 99.84%
```

### 用多向量模型检索

Multi-Vector Encoder 为每个词元（token）生成一个向量。查询和文档可以分别编码，等到打分时再比较两组向量。这种做法称为后期交互（late interaction），ColBERT 就采用了这种方法。

下面的例子用 MaxSim 计算相关性。对查询里的每个词元，先找出文档中与它最相似的词元，再把这些最高相似度加起来。

```python
from sentence_transformers import MultiVectorEncoder

# 1. 加载预训练的 MultiVectorEncoder 模型
model = MultiVectorEncoder("lightonai/GTE-ModernColBERT-v1")

queries = ["What is the capital of France?"]
documents = [
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
]

# 2. 将查询和文档分别编码为词元向量序列
query_embeddings = model.encode_query(queries)
document_embeddings = model.encode_document(documents)
print(query_embeddings[0].shape, document_embeddings[0].shape)
# (10, 128) (9, 128)  # 每个词元对应一个 128 维向量

# 3. 用后期交互方法 MaxSim 打分
scores = model.similarity(query_embeddings, document_embeddings)
print(scores)
# tensor([[9.6037, 9.4055]])
```

## 预训练模型

预训练模型覆盖 100 多种语言，既有通用模型，也有针对特定任务训练的模型。

- [Sentence Transformer（稠密向量）](https://sbert.net/docs/sentence_transformer/pretrained_models.html)
- [Cross Encoder（重排）](https://sbert.net/docs/cross_encoder/pretrained_models.html)
- [Sparse Encoder（稀疏向量）](https://sbert.net/docs/sparse_encoder/pretrained_models.html)
- [Multi-Vector Encoder（后期交互）](https://sbert.net/docs/multi_vector_encoder/pretrained_models.html)

## 训练

> 如果你用 Claude Code、Codex、Cursor 或 Gemini CLI 等编程助手，可以运行 `hf skills add train-sentence-transformers [--claude] [--global]` 安装 Hugging Face 的 [`train-sentence-transformers` 技能](skills/)，再让助手用你的数据微调模型。

选择要微调的模型后，可以从对应的训练指南和示例入手。

| 模型 | 训练指南 | 示例代码 |
| --- | --- | --- |
| Sentence Transformer | [训练概览](https://www.sbert.net/docs/sentence_transformer/training_overview.html) | [文档示例](https://www.sbert.net/docs/sentence_transformer/training/examples.html) · [GitHub](https://github.com/huggingface/sentence-transformers/tree/main/examples/sentence_transformer/training) |
| Cross Encoder | [训练概览](https://www.sbert.net/docs/cross_encoder/training_overview.html) | [文档示例](https://www.sbert.net/docs/cross_encoder/training/examples.html) · [GitHub](https://github.com/huggingface/sentence-transformers/tree/main/examples/cross_encoder/training) |
| Sparse Encoder | [训练概览](https://www.sbert.net/docs/sparse_encoder/training_overview.html) | [文档示例](https://www.sbert.net/docs/sparse_encoder/training/examples.html) · [GitHub](https://github.com/huggingface/sentence-transformers/tree/main/examples/sparse_encoder/training) |
| Multi-Vector Encoder | [训练概览](https://www.sbert.net/docs/multi_vector_encoder/training_overview.html) | [GitHub](https://github.com/huggingface/sentence-transformers/tree/main/examples/multi_vector_encoder/training) |

框架支持 BERT、RoBERTa、XLM-R、DistilBERT、Electra、BART 等多种 Transformer 架构，可以做多语言和多任务学习。训练过程中可以定期评估模型，选出表现最好的版本。

针对语义检索、同义句挖掘、相似度比较和聚类等任务，可以选用三元组损失、对比损失等训练目标。框架为[稠密向量模型](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html)提供了 20 多种损失函数，为[重排模型](https://www.sbert.net/docs/package_reference/cross_encoder/losses.html)和[稀疏向量模型](https://www.sbert.net/docs/package_reference/sparse_encoder/losses.html)各提供了 10 多种。

## 配套文章

以下 Hugging Face 博客文章介绍了方法原理，并给出完整的训练示例。

**训练指南**

- [训练与微调稠密向量模型](https://huggingface.co/blog/train-sentence-transformers)演示了训练双编码器的完整流程。
- [训练与微调重排模型](https://huggingface.co/blog/train-reranker)介绍如何为“先检索、再重排”的第二阶段训练 Cross Encoder。
- [训练与微调稀疏向量模型](https://huggingface.co/blog/train-sparse-encoder)介绍 SPLADE 等稀疏编码器的训练方法。

**多模态**

- [多模态向量模型与重排模型](https://huggingface.co/blog/multimodal-sentence-transformers)演示如何用同一套接口处理文本、图像、音频和视频。
- [训练与微调多模态向量模型和重排模型](https://huggingface.co/blog/train-multimodal-sentence-transformers)以视觉文档检索为例，介绍多模态模型的训练流程。

**提升效率**

- [Matryoshka 向量模型入门](https://huggingface.co/blog/matryoshka)介绍如何按需截短向量，同时尽量保留检索效果。
- [静态向量模型如何把训练速度提升到 400 倍](https://huggingface.co/blog/static-embeddings)介绍省去注意力机制、适合在 CPU 上运行的模型。
- [用二值量化和标量量化加快检索、降低成本](https://huggingface.co/blog/embedding-quantization)介绍如何在训练后压缩向量。

## 应用示例

| 任务 | 示例 |
| --- | --- |
| 生成句向量 | [稠密向量](https://www.sbert.net/examples/sentence_transformer/applications/computing-embeddings/README.html) · [稀疏向量](https://www.sbert.net/examples/sparse_encoder/applications/computing_embeddings/README.html) |
| 计算文本语义相似度 | [稠密向量](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html) · [稀疏向量](https://www.sbert.net/examples/sparse_encoder/applications/semantic_textual_similarity/README.html) |
| 语义搜索 | [稠密检索](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) · [稀疏检索](https://www.sbert.net/examples/sparse_encoder/applications/semantic_search/README.html) |
| 检索与重排 | [稠密检索、稀疏检索和混合检索](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html) |

还可以用这个框架做[聚类](https://www.sbert.net/examples/sentence_transformer/applications/clustering/README.html)、[同义句挖掘](https://www.sbert.net/examples/sentence_transformer/applications/paraphrase-mining/README.html)、[平行语句挖掘](https://www.sbert.net/examples/sentence_transformer/applications/parallel-sentence-mining/README.html)，以及[多语言图像搜索、聚类和去重](https://www.sbert.net/examples/sentence_transformer/applications/image-search/README.html)。

更多示例见 [examples/sentence_transformer/applications](https://github.com/huggingface/sentence-transformers/tree/main/examples/sentence_transformer/applications)。

## 参与贡献

[贡献指南](CONTRIBUTING.md)介绍了如何准备贡献、使用 AI 工具和搭建开发环境。

## 引用与作者

如果本项目对你的研究有帮助，欢迎引用论文 [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://huggingface.co/papers/1908.10084)。

```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

使用多语言模型时，欢迎引用 [Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation](https://huggingface.co/papers/2004.09813)。

```bibtex
@inproceedings{reimers-2020-multilingual-sentence-bert,
    title = "Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2020",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/2004.09813",
}
```

[论文列表](https://www.sbert.net/docs/publications.html)收录了框架中实现的其他研究成果。

### 维护者

项目由 🤗 Hugging Face 的 [Tom Aarsen](https://github.com/tomaarsen) 维护。遇到问题或有疑问，欢迎提交 issue。

---

本项目最初由达姆施塔特工业大学的 [Ubiquitous Knowledge Processing（UKP）实验室](https://www.ukp.tu-darmstadt.de/)开发。感谢他们为项目打下基础，也感谢他们持续为这一领域做出的贡献。

> 本仓库发布的实验性软件用于补充相关论文的背景与技术细节。

[#docs-package]: https://www.sbert.net/
[#github-license]: https://github.com/huggingface/sentence-transformers/blob/main/LICENSE
[#pypi-package]: https://pypi.org/project/sentence-transformers/
