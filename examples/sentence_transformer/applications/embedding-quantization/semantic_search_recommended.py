"""
This script combines a binary FAISS index with memory-mapped int8 embeddings for rescoring.
In particular, it uses binary search with int8 rescoring. The binary search is highly efficient, and its index can be kept
in memory even for massive datasets: it takes (num_dimensions * num_documents / 8) bytes, i.e. 1.19GB for 10 million embeddings.
"""

import time
from pathlib import Path

import faiss
import numpy as np
from datasets import load_dataset

from sentence_transformers import SentenceTransformer
from sentence_transformers.util.quantization import quantize_embeddings, semantic_search_faiss

# Load the model
# NOTE: Because we are only comparing questions here, we will use the "query" prompt for everything.
# Normally you don't use this prompt for documents, but only for the queries
model = SentenceTransformer(
    "mixedbread-ai/mxbai-embed-large-v1",
    prompts={"query": "Represent this sentence for searching relevant passages: "},
    default_prompt_name="query",
)

# Load a corpus with texts
dataset = load_dataset("sentence-transformers/quora-duplicates", "pair-class", split="train").map(
    lambda batch: {"text": [question for pair in zip(batch["sentence1"], batch["sentence2"]) for question in pair]},
    batched=True,
    remove_columns=["sentence1", "sentence2", "label"],
)
max_corpus_size = 100_000
corpus = dataset["text"][:max_corpus_size]

# Apply some default query
query = "How do I become a good programmer?"

# Rebuild all three files together if you change the model or the corpus order.
index_path = "quora_binary.index"
codes_path = "quora_int8.npy"
ranges_path = "quora_ranges.npy"
if all(Path(path).is_file() for path in (index_path, codes_path, ranges_path)):
    binary_index = faiss.read_index_binary(index_path)
    ranges = np.load(ranges_path)
else:
    full_corpus_embeddings = model.encode(corpus, normalize_embeddings=True, show_progress_bar=True)
    ubinary_embeddings = quantize_embeddings(full_corpus_embeddings, "ubinary")
    binary_index = faiss.IndexBinaryFlat(ubinary_embeddings.shape[1] * 8)
    binary_index.add(ubinary_embeddings)
    faiss.write_index_binary(binary_index, index_path)

    # Raw codes have different scales per dimension. Save the calibration used to generate them.
    ranges = np.stack([full_corpus_embeddings.min(axis=0), full_corpus_embeddings.max(axis=0)])
    np.save(ranges_path, ranges)
    np.save(codes_path, quantize_embeddings(full_corpus_embeddings, "int8", ranges=ranges))
    del full_corpus_embeddings, ubinary_embeddings

int8_view = np.load(codes_path, mmap_mode="r")

while True:
    start_time = time.perf_counter()
    query_embeddings = model.encode([query], normalize_embeddings=True)
    embed_time = time.perf_counter() - start_time

    # Retrieve 40 binary matches, then load and rescore just those int8 rows to get the top 10.
    results, search_time = semantic_search_faiss(
        query_embeddings,
        corpus_index=binary_index,
        corpus_precision="ubinary",
        rescore_corpus_embeddings=int8_view,
        ranges=ranges,
        top_k=10,
        rescore_multiplier=4,
    )

    print(f"Encode: {embed_time:.4f} s, search and rescore: {search_time:.4f} s")
    print(f"Query: {query}")
    for hit in results[0]:
        print(f"(Score: {hit['score']:.4f}) {corpus[hit['corpus_id']]}")
    print("")

    query = input("Please enter a question: ")
