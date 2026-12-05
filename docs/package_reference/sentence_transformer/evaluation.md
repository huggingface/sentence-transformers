# Evaluation

`sentence_transformers.sentence_transformer.evaluation` defines different classes, that can be used to evaluate the model during training.

See also the modules from `sentence_transformers.base.evaluation` in [Base > Evaluation](../base/evaluation.rst).

## BinaryClassificationEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.BinaryClassificationEvaluator
```

## EmbeddingSimilarityEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.EmbeddingSimilarityEvaluator
```

## InformationRetrievalEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.InformationRetrievalEvaluator
```

### Evaluating graded relevance

If your relevance judgments (qrels) include a `score` column, preserve it when building `relevant_docs`.
This example uses a bag-of-words model so you can run it locally without downloading weights.

```python
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
from sentence_transformers.sentence_transformer.modules import BoW

queries = {"q1": "refund deadline"}
corpus = {"d1": "refund deadline", "d2": "refund for shipping", "d3": "returns accepted within thirty days"}
qrels = [
    {"query-id": "q1", "corpus-id": "d1", "score": 1},
    {"query-id": "q1", "corpus-id": "d2", "score": 0},
    {"query-id": "q1", "corpus-id": "d3", "score": 3},
]
relevant_docs = {}
for row in qrels:
    relevant_docs.setdefault(row["query-id"], {})[row["corpus-id"]] = row["score"]

model = SentenceTransformer(modules=[BoW(["refund", "deadline", "shipping", "returns", "days"])], device="cpu")
evaluator = InformationRetrievalEvaluator(queries, corpus, relevant_docs, ndcg_at_k=[2])
print(round(evaluator(model)["cosine_ndcg@2"], 4))  # 0.2754
```

The model ranks `d1` and `d2` first, giving gains of 1 and 0. NDCG uses each grade directly as its gain.
Its ideal ranking includes all judgments for the query, so the ideal top two are `d3` and `d1`, with gains of 3 and 1.
Accuracy, precision, recall, MRR, and MAP count any positive grade as relevant. Queries with no positive judgments
are excluded from the averages.

## NanoBEIREvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.NanoBEIREvaluator
```

## NanoRetrievalEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.NanoRetrievalEvaluator
```

## MSEEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.MSEEvaluator
```

## ParaphraseMiningEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.ParaphraseMiningEvaluator
```

## RerankingEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.RerankingEvaluator
```

## TranslationEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.TranslationEvaluator
```

## TripletEvaluator

```{eval-rst}
.. autoclass:: sentence_transformers.sentence_transformer.evaluation.TripletEvaluator
```
