# RetroMAE

[RetroMAE](https://arxiv.org/abs/2205.12035) ([code](https://github.com/staoxiao/RetroMAE)) and its v2 / DupMAE variant ([paper](https://arxiv.org/abs/2211.08769)) pre-train an encoder so its sentence embedding (CLS) can reconstruct the text: a lightly masked input is encoded, and a one-layer decoder reconstructs the original from the sentence embedding plus an aggressively masked copy of the text. Only unlabeled text is needed.

```python
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import RetroMAELoss
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

transformer = Transformer("answerdotai/ModernBERT-base")
model = SentenceTransformer(modules=[transformer, Pooling(transformer.get_embedding_dimension(), "cls")])
loss = RetroMAELoss(model)  # bow_loss_weight=1.0 enables the DupMAE bag-of-words loss
```

See [train_retromae.py](train_retromae.py) for a full script; afterwards fine-tune the saved model with e.g. `MultipleNegativesRankingLoss`. The loss works with any encoder architecture (BERT, ModernBERT, ...); the ModernBERT port [ModernMAE](https://github.com/yjoonjang/ModernMAE) was used as a reference.
