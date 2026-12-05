from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sentence_transformers.sentence_transformer.model import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import StaticEmbedding

logger = logging.getLogger(__name__)


class _MLMHead(nn.Module):
    """BERT-style MLM head whose output projection is tied to the encoder's input embeddings."""

    def __init__(self, embeddings: nn.Embedding, layer_norm_eps: float = 1e-12) -> None:
        super().__init__()
        hidden_size = embeddings.embedding_dim
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.embeddings = embeddings  # tied: a reference to the encoder's parameter, not a copy
        self.bias = nn.Parameter(torch.zeros(embeddings.num_embeddings))

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.norm(F.gelu(self.dense(hidden_states)))
        return F.linear(hidden_states, self.embeddings.weight, self.bias)


class _EnhancedDecoderLayer(nn.Module):
    """The single-layer "enhanced decoder" of RetroMAE.

    Unlike a regular self-attention layer, queries and keys/values come from different streams: the query of position
    ``i`` is ``position_embedding_i + sentence_embedding``, while the keys/values are
    ``[sentence_embedding, token_embedding_1 + position_embedding_1, ...]``. Every position gets its own attention
    mask (``[batch, length, length]``), so each token is reconstructed from a different random context.

    It is written from scratch rather than reusing the encoder's layer class so it works for any encoder architecture
    (BERT, ModernBERT, ...), including those without absolute position embeddings.
    """

    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, layer_norm_eps: float) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.ffn_in = nn.Linear(hidden_size, intermediate_size)
        self.ffn_out = nn.Linear(intermediate_size, hidden_size)
        self.ffn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, query: Tensor, key_value: Tensor, attend: Tensor) -> Tensor:
        """
        Args:
            query: ``[B, L, D]``.
            key_value: ``[B, L, D]``.
            attend: boolean ``[B, L, L]``; ``attend[b, i, j]`` is True if position ``i`` may attend to ``j``.
        """
        batch, length, dim = query.shape

        def split(x: Tensor) -> Tensor:
            return x.view(batch, length, self.num_heads, dim // self.num_heads).transpose(1, 2)

        q, k, v = split(self.q_proj(query)), split(self.k_proj(key_value)), split(self.v_proj(key_value))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attend.unsqueeze(1))
        attn = self.o_proj(attn.transpose(1, 2).reshape(batch, length, dim))
        hidden = self.attn_norm(query + attn)
        return self.ffn_norm(hidden + self.ffn_out(F.gelu(self.ffn_in(hidden))))


class RetroMAELoss(nn.Module):
    def __init__(
        self,
        model: SentenceTransformer,
        encoder_mask_ratio: float = 0.3,
        decoder_mask_ratio: float = 0.5,
        bow_loss_weight: float = 0.0,
        decoder_num_heads: int | None = None,
        decoder_intermediate_size: int | None = None,
        max_decoder_length: int | None = None,
    ) -> None:
        r"""
        Masked auto-encoder pre-training loss from RetroMAE (and, with ``bow_loss_weight > 0``, RetroMAE v2 / DupMAE).
        It is an unsupervised objective that needs only unlabeled text, and trains the *sentence embedding* of the
        encoder to carry enough information to reconstruct the text:

        1. The input is lightly masked (``encoder_mask_ratio``) and encoded. The encoder gets the usual
           masked-language-modeling loss, and its sentence embedding (the CLS vector when using CLS pooling) is the
           bottleneck.
        2. A very shallow, single-layer decoder must reconstruct the *original* text from the sentence embedding and an
           aggressively masked copy of the text (``decoder_mask_ratio``). Every token is predicted from its own random
           subset of the other tokens ("enhanced decoding"). Because the decoder is so weak, the encoder is forced to
           put the information into the sentence embedding.

        With ``bow_loss_weight > 0`` (DupMAE), a bag-of-words loss is added, which makes the encoder's token-level
        outputs predict all tokens of the text as well.

        Masking is performed inside the loss on the tokenized batch, so a plain dataset with one text column suffices.
        After training, only the encoder (your ``SentenceTransformer``) is kept; the decoder and MLM head owned by the
        loss are discarded. Word embeddings of the decoder and the MLM output projection are tied to the encoder's
        input embeddings. The decoder is independent of the encoder architecture, so any encoder works (BERT,
        ModernBERT, ...). Differences with the original implementation: masking is done per token instead of per whole
        word, the MLM head is freshly initialized rather than taken from a masked-language-model checkpoint, and the
        decoder uses its own learned position embeddings.

        Args:
            model (SentenceTransformer): The SentenceTransformer model. It must use a transformer-based first module
                whose sentence embedding has the same dimension as its token embeddings. CLS pooling is recommended.
            encoder_mask_ratio (float): Fraction of tokens masked in the encoder input. The original implementation defaults to 0.3.
                Defaults to 0.3.
            decoder_mask_ratio (float): Fraction of tokens each decoder position cannot see. The original implementation defaults to 0.5.
                Defaults to 0.5.
            bow_loss_weight (float): Weight of the DupMAE bag-of-words loss. 0 disables it (RetroMAE v1). Defaults to 0.
            decoder_num_heads (int, optional): Attention heads of the decoder layer. Defaults to the encoder's
                ``num_attention_heads``.
            decoder_intermediate_size (int, optional): Feed-forward size of the decoder layer. Defaults to the
                encoder's ``intermediate_size``, or 4x the hidden size.
            max_decoder_length (int, optional): Number of learned decoder position embeddings. Defaults to the
                model's ``max_seq_length`` (or 512).

        References:
            * RetroMAE paper: https://huggingface.co/papers/2205.12035
            * RetroMAE v2 (DupMAE) paper: https://huggingface.co/papers/2211.08769
            * `Unsupervised Learning > RetroMAE <../../../examples/sentence_transformer/unsupervised_learning/RetroMAE/README.html>`_

        Requirements:
            1. A transformer-based encoder with ``get_input_embeddings()`` and a tokenizer with a mask token.
            2. Should use a large corpus.

        Inputs:
            +-------------------------+--------+
            | Inputs                  | Labels |
            +=========================+========+
            | single sentences/texts  | none   |
            +-------------------------+--------+

        Returns:
            A dictionary with the ``encoder_mlm``, ``decoder_mlm`` (and ``bow``) loss components, which the trainer
            sums and logs separately.

        Example:
            ::

                from datasets import Dataset
                from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
                from sentence_transformers.sentence_transformer.losses import RetroMAELoss
                from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

                transformer = Transformer("bert-base-uncased")
                pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode="cls")
                model = SentenceTransformer(modules=[transformer, pooling])

                train_dataset = Dataset.from_dict({"text": ["First training text", "Second training text"]})
                loss = RetroMAELoss(model)

                trainer = SentenceTransformerTrainer(model=model, train_dataset=train_dataset, loss=loss)
                trainer.train()
        """
        super().__init__()

        if isinstance(model[0], StaticEmbedding):
            raise ValueError(
                "RetroMAELoss is not compatible with a SentenceTransformer model based on a StaticEmbedding."
            )
        for name, ratio in (("encoder_mask_ratio", encoder_mask_ratio), ("decoder_mask_ratio", decoder_mask_ratio)):
            if not 0.0 < ratio < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {ratio}.")
        if bow_loss_weight < 0:
            raise ValueError(f"bow_loss_weight must be non-negative, got {bow_loss_weight}.")

        transformers_model = model.transformers_model
        tokenizer = model.tokenizer
        if transformers_model is None or tokenizer is None or tokenizer.mask_token_id is None:
            raise ValueError("RetroMAELoss requires a transformer-based model whose tokenizer has a mask token.")

        self.model = model
        self.encoder_mask_ratio = encoder_mask_ratio
        self.decoder_mask_ratio = decoder_mask_ratio
        self.bow_loss_weight = bow_loss_weight
        self.mask_token_id = tokenizer.mask_token_id
        self.vocab_size = len(tokenizer)
        self.register_buffer("special_ids", torch.tensor(sorted(set(tokenizer.all_special_ids)), dtype=torch.long))

        embeddings = transformers_model.get_input_embeddings()
        hidden_size = embeddings.embedding_dim
        if model.get_embedding_dimension() != hidden_size:
            raise ValueError(
                f"The sentence embedding dimension ({model.get_embedding_dimension()}) must equal the token embedding "
                f"dimension ({hidden_size}); remove Dense/projection modules while pre-training."
            )
        config = transformers_model.config
        num_heads = decoder_num_heads or getattr(config, "num_attention_heads", 12)
        intermediate_size = decoder_intermediate_size or getattr(config, "intermediate_size", 4 * hidden_size)
        eps = getattr(config, "layer_norm_eps", None) or getattr(config, "norm_eps", None) or 1e-12
        self.max_decoder_length = max_decoder_length or model.max_seq_length or 512

        # The decoder shares the word embeddings of the encoder (tied, not copied)
        self.mlm_head = _MLMHead(embeddings, eps)
        self.position_embeddings = nn.Embedding(self.max_decoder_length, hidden_size)
        self.embedding_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.decoder_layer = _EnhancedDecoderLayer(hidden_size, num_heads, intermediate_size, eps)
        for module in (self.mlm_head.dense, self.position_embeddings, self.decoder_layer):
            module.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def _is_special(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        return torch.isin(input_ids, self.special_ids.to(input_ids.device)) | (attention_mask == 0)

    def mask_encoder_inputs(self, input_ids: Tensor, special: Tensor) -> tuple[Tensor, Tensor]:
        """BERT-style masking (80% [MASK], 10% random token, 10% unchanged). Returns ``(masked_ids, labels)`` where
        the labels are -100 at non-masked positions."""
        chosen = (torch.rand(input_ids.shape, device=input_ids.device) < self.encoder_mask_ratio) & ~special
        # Guarantee at least one masked token per text so the MLM loss is defined for every row
        no_mask = ~chosen.any(dim=1)
        if no_mask.any():
            scores = torch.rand(input_ids.shape, device=input_ids.device).masked_fill(special, -1.0)
            fallback = F.one_hot(scores.argmax(dim=1), input_ids.size(1)).bool() & ~special
            chosen = chosen | (fallback & no_mask[:, None])
        labels = input_ids.masked_fill(~chosen, -100)
        action = torch.rand(input_ids.shape, device=input_ids.device)
        masked = input_ids.clone()
        masked[chosen & (action < 0.8)] = self.mask_token_id
        random_ids = torch.randint(self.vocab_size, input_ids.shape, device=input_ids.device)
        replace = chosen & (action >= 0.8) & (action < 0.9)
        masked[replace] = random_ids[replace]
        return masked, labels

    def forward(
        self, sentence_features: Iterable[dict[str, Tensor]], labels: Tensor | None = None
    ) -> dict[str, Tensor]:
        (features,) = tuple(sentence_features)
        input_ids, attention_mask = features["input_ids"], features["attention_mask"]
        padding = attention_mask == 0
        special = self._is_special(input_ids, attention_mask)

        # 1. Encoder with MLM on a lightly masked input
        masked_ids, mlm_labels = self.mask_encoder_inputs(input_ids, special)
        output = self.model({**features, "input_ids": masked_ids})
        sentence_embedding, token_embeddings = output["sentence_embedding"], output["token_embeddings"]

        selected = mlm_labels != -100
        losses = {
            "encoder_mlm": F.cross_entropy(self.mlm_head(token_embeddings[selected]).float(), mlm_labels[selected])
        }

        # 2. Enhanced decoding of the original text from the sentence embedding
        length = input_ids.size(1)
        if length > self.max_decoder_length:
            raise ValueError(f"Sequence length {length} exceeds max_decoder_length {self.max_decoder_length}.")
        positions = self.position_embeddings(torch.arange(length, device=input_ids.device))  # [L, D]
        sentence = sentence_embedding[:, None].to(positions.dtype)  # [B, 1, D]
        word = self.mlm_head.embeddings(input_ids).to(positions.dtype)
        key_value = self.embedding_norm(word + positions)
        key_value = torch.cat(
            [sentence, key_value[:, 1:]], dim=1
        )  # the first token slot carries the sentence embedding
        query = positions + sentence

        attend = torch.rand(input_ids.size(0), length, length, device=input_ids.device) >= self.decoder_mask_ratio
        attend &= ~torch.eye(length, dtype=torch.bool, device=input_ids.device)
        attend &= ~padding[:, None, :]
        attend[:, :, 0] = True  # every position sees the sentence embedding
        hidden = self.decoder_layer(query, key_value, attend)

        targets = ~special
        losses["decoder_mlm"] = F.cross_entropy(self.mlm_head(hidden[targets]).float(), input_ids[targets])

        # 3. DupMAE: the token outputs of the encoder must predict the bag of words of the text
        if self.bow_loss_weight > 0:
            logits = self.mlm_head(token_embeddings).float().masked_fill(special[:, :, None], -1000.0)
            pooled = logits.max(dim=1).values  # [B, V]
            weights = torch.zeros(pooled.shape, device=pooled.device)
            weights.scatter_reduce_(1, input_ids, (~special).float(), reduce="amax", include_self=True)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            bow = -(weights * F.log_softmax(pooled, dim=-1)).sum(dim=1).mean()
            losses["bow"] = self.bow_loss_weight * bow
        return losses

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "encoder_mask_ratio": self.encoder_mask_ratio,
            "decoder_mask_ratio": self.decoder_mask_ratio,
            "bow_loss_weight": self.bow_loss_weight,
        }

    @property
    def citation(self) -> str:
        return """
@inproceedings{xiao-etal-2022-retromae,
    title = "{R}etro{MAE}: Pre-Training Retrieval-oriented Language Models Via Masked Auto-Encoder",
    author = "Xiao, Shitao and Liu, Zheng and Shao, Yingxia and Cao, Zhao",
    booktitle = "Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing",
    year = "2022",
    address = "Abu Dhabi, United Arab Emirates",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2022.emnlp-main.35",
    pages = "538--548",
}
"""
