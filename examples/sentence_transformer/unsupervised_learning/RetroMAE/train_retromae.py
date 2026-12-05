"""
RetroMAE pre-training of a dense-retrieval encoder on an unlabeled passage corpus.

Usage: python train_retromae.py --model answerdotai/ModernBERT-base --output_dir out --max_steps 3000 [--bow_loss_weight 1.0]

Afterwards, fine-tune ``output_dir`` with a contrastive loss (e.g. MultipleNegativesRankingLoss) as usual.
"""

from __future__ import annotations

import argparse
import logging

from datasets import load_dataset

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.losses import RetroMAELoss
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="bert-base-uncased")
parser.add_argument("--output_dir", default="output/retromae")
parser.add_argument("--dataset", default="Tevatron/msmarco-passage-corpus")
parser.add_argument("--text_column", default="text")
parser.add_argument("--num_samples", type=int, default=200_000)
parser.add_argument("--max_seq_length", type=int, default=128)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--max_steps", type=int, default=3000)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--encoder_mask_ratio", type=float, default=0.3)
parser.add_argument("--decoder_mask_ratio", type=float, default=0.5)
parser.add_argument("--bow_loss_weight", type=float, default=0.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--init_head_from_mlm", action="store_true", help="BERT only: initialize the MLM head from BertForMaskedLM"
)
args = parser.parse_args()

from transformers import set_seed  # noqa: E402

set_seed(args.seed)
transformer = Transformer(args.model, max_seq_length=args.max_seq_length)
model = SentenceTransformer(modules=[transformer, Pooling(transformer.get_embedding_dimension(), pooling_mode="cls")])

dataset = load_dataset(args.dataset, split=f"train[:{args.num_samples}]")
dataset = dataset.select_columns([args.text_column])
if args.text_column != "text":
    dataset = dataset.rename_column(args.text_column, "text")

loss = RetroMAELoss(
    model,
    encoder_mask_ratio=args.encoder_mask_ratio,
    decoder_mask_ratio=args.decoder_mask_ratio,
    bow_loss_weight=args.bow_loss_weight,
)
if args.init_head_from_mlm:
    from transformers import AutoModelForMaskedLM

    mlm = AutoModelForMaskedLM.from_pretrained(args.model)
    transform = mlm.cls.predictions.transform
    loss.mlm_head.dense.load_state_dict(transform.dense.state_dict())
    loss.mlm_head.norm.load_state_dict(transform.LayerNorm.state_dict())
    loss.mlm_head.bias.data.copy_(mlm.cls.predictions.bias.data)
    del mlm
training_args = SentenceTransformerTrainingArguments(
    output_dir=args.output_dir,
    max_steps=args.max_steps,
    per_device_train_batch_size=args.batch_size,
    learning_rate=args.lr,
    warmup_ratio=0.1,
    bf16=True,
    logging_steps=50,
    save_strategy="no",
    report_to="none",
    seed=args.seed,
)
trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=dataset, loss=loss)
trainer.train()
model.save_pretrained(args.output_dir + "/final")
