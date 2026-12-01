# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "sentence-transformers[train]>=6.3.0",
# ]
# ///
import logging
from datetime import datetime

from datasets import load_dataset

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator
from sentence_transformers.sentence_transformer.losses import ContrastiveTensionLossInBatchNegatives
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.util import dot_score

# Set the log level to INFO to get more information
logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Training parameters
model_name = "distilbert/distilbert-base-uncased"
batch_size = 128
epochs = 1
max_seq_length = 75

# Save path to store our model
model_save_path = "output/training_stsb_ct-improved-{}-{}".format(
    model_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
)

# Train sentences
# We use 1 Million sentences from Wikipedia to train our model
train_dataset = load_dataset("sentence-transformers/wiki1m-for-simcse", split="train[:1000]")
train_dataset = train_dataset.map(lambda x: {"text": x["text"].strip()})
print(train_dataset)

# Download and load STSb
dev_sts_dataset = load_dataset("sentence-transformers/stsb", split="validation")
test_sts_dataset = load_dataset("sentence-transformers/stsb", split="test")

dev_evaluator = EmbeddingSimilarityEvaluator(
    dev_sts_dataset["sentence1"],
    dev_sts_dataset["sentence2"],
    dev_sts_dataset["score"],
    name="sts-dev",
)

test_evaluator = EmbeddingSimilarityEvaluator(
    test_sts_dataset["sentence1"],
    test_sts_dataset["sentence2"],
    test_sts_dataset["score"],
    name="sts-test",
)

# Initialize an SBERT model
word_embedding_model = Transformer(model_name, max_seq_length=max_seq_length)
pooling_model = Pooling(word_embedding_model.get_embedding_dimension())
model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

# Loss
train_loss = ContrastiveTensionLossInBatchNegatives(model, scale=1, similarity_fct=dot_score)

# Prepare the training arguments
args = SentenceTransformerTrainingArguments(
    output_dir=model_save_path,
    num_train_epochs=epochs,
    per_device_train_batch_size=batch_size,
    warmup_ratio=0.1,
    eval_strategy="steps",
    eval_steps=0.1,
    logging_steps=0.01,
    learning_rate=5e-5,
    save_strategy="no",
    bf16=True,  # Replace with fp16=True if your GPU lacks BF16 support
)

# Trainer
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    evaluator=dev_evaluator,
    loss=train_loss,
)

# Train the model
trainer.train()

dev_evaluator(model)
test_evaluator(model)

final_output_path = model_save_path + "-final"
model.save_pretrained(final_output_path)

# (Optional) save the model to the Hugging Face Hub!
# Uploading requires a token with write access, provided via `hf auth login` or `HF_TOKEN`.
model_name = model_name if "/" not in model_name else model_name.split("/")[-1]
try:
    model.push_to_hub(f"{model_name}-stsb-ct")
except Exception:
    logging.error(
        f"Error uploading model to the Hugging Face Hub:\nTo upload it manually, you can run "
        f"`hf auth login`, followed by loading the model using `model = SentenceTransformer({final_output_path!r})` "
        f"and saving it using `model.push_to_hub('{model_name}-stsb-ct')`."
    )
