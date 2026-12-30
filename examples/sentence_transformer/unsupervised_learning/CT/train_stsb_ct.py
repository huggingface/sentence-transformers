# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "sentence-transformers[train]>=6.3.0",
# ]
# ///
import logging
import random
import traceback
from datetime import datetime

from datasets import load_dataset

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator
from sentence_transformers.sentence_transformer.losses import ContrastiveTensionLoss
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.training_args import SentenceTransformerTrainingArguments

# Set the log level to INFO to get more information
logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Training parameters
model_name = "distilbert/distilbert-base-uncased"
batch_size = 16
pos_neg_ratio = 8  # batch_size must be divisible by pos_neg_ratio
num_epochs = 1
max_seq_length = 75

# Save path to store our model
output_dir = "output/train_stsb_ct-{}-{}".format(model_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

# We use 1 Million sentences from Wikipedia to train our model
train_dataset = load_dataset("sentence-transformers/wiki1m-for-simcse", split="train")
train_dataset = train_dataset.filter(lambda example: len(example["text"].strip()) >= 10)
logging.info(train_dataset)


# Generate sentence pairs for ContrastiveTensionLoss
def to_ct_pairs(sample, pos_neg_ratio=8):
    pos_neg_ratio = 1 / pos_neg_ratio
    return {
        "text1": sample["text"],
        "text2": sample["text"] if random.random() < pos_neg_ratio else random.choice(train_dataset)["text"],
    }


train_dataset = train_dataset.map(to_ct_pairs, fn_kwargs={"pos_neg_ratio": pos_neg_ratio}, remove_columns=["text"])
logging.info(train_dataset)
logging.info(train_dataset[0])

# Download and load STSb
eval_sts_dataset = load_dataset("sentence-transformers/stsb", split="validation")
test_sts_dataset = load_dataset("sentence-transformers/stsb", split="test")

dev_evaluator = EmbeddingSimilarityEvaluator(
    sentences1=eval_sts_dataset["sentence1"],
    sentences2=eval_sts_dataset["sentence2"],
    scores=eval_sts_dataset["score"],
    name="sts-dev",
)
test_evaluator = EmbeddingSimilarityEvaluator(
    sentences1=test_sts_dataset["sentence1"],
    sentences2=test_sts_dataset["sentence2"],
    scores=test_sts_dataset["score"],
    name="sts-test",
)

# Initialize an SBERT model
word_embedding_model = Transformer(model_name, max_seq_length=max_seq_length)
pooling_model = Pooling(word_embedding_model.get_embedding_dimension())
model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

# Let's evaluate the model before training
dev_evaluator(model)
test_evaluator(model)

# As loss, we use ContrastiveTensionLoss
train_loss = ContrastiveTensionLoss(model)

# Prepare the training arguments
args = SentenceTransformerTrainingArguments(
    output_dir=output_dir,
    num_train_epochs=num_epochs,
    per_device_train_batch_size=batch_size,
    warmup_steps=0,
    learning_rate=1e-5,
    weight_decay=0,
    eval_strategy="steps",
    eval_steps=1000,
    save_strategy="steps",
    save_steps=1000,
    logging_steps=100,
    bf16=False,  # Set to True for BF16, or replace with fp16=True on GPUs without BF16 support
    optim="rmsprop",
)

# Train the model
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    loss=train_loss,
    evaluator=dev_evaluator,
)
trainer.train()

logging.info("Evaluating after training")
dev_evaluator(model)
test_evaluator(model)

# Save the trained & evaluated model locally
final_output_dir = f"{output_dir}/final"
model.save_pretrained(final_output_dir)

# (Optional) save the model to the Hugging Face Hub!
# Uploading requires a token with write access, provided via `hf auth login` or `HF_TOKEN`.
model_name = model_name if "/" not in model_name else model_name.split("/")[-1]
try:
    model.push_to_hub(f"{model_name}-stsb-ct")
except Exception:
    logging.error(
        f"Error uploading model to the Hugging Face Hub:\n{traceback.format_exc()}To upload it manually, you can run "
        f"`hf auth login`, followed by loading the model using `model = SentenceTransformer({final_output_dir!r})` "
        f"and saving it using `model.push_to_hub('{model_name}-stsb-ct')`."
    )
