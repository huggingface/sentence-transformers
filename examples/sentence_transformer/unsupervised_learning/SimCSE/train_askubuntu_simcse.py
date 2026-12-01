# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "sentence-transformers[train]>=6.3.0",
# ]
# ///
import logging
from datetime import datetime

from datasets import load_dataset

from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.evaluation import RerankingEvaluator
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

# Set the log level to INFO to get more information
logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Some training parameters. For the example, we use a batch_size of 128, a max sentence length (max_seq_length)
# of 32 word pieces and as model FacebookAI/roberta-base
model_name = "FacebookAI/roberta-base"
batch_size = 128
max_seq_length = 32
num_epochs = 1

output_path = "output/askubuntu-simcse-{}-{}-{}".format(
    model_name, batch_size, datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
)

# Read eval/test datasets, skipping samples without positive examples
test_dataset = load_dataset("sentence-transformers/askubuntu", split="test").filter(lambda x: x["positive"])
eval_dataset = load_dataset("sentence-transformers/askubuntu", split="dev").filter(lambda x: x["positive"])

dev_or_test_questions = set()
for dataset in (eval_dataset, test_dataset):
    dev_or_test_questions.update(dataset["query"])
    dev_or_test_questions.update(question for question_list in dataset["positive"] for question in question_list)
    dev_or_test_questions.update(question for question_list in dataset["negative"] for question in question_list)

# Load questions for training, skipping those that are part of dev or test sets
train_dataset = load_dataset("sentence-transformers/askubuntu-questions", split="train").filter(
    lambda x: x["text"] not in dev_or_test_questions
)
logging.info(train_dataset)

# Because SimCSE uses pairs of positive pairs, with in-batch negatives, we need to convert the dataset accordingly
train_dataset = train_dataset.add_column("identical_text", train_dataset["text"])

# Initialize an SBERT model
word_embedding_model = Transformer(model_name, max_seq_length=max_seq_length)

# Apply mean pooling
pooling_model = Pooling(
    word_embedding_model.get_embedding_dimension(),
    pooling_mode_mean_tokens=True,
    pooling_mode_cls_token=False,
    pooling_mode_max_tokens=False,
)
model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

# As Loss function, we use MultipleNegativesRankingLoss
train_loss = MultipleNegativesRankingLoss(model)

# Create a dev evaluator
dev_evaluator = RerankingEvaluator(eval_dataset, name="AskUbuntu dev")
test_evaluator = RerankingEvaluator(test_dataset, name="AskUbuntu test")

logging.info("Performance before training")
dev_evaluator(model)
test_evaluator(model)

# Prepare training arguments
args = SentenceTransformerTrainingArguments(
    output_dir=output_path,
    num_train_epochs=num_epochs,
    per_device_train_batch_size=batch_size,
    warmup_ratio=0.1,
    eval_strategy="steps",
    eval_steps=0.1,
    logging_steps=0.01,
    learning_rate=5e-5,
    save_strategy="no",
    bf16=True,  # Replace with fp16=True if your GPU lacks BF16 support
)

# Train the model
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    evaluator=dev_evaluator,
    loss=train_loss,
)

logging.info("Start training")
trainer.train()

# Run evaluation
dev_evaluator(model)
test_evaluator(model)

latest_output_path = output_path + "-latest"
model.save_pretrained(latest_output_path)

# (Optional) save the model to the Hugging Face Hub!
# Uploading requires a token with write access, provided via `hf auth login` or `HF_TOKEN`.
model_name = model_name if "/" not in model_name else model_name.split("/")[-1]
try:
    model.push_to_hub(f"{model_name}-askubuntu-simcse")
except Exception:
    logging.error(
        f"Error uploading model to the Hugging Face Hub:\nTo upload it manually, you can run "
        f"`hf auth login`, followed by loading the model using `model = SentenceTransformer({latest_output_path!r})` "
        f"and saving it using `model.push_to_hub('{model_name}-askubuntu-simcse')`."
    )
