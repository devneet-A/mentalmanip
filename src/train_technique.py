import os

os.environ["USE_HUB_KERNELS"] = "NO"

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from data import SEED, load_data, split_data

TECHNIQUES = [
    "Denial",
    "Evasion",
    "Feigning Innocence",
    "Rationalization",
    "Playing Victim Role",
    "Playing Servant Role",
    "Shaming or Belittlement",
    "Intimidation",
    "Brandishing Anger",
    "Accusation",
    "Persuasion or Seduction",
]

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="FacebookAI/roberta-base")
parser.add_argument("--name", default="technique-roberta-base")
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--warmup_steps", type=int, default=100)
parser.add_argument("--patience", type=int, default=5)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

output_dir = f"results/{args.name}"
if any(Path(output_dir).glob("checkpoint-*")) or Path(output_dir, "best").exists():
    parser.error(f"{output_dir} already contains a run, choose a different --name")

print("GPU available:", torch.cuda.is_available())

df = load_data()
df = df[df["Technique"] != ""]
train, valid, test = split_data(df)
if args.limit:
    train = train.head(args.limit)
    valid = valid.head(args.limit)
    test = test.head(args.limit)
print("Train, validation, test:", len(train), len(valid), len(test))

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(
    args.model,
    num_labels=len(TECHNIQUES),
    problem_type="multi_label_classification",
    id2label=dict(enumerate(TECHNIQUES)),
    label2id={name: i for i, name in enumerate(TECHNIQUES)},
)


def make_labels(text):
    found = text.split(",")
    return [1.0 if name in found else 0.0 for name in TECHNIQUES]


def make_dataset(part):
    encoded = tokenizer(part["Dialogue"].tolist(), truncation=True, max_length=512)
    return Dataset.from_dict({
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": [make_labels(text) for text in part["Technique"]],
    })


def compute_scores(labels, predictions):
    return {
        "exact_match": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, average="micro", zero_division=0),
        "recall": recall_score(labels, predictions, average="micro", zero_division=0),
        "micro_f1": f1_score(labels, predictions, average="micro", zero_division=0),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
    }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = (logits >= 0).astype(int)
    return compute_scores(labels.astype(int), predictions)


training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    learning_rate=args.lr,
    weight_decay=0.01,
    warmup_steps=args.warmup_steps,
    fp16=torch.cuda.is_available(),
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    save_total_limit=1,
    save_only_model=True,
    load_best_model_at_end=True,
    metric_for_best_model="micro_f1",
    greater_is_better=True,
    seed=SEED,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=make_dataset(train),
    eval_dataset=make_dataset(valid),
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
)

trainer.train()
trainer.save_model(f"{output_dir}/best")
print("Best validation micro F1:", trainer.state.best_metric)

result = trainer.predict(make_dataset(test), metric_key_prefix="test")
labels = result.label_ids.astype(int)
predictions = (result.predictions >= 0).astype(int)

test_scores = compute_scores(labels, predictions)
each_f1 = f1_score(labels, predictions, average=None, zero_division=0)
test_scores["f1_per_technique"] = dict(zip(TECHNIQUES, each_f1.tolist()))

print("Test scores:")
for name in ["exact_match", "precision", "recall", "micro_f1", "macro_f1"]:
    print(name, round(test_scores[name], 3))
print("F1 for each technique (number of test dialogues):")
for i, name in enumerate(TECHNIQUES):
    print(" ", name, round(each_f1[i], 3), f"({labels[:, i].sum()})")

with open(f"{output_dir}/test_scores.json", "w") as f:
    json.dump(test_scores, f, indent=2)