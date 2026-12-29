import os

os.environ["USE_HUB_KERNELS"] = "NO"

import argparse

import json
from pathlib import Path
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from data import SEED,load_data,split_data
from metrics import compute_scores, print_scores

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="FacebookAI/roberta-base")
parser.add_argument("--name", default="roberta-base")
parser.add_argument("--epochs",type=int,default=10)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--warmup_steps", type=int, default=100)
parser.add_argument("--patience", type=int, default=3)
parser.add_argument("--batch_size",type=int,default=16) 
parser.add_argument("--limit", type=int,default=None)
args =  parser.parse_args()

output_dir = f"results/{args.name}"
# Stop early instead of mixing this run's checkpoints with an older run's.
if any(Path(output_dir).glob("checkpoint-*")) or Path(output_dir, "best").exists():
    parser.error(f"{output_dir} already contains a run, choose a different --name")

print("GPU Available:", torch.cuda.is_available())

train,valid,test = split_data(load_data())
if args.limit :
    train= train.head(args.limit)
    valid = valid.head(args.limit)
    test = test.head(args.limit)

tokenizer =  AutoTokenizer.from_pretrained(args.model) 
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels = 2)

def make_dataset(part):
    encoded = tokenizer(part["Dialogue"].tolist(), truncation= True, max_length= 512)
    return Dataset.from_dict({
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": part["label"].tolist(),
    })

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    scores=  compute_scores(labels,predictions)
    scores.pop("confusion_matrix")
    return scores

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
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    seed=SEED,
    report_to="none",
)

trainer =  Trainer(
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
print("Best Validation Macro F1:", trainer.state.best_metric)
print("saved to:",f"{output_dir}/best")

# load_best_model_at_end=True, so this scores the best checkpoint, not the last one.
logits = trainer.predict(make_dataset(test), metric_key_prefix="test").predictions
test_scores = compute_scores(test["label"].tolist(), np.argmax(logits, axis=-1))
print("Test scores:")
print_scores(test_scores)
with open(f"{output_dir}/test_scores.json", "w") as f:
    json.dump(test_scores, f, indent=2)
