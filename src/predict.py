import os

os.environ["USE_HUB_KERNELS"] = "NO"

import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--detect", default="roberta-base-lr2e-5-v2")
parser.add_argument("--technique", default="technique-roberta-base")
args = parser.parse_args()


def load(name):
    folder = f"results/{name}/best"
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    model.eval()
    return tokenizer, model


def get_logits(tokenizer, model, dialogue):
    inputs = tokenizer(dialogue, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        return model(**inputs).logits[0]


detect_tokenizer, detect_model = load(args.detect)
tech_tokenizer, tech_model = load(args.technique)

print("Type a dialogue, one line at a time, such as Person1: Hello")
print("Press Enter on an empty line to get the answer. Type quit to stop.")

while True:
    lines = []
    while True:
        line = input("> ").strip()
        if line == "" or line.lower() == "quit":
            break
        lines.append(line)
    if line.lower() == "quit":
        break
    if not lines:
        continue

    dialogue = "\n".join(lines)
    logits = get_logits(detect_tokenizer, detect_model, dialogue)
    chance = torch.softmax(logits, dim=-1)[1].item()
    if chance <= 0.5:
        print("Manipulative: NO | chance:", round(chance, 3))
        print()
        continue

    print("Manipulative: YES | chance:", round(chance, 3))
    tech_logits = get_logits(tech_tokenizer, tech_model, dialogue)
    tech_chances = torch.sigmoid(tech_logits).tolist()
    ranked = sorted(enumerate(tech_chances), key=lambda pair: pair[1], reverse=True)
    names = [tech_model.config.id2label[i] for i, c in ranked if c >= 0.5]
    if names:
        print("Technique:", ", ".join(names))
    else:
        best_i, best_chance = ranked[0]
        print("Technique: not sure, closest is", tech_model.config.id2label[best_i], round(best_chance, 3))
    print()