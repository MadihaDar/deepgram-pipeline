"""
Stage 2: Fine-tune DistilBERT as a binary action-item detector.

Same methodology as the chatbot effectiveness research project:
- Hugging Face Transformers, pre-trained DistilBERT
- 70:30 train/test split, class balance maintained
- Dropout regularization to reduce overfitting
- Learning rate + batch size tuned for the dataset size
- Standard classification metrics: accuracy, precision, recall, F1

Difference from the original project: binary classification
(action item present: yes/no) instead of 4-class effective/ineffective,
and no sentiment auxiliary feature — this is a detector, not an
evaluator, so sentiment isn't relevant to the task.
"""

import csv
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from torch.utils.data import Dataset

MODEL_NAME = "distilbert-base-uncased"
DATA_PATH = "detector_dataset.csv"
OUTPUT_DIR = "./action_item_detector"
MAX_LENGTH = 64  # short conversational chunks, same reasoning as the original project


def load_dataset(path):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return texts, labels


class ActionItemDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def main():
    texts, labels = load_dataset(DATA_PATH)
    print(f"Loaded {len(texts)} examples ({sum(labels)} positive, {len(labels)-sum(labels)} negative)")

    # 70:30 split, stratified to keep class balance in both sets
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=MAX_LENGTH)
    test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=MAX_LENGTH)

    train_dataset = ActionItemDataset(train_encodings, train_labels)
    test_dataset = ActionItemDataset(test_encodings, test_labels)

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        dropout=0.3,             # regularization, same rationale as the original project
        attention_dropout=0.3,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=8,       # small dataset needs more passes to converge
        per_device_train_batch_size=8,   # tuned down for a small dataset, no GPU-cluster assumption
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=5,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    results = trainer.evaluate()

    print("\n=== Final evaluation ===")
    for k, v in results.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nModel saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()