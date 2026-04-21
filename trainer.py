import json

import torch
import pandas as pd
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, classification_report

from model import SentimentClassifier


class FinancialSentimentDataset(Dataset):
    """Dataset de PyTorch para las oraciones financieras tokenizadas."""

    def __init__(self, df: pd.DataFrame, classifier: SentimentClassifier, max_length: int):
        self.texts = df["sentence"].tolist()
        self.labels = df["label"].tolist()
        self.classifier = classifier
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.classifier.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class ModelTrainer:
    """Orquesta el fine-tuning de SentimentClassifier sobre el dataset financiero."""

    def __init__(self, config_path: str = "config.json"):
        with open(config_path) as f:
            cfg = json.load(f)
        self._train_cfg = cfg["training"]
        self._model_cfg = cfg["model"]
        self.classifier = SentimentClassifier(config_path)

    def _make_loader(self, df: pd.DataFrame, shuffle: bool) -> DataLoader:
        dataset = FinancialSentimentDataset(
            df, self.classifier, self._model_cfg["max_length"]
        )
        return DataLoader(
            dataset, batch_size=self._train_cfg["batch_size"], shuffle=shuffle
        )

    def _run_epoch(self, loader: DataLoader, optimizer, scheduler) -> float:
        model = self.classifier.model
        model.train()
        total_loss = 0.0

        for batch in loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(self.classifier.device)
            attention_mask = batch["attention_mask"].to(self.classifier.device)
            labels = batch["label"].to(self.classifier.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            outputs.loss.backward()
            total_loss += outputs.loss.item()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        return total_loss / len(loader)

    def _evaluate(self, loader: DataLoader) -> float:
        model = self.classifier.model
        model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.classifier.device)
                attention_mask = batch["attention_mask"].to(self.classifier.device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(batch["label"].tolist())

        return accuracy_score(all_labels, all_preds)

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        """Fine-tunea el modelo y lo guarda al terminar."""
        self.classifier.build()
        model = self.classifier.model

        train_loader = self._make_loader(train_df, shuffle=True)
        val_loader = self._make_loader(val_df, shuffle=False)

        optimizer = AdamW(
            model.parameters(),
            lr=self._train_cfg["learning_rate"],
            weight_decay=self._train_cfg["weight_decay"],
        )
        total_steps = len(train_loader) * self._train_cfg["epochs"]
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self._train_cfg["warmup_steps"],
            num_training_steps=total_steps,
        )

        epochs = self._train_cfg["epochs"]
        for epoch in range(1, epochs + 1):
            avg_loss = self._run_epoch(train_loader, optimizer, scheduler)
            val_acc = self._evaluate(val_loader)
            print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

        self.classifier.save()
        print("Entrenamiento completado.")

    def full_report(self, val_df: pd.DataFrame):
        """Imprime classification report completo sobre el conjunto de validación."""
        loader = self._make_loader(val_df, shuffle=False)
        model = self.classifier.model
        model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.classifier.device)
                attention_mask = batch["attention_mask"].to(self.classifier.device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                all_preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
                all_labels.extend(batch["label"].tolist())

        print("\n--- Reporte de Clasificación ---")
        print(classification_report(all_labels, all_preds, target_names=["negative", "positive"]))
