import os
import json
import pickle

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoConfig,
)


class SentimentClassifier:
    """Wrapper de DistilBERT fine-tuneado para clasificación binaria de sentimiento financiero."""

    LABEL_MAP = {0: "negative", 1: "positive"}

    def __init__(self, config_path: str = "config.json"):
        with open(config_path) as f:
            cfg = json.load(f)
        self._cfg = cfg["model"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: AutoModelForSequenceClassification | None = None
        self.tokenizer: AutoTokenizer | None = None
        print(f"Dispositivo: {self.device}")

    def build(self):
        """Inicializa tokenizer y modelo desde Hugging Face Hub."""
        base = self._cfg["base_model"]
        print(f"Cargando modelo base: {base}")
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            base, num_labels=self._cfg["num_labels"]
        )
        self.model.to(self.device)

    def save(self):
        """Guarda los pesos del modelo como .pkl y el tokenizer/config en formato HF."""
        save_dir = self._cfg["saved_dir"]
        os.makedirs(save_dir, exist_ok=True)

        state_dict = {k: v.cpu() for k, v in self.model.state_dict().items()}
        with open(os.path.join(save_dir, "model.pkl"), "wb") as f:
            pickle.dump(state_dict, f)

        self.tokenizer.save_pretrained(os.path.join(save_dir, "tokenizer"))
        self.model.config.save_pretrained(os.path.join(save_dir, "hf_config"))
        print(f"Modelo guardado en: {save_dir}/")

    def load(self):
        """Carga el modelo desde el directorio guardado."""
        save_dir = self._cfg["saved_dir"]

        self.tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(save_dir, "tokenizer")
        )
        config = AutoConfig.from_pretrained(os.path.join(save_dir, "hf_config"))
        self.model = AutoModelForSequenceClassification.from_config(config)

        with open(os.path.join(save_dir, "model.pkl"), "rb") as f:
            state_dict = pickle.load(f)

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        print(f"Modelo cargado desde: {save_dir}/")

    def is_saved(self) -> bool:
        return os.path.isfile(os.path.join(self._cfg["saved_dir"], "model.pkl"))

    def tokenize(self, texts: list[str]) -> dict:
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self._cfg["max_length"],
            return_tensors="pt",
        )

    def predict(self, text: str) -> dict:
        """Predice el sentimiento de un texto financiero."""
        self.model.eval()
        encoding = {k: v.to(self.device) for k, v in self.tokenize([text]).items()}

        with torch.no_grad():
            logits = self.model(**encoding).logits

        probs = torch.softmax(logits, dim=-1)[0]
        label = int(torch.argmax(probs).item())

        return {
            "label": label,
            "sentiment": self.LABEL_MAP[label],
            "confidence": round(float(probs[label].item()), 4),
        }
