from typing import Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, model_validator

from dataset import DatasetManager
from model import SentimentClassifier
from trainer import ModelTrainer

CONFIG_PATH = "config.json"


class PredictionRequest(BaseModel):
    text: Optional[str] = None
    texts: Optional[list[str]] = None

    @model_validator(mode="after")
    def check_at_least_one(self):
        if self.text is None and not self.texts:
            raise ValueError("Debes enviar 'text' o 'texts'.")
        return self


class PredictionResponse(BaseModel):
    sentiment: str
    label: int
    confidence: float


class SentimentAPI:
    """Controla el ciclo de vida del modelo: entrena si no existe, carga si existe."""

    def __init__(self, config_path: str = CONFIG_PATH):
        self.config_path = config_path
        self.classifier = SentimentClassifier(config_path)
        self._ensure_model_ready()

    def _ensure_model_ready(self):
        if self.classifier.is_saved():
            print("Modelo guardado encontrado, cargando...")
            self.classifier.load()
        else:
            print("No se encontró modelo guardado, iniciando entrenamiento...")
            dataset = DatasetManager(self.config_path)
            train_df, val_df = dataset.get_splits()
            trainer = ModelTrainer(self.config_path)
            trainer.train(train_df, val_df)
            trainer.full_report(val_df)
            self.classifier.load()

    def predict(self, text: str) -> dict:
        return self.classifier.predict(text)

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.classifier.predict(t) for t in texts]


app = FastAPI(
    title="Financial Sentiment API",
    description="Análisis de sentimiento binario (positive/negative) sobre texto financiero usando DistilBERT.",
    version="1.0.0",
)

sentiment_api = SentimentAPI()


@app.post("/predict", response_model=Union[PredictionResponse, list[PredictionResponse]])
def predict(request: PredictionRequest):
    if request.texts is not None:
        clean = [t for t in request.texts if t.strip()]
        if not clean:
            raise HTTPException(status_code=400, detail="Todos los textos están vacíos.")
        return sentiment_api.predict_batch(clean)

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío.")
    return PredictionResponse(**sentiment_api.predict(request.text))


@app.get("/health")
def health():
    return {"status": "ok", "model": "distilbert-base-uncased (fine-tuned)"}
