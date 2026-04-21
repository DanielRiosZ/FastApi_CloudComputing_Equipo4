# Financial Sentiment API

Servicio de análisis de sentimiento binario sobre texto financiero, construido con FastAPI y DistilBERT fine-tuneado sobre el dataset [Financial Sentiment Analysis](https://www.kaggle.com/datasets/sbhatti/financial-sentiment-analysis) de Kaggle.

---

## Estructura

```
financial_sentiment_api/
├── config.json      # Credenciales Kaggle e hiperparámetros
├── dataset.py       # DatasetManager: descarga y preprocesamiento
├── model.py         # SentimentClassifier: wrapper de DistilBERT
├── trainer.py       # ModelTrainer + FinancialSentimentDataset
├── main.py          # SentimentAPI + endpoints FastAPI
└── requirements.txt
```

---

## Requisitos

- Python 3.10+
- GPU recomendada (CUDA)
- Cuenta de Kaggle con API key

---

## Setup

**1. Crear y activar entorno virtual**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac
```

**2. Instalar dependencias**
```bash
pip install -r requirements.txt
```

**3. Configurar credenciales de Kaggle en `config.json`**
```json
{
  "kaggle": {
    "username": "TU_USUARIO",
    "key": "TU_API_KEY"
  }
}
```
> Tu API key la encuentras en [kaggle.com/settings](https://www.kaggle.com/settings) → API → Create New Token.

**4. Levantar la API**
```bash
uvicorn main:app --reload
```

Al arrancar por primera vez, el sistema automáticamente:
1. Descarga el dataset desde Kaggle
2. Fine-tunea DistilBERT (3 epochs)
3. Guarda el modelo en `saved_model/`
4. Levanta la API

Las ejecuciones siguientes cargan el modelo guardado directamente.

---

## Endpoints

### `POST /predict`

Acepta un texto o una lista de textos.

**Un solo texto:**
```json
{
  "text": "The company reported record profits this quarter."
}
```

**Múltiples textos:**
```json
{
  "texts": [
    "The company reported record profits this quarter.",
    "The stock collapsed after the CEO resigned."
  ]
}
```

**Respuesta:**
```json
{
  "sentiment": "positive",
  "label": 1,
  "confidence": 0.9821
}
```

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `sentiment` | string | `positive` o `negative` |
| `label` | int | `1` = positivo, `0` = negativo |
| `confidence` | float | Probabilidad del modelo (0 a 1) |

---

### `GET /health`

Verifica que el servidor esté activo.

```json
{
  "status": "ok",
  "model": "distilbert-base-uncased (fine-tuned)"
}
```

---

## Modelo

| Parámetro | Valor |
|-----------|-------|
| Base model | `distilbert-base-uncased` |
| Tokenizador | WordPiece (BPE) — agnóstico al vocabulario |
| Clases | `positive` / `negative` |
| Accuracy (test) | ~91% |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5 |

> El modelo funciona mejor con texto en inglés al haber sido entrenado sobre un dataset en ese idioma. Acepta otros idiomas pero con menor precisión.

---

## Documentación interactiva

Con la API corriendo, accede a:
```
http://127.0.0.1:8000/docs
```
