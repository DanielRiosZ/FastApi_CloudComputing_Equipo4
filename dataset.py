import os
import json
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split


class DatasetManager:
    """Maneja la descarga, carga y preprocesamiento del dataset financiero."""

    SENTIMENT_MAP = {"positive": 1, "negative": 0}

    def __init__(self, config_path: str = "config.json"):
        with open(config_path) as f:
            cfg = json.load(f)
        self._kaggle = cfg["kaggle"]
        self._ds_cfg = cfg["dataset"]
        self._test_size = cfg["training"]["test_size"]
        self.data_dir = self._ds_cfg["data_dir"]
        self.csv_path = os.path.join(self.data_dir, self._ds_cfg["csv_filename"])

    def _csv_exists(self) -> bool:
        return os.path.isfile(self.csv_path)

    def _set_kaggle_credentials(self):
        os.environ["KAGGLE_USERNAME"] = self._kaggle["username"]
        os.environ["KAGGLE_KEY"] = self._kaggle["key"]

    def download(self):
        """Descarga el dataset de Kaggle si el CSV no existe localmente."""
        self._set_kaggle_credentials()
        import kagglehub

        print(f"Descargando dataset '{self._ds_cfg['slug']}' desde Kaggle...")
        path = kagglehub.dataset_download(self._ds_cfg["slug"])
        os.makedirs(self.data_dir, exist_ok=True)

        for root, _, files in os.walk(path):
            for fname in files:
                if fname.endswith(".csv"):
                    shutil.copy(os.path.join(root, fname), self.csv_path)
                    print(f"Dataset guardado en: {self.csv_path}")
                    return

        raise FileNotFoundError("No se encontró ningún CSV en el dataset descargado.")

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [c.strip().lower() for c in df.columns]
        return df

    def load(self) -> pd.DataFrame:
        """Carga el CSV, filtra a binario (positive/negative) y retorna DataFrame limpio."""
        if not self._csv_exists():
            print("CSV no encontrado localmente, iniciando descarga...")
            self.download()

        df = self._normalize_columns(pd.read_csv(self.csv_path))
        df = df[df["sentiment"].isin(self.SENTIMENT_MAP)].copy()
        df["label"] = df["sentiment"].map(self.SENTIMENT_MAP)
        df = df[["sentence", "label"]].dropna().reset_index(drop=True)

        print(f"Dataset cargado: {len(df)} muestras "
              f"({df['label'].sum()} positivas, {(df['label'] == 0).sum()} negativas)")
        return df

    def get_splits(self):
        """Retorna (train_df, test_df) estratificados."""
        df = self.load()
        train_df, test_df = train_test_split(
            df,
            test_size=self._test_size,
            stratify=df["label"],
            random_state=42,
        )
        print(f"Train: {len(train_df)} muestras | Test: {len(test_df)} muestras")
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
