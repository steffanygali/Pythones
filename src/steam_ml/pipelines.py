"""Pipelines de preprocesamiento scikit-learn sin fuga de datos para las 3 tareas."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

from .config import (
    CLUSTERING_CONTINUOUS_FEATURES,
    DEVELOPER_HISTORY_FEATURES,
    LEAKAGE_COLUMNS,
    SKEWED_INPUT_FEATURES,
    SNAPSHOT_SENSITIVE_FEATURES,
    SUPERVISED_BASE_NUMERIC,
    SUPERVISED_BINARY_FEATURES,
)


def _safe_log1p(X: np.ndarray) -> np.ndarray:
    """Aplica log1p asegurando valores no negativos."""
    arr = np.asarray(X, dtype=float)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Recorta valores extremos usando cuantiles aprendidos SOLO en fit (sin fuga)."""

    def __init__(self, lower_q: float = 0.0, upper_q: float = 0.995):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.lower_bounds_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_q, axis=0)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr.reshape(-1, 1)
        clipped = np.clip(arr, self.lower_bounds_, self.upper_bounds_)
        return clipped.ravel() if squeeze else clipped

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


def get_supervised_feature_columns(
    genre_cols: list[str],
    include_snapshot_features: bool = True,
) -> list[str]:
    """Devuelve la lista exacta de features pre-lanzamiento y valida cero fuga."""
    cols = list(SUPERVISED_BASE_NUMERIC)
    if include_snapshot_features:
        cols.extend(SNAPSHOT_SENSITIVE_FEATURES)
    cols.extend(DEVELOPER_HISTORY_FEATURES)
    cols.extend(SUPERVISED_BINARY_FEATURES)
    cols.extend(genre_cols)

    # Deduplicar manteniendo orden
    seen: set[str] = set()
    ordered = [c for c in cols if not (c in seen or seen.add(c))]

    leaked = set(ordered).intersection(LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"FUGA DE DATOS DETECTADA en features supervisadas: {sorted(leaked)}")

    return ordered


def build_supervised_preprocessor(
    genre_cols: list[str],
    model_family: str = "linear",
    include_snapshot_features: bool = True,
    clip_upper_quantile: float = 0.995,
) -> ColumnTransformer:
    """Construye un ColumnTransformer sin fuga para Regresión o Clasificación.

    Parameters
    ----------
    genre_cols : list[str]
        Columnas binarias de géneros (`g_*`).
    model_family : {"linear", "rf", "tree"}
        - "linear": recorte de cuantiles + log1p en sesgadas, imputación con indicador
          de faltante y StandardScaler.
        - "rf": recorte suave + imputación con indicador de faltante (sin escalado).
        - "tree": para LightGBM / XGBoost / CatBoost / HistGradientBoosting; conserva
          NaN nativos de estudios debutantes sin escalado.
    include_snapshot_features : bool
        Si False, excluye `Discount` y `DLC count` para análisis de ablación temporal.
    """
    if model_family not in {"linear", "rf", "tree"}:
        raise ValueError(f"model_family inválido: {model_family!r}. Usa 'linear', 'rf' o 'tree'.")

    all_features = get_supervised_feature_columns(
        genre_cols=genre_cols,
        include_snapshot_features=include_snapshot_features,
    )

    skewed_cols = [c for c in SKEWED_INPUT_FEATURES if c in all_features]
    binary_cols = [c for c in SUPERVISED_BINARY_FEATURES + list(genre_cols) if c in all_features]
    other_num_cols = [c for c in all_features if c not in skewed_cols and c not in binary_cols]

    if model_family == "linear":
        skewed_pipe = Pipeline([
            ("clip", QuantileClipper(lower_q=0.0, upper_q=clip_upper_quantile)),
            ("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ])
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ])
        bin_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
        ])
    elif model_family == "rf":
        skewed_pipe = Pipeline([
            ("clip", QuantileClipper(lower_q=0.0, upper_q=clip_upper_quantile)),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ])
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ])
        bin_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
        ])
    else:  # "tree" (boosting nativo con soporte de NaN)
        skewed_pipe = Pipeline([
            ("clip", QuantileClipper(lower_q=0.0, upper_q=clip_upper_quantile)),
        ])
        num_pipe = "passthrough"
        bin_pipe = "passthrough"

    return ColumnTransformer(
        transformers=[
            ("skewed_num", skewed_pipe, skewed_cols),
            ("other_num", num_pipe, other_num_cols),
            ("binary", bin_pipe, binary_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_clustering_preprocessor(
    features: list[str] | None = None,
    use_pca: bool = False,
    pca_variance: float = 0.90,
) -> Pipeline:
    """Pipeline de preprocesamiento robusto para agrupamiento de juegos exitosos."""
    cols = list(features or CLUSTERING_CONTINUOUS_FEATURES)

    selector = ColumnTransformer(
        transformers=[
            ("cluster_num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", RobustScaler()),
            ]), cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps: list[tuple[str, object]] = [("preprocess", selector)]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance, random_state=42)))

    return Pipeline(steps)
