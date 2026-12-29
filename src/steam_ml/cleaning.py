"""Ingesta defensiva y limpieza reproducible de games.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ALL_40_COLUMNS,
    BOOLEAN_OS_COLUMNS,
    NON_GAME_NAME_PATTERN,
    NUMERIC_COLUMNS,
    PURE_SOFTWARE_GENRES,
    RAW_CSV_PATH,
    USEFUL_COLUMNS,
)


def is_pure_software_genre(genres_value: Any) -> bool:
    """Devuelve True si los géneros listados son exclusivamente software/utilidades."""
    if pd.isna(genres_value):
        return False
    parts = {g.strip() for g in str(genres_value).split(",") if g.strip()}
    return len(parts) > 0 and parts.issubset(PURE_SOFTWARE_GENRES)


def load_raw_games_csv(
    csv_path: str | Path = RAW_CSV_PATH,
    chunksize: int = 30_000,
) -> pd.DataFrame:
    """Carga games.csv corrigiendo el encabezado de 39->40 columnas en bloques."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo CSV en: {csv_path}")

    chunks = pd.read_csv(
        csv_path,
        header=None,
        skiprows=1,
        names=ALL_40_COLUMNS,
        usecols=USEFUL_COLUMNS,
        index_col=False,
        encoding_errors="replace",
        dtype=str,
        chunksize=chunksize,
    )
    return pd.concat(chunks, ignore_index=True)


def clean_steam_catalog(
    df_raw: pd.DataFrame,
    max_valid_year: int = 2026,
    min_valid_year: int = 1995,
    exclude_pure_software: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Limpia el catálogo crudo y devuelve (df_limpio, reporte_calidad).

    Pasos:
    1. Conversión de tipos numéricos, fechas y booleanos de SO.
    2. Eliminación de filas estructuralmente corruptas y AppIDs duplicados.
    3. Normalización de cadenas vacías/espacios en Developers, Publishers, Genres, Tags.
    4. Detección y corrección/reporte de anomalías de rango (negativos, Discount > 100, fechas inválidas).
    5. Filtrado de ruido de catálogo (playtest, demo, soundtrack, beta, ost, prologue).
    """
    df = df_raw.copy()
    report: dict[str, Any] = {"rows_raw": int(len(df))}

    # 1. Conversión de tipos
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Release date"] = pd.to_datetime(df["Release date"], format="mixed", errors="coerce")

    for col in BOOLEAN_OS_COLUMNS:
        df[col] = df[col].astype(str).str.strip().map({"True": 1, "False": 0})

    # 2. Filas estructuralmente corruptas
    required_cols = ["AppID", "Price", "Release date", "Mac", "Linux", "Positive", "Negative"]
    n_before_drop = len(df)
    df = df.dropna(subset=required_cols).copy()
    report["rows_dropped_corrupt"] = int(n_before_drop - len(df))

    df["AppID"] = df["AppID"].astype("int64")
    for col in BOOLEAN_OS_COLUMNS:
        df[col] = df[col].fillna(0).astype("int8")

    # 3. Duplicados por AppID (conservar el primer registro)
    n_dup = int(df["AppID"].duplicated().sum())
    report["duplicate_appids_removed"] = n_dup
    if n_dup > 0:
        df = df.drop_duplicates(subset=["AppID"], keep="first").copy()

    # 4. Normalización de cadenas vacías a NaN en campos de texto clave
    for txt_col in ["Name", "Developers", "Publishers", "Categories", "Genres", "Tags", "Estimated owners"]:
        if txt_col in df.columns:
            cleaned = df[txt_col].astype("string").str.strip()
            df[txt_col] = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    # 5. Auditoría de anomalías de rango
    anomalies: dict[str, int] = {}
    for non_neg_col in ["Price", "Peak CCU", "DLC count", "Positive", "Negative", "Achievements",
                        "Recommendations", "Average playtime forever", "Median playtime forever"]:
        neg_mask = df[non_neg_col] < 0
        n_neg = int(neg_mask.sum())
        if n_neg > 0:
            anomalies[f"negative_{non_neg_col}"] = n_neg
            df.loc[neg_mask, non_neg_col] = np.nan

    disc_bad = (df["Discount"] < 0) | (df["Discount"] > 100)
    if int(disc_bad.sum()) > 0:
        anomalies["discount_out_of_0_100"] = int(disc_bad.sum())
        df.loc[disc_bad, "Discount"] = np.nan

    mc_bad = (df["Metacritic score"] < 0) | (df["Metacritic score"] > 100)
    if int(mc_bad.sum()) > 0:
        anomalies["metacritic_out_of_0_100"] = int(mc_bad.sum())
        df.loc[mc_bad, "Metacritic score"] = np.nan

    years = df["Release date"].dt.year
    bad_year_mask = (years < min_valid_year) | (years > max_valid_year)
    anomalies["release_year_out_of_range"] = int(bad_year_mask.sum())
    anomalies["price_zero_with_discount"] = int(((df["Price"] == 0) & (df["Discount"] > 0)).sum())
    report["anomalies_detected"] = anomalies

    # 6. Filtrado de ruido de catálogo (no-juegos comerciales y software puro)
    non_game_mask = df["Name"].fillna("").str.lower().str.contains(NON_GAME_NAME_PATTERN, regex=True)
    report["rows_dropped_non_games"] = int(non_game_mask.sum())
    df = df.loc[~non_game_mask].reset_index(drop=True)

    if exclude_pure_software:
        pure_sw_mask = df["Genres"].apply(is_pure_software_genre)
        report["rows_dropped_pure_software"] = int(pure_sw_mask.sum())
        df = df.loc[~pure_sw_mask].reset_index(drop=True)
    else:
        report["rows_dropped_pure_software"] = 0

    # Conteo de precios extremos (> $200 USD) tras filtrar software puro (para auditoría)
    report["extreme_prices_over_200"] = int((df["Price"] > 200).sum())
    report["price_p99"] = float(df["Price"].quantile(0.99))
    report["price_max"] = float(df["Price"].max())

    # 7. Estadísticas finales de limpieza
    report["rows_clean"] = int(len(df))
    report["retention_pct"] = round(len(df) / max(report["rows_raw"], 1) * 100, 2)
    report["pct_peak_ccu_zero"] = round(float((df["Peak CCU"] == 0).mean() * 100), 2)
    report["pct_windows_true"] = round(float(df["Windows"].mean() * 100), 2)
    report["pct_missing_developers"] = round(float(df["Developers"].isna().mean() * 100), 2)
    report["year_min"] = int(df["Release date"].dt.year.min())
    report["year_max"] = int(df["Release date"].dt.year.max())

    return df, report
