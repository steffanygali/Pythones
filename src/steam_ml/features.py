"""Ingeniería de características y construcción de datasets por tarea."""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    CLS_MIN_REVIEWS_DEFAULT,
    CLS_MIN_REVIEWS_STRICT,
    RECEPTION_BINS,
    RECEPTION_LABELS,
    SUCCESS_MIN_OWNERS,
    SUCCESS_MIN_REVIEWS,
)


def _count_list_items(value: Any) -> int:
    """Cuenta elementos en cadenas estilo lista Python (ej. \"['English', 'Spanish']\")."""
    if pd.isna(value):
        return 0
    s = str(value).strip()
    if s in ("", "[]"):
        return 0
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, (list, tuple, set)):
            return len(parsed)
        return 0
    except Exception:
        return s.count(",") + 1


def _strict_prior_group_mean(
    values: pd.Series,
    group_key: pd.Series,
    date_key: pd.Series,
) -> pd.Series:
    """Calcula la media histórica ESTRICTAMENTE ANTERIOR por grupo y fecha.

    Evita que dos juegos lanzados el mismo día por el mismo desarrollador se
    filtren mutuamente información en el historial previo.
    """
    valid = values.notna().astype("int64")
    filled = values.fillna(0.0).astype("float64")

    tmp = pd.DataFrame({
        "_g": group_key,
        "_d": date_key,
        "_v": filled,
        "_c": valid,
    })

    # Agregamos por (desarrollador, fecha) para obtener sumas/conteos acumulados estrictamente previos
    daily = tmp.groupby(["_g", "_d"], sort=False, as_index=False).agg(
        day_sum=("_v", "sum"),
        day_cnt=("_c", "sum"),
    )
    daily["prior_sum"] = daily.groupby("_g", sort=False)["day_sum"].cumsum() - daily["day_sum"]
    daily["prior_cnt"] = daily.groupby("_g", sort=False)["day_cnt"].cumsum() - daily["day_cnt"]
    daily["prior_mean"] = np.where(
        daily["prior_cnt"] > 0,
        daily["prior_sum"] / daily["prior_cnt"],
        np.nan,
    )

    merged = tmp[["_g", "_d"]].merge(
        daily[["_g", "_d", "prior_mean"]],
        on=["_g", "_d"],
        how="left",
        sort=False,
    )
    return pd.Series(merged["prior_mean"].to_numpy(), index=values.index, dtype="float64")


def _strict_prior_group_count(
    group_key: pd.Series,
    date_key: pd.Series,
) -> pd.Series:
    """Cuenta juegos lanzados en fechas ESTRICTAMENTE ANTERIORES por desarrollador."""
    tmp = pd.DataFrame({"_g": group_key, "_d": date_key, "_one": 1})
    daily = tmp.groupby(["_g", "_d"], sort=False, as_index=False)["_one"].sum()
    daily["prior_games"] = daily.groupby("_g", sort=False)["_one"].cumsum() - daily["_one"]

    merged = tmp[["_g", "_d"]].merge(
        daily[["_g", "_d", "prior_games"]],
        on=["_g", "_d"],
        how="left",
        sort=False,
    )
    return pd.Series(merged["prior_games"].to_numpy(), index=group_key.index, dtype="float64")


def engineer_features(
    df_clean: pd.DataFrame,
    top_n_genres: int = 10,
    fixed_top_genres: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Genera todas las variables derivadas del EDA de forma determinista y sin fuga de mismo día.

    Returns
    -------
    df_feat : pd.DataFrame
        DataFrame ordenado cronológicamente con las variables generadas.
    genre_cols : list[str]
        Lista ordenada de columnas binarias `g_<Genero>`.
    """
    df = df_clean.copy()

    # 1. Fechas
    df["Año"] = df["Release date"].dt.year.astype("int32")
    df["Mes"] = df["Release date"].dt.month.astype("int8")

    # 2. Reseñas y recepción (variables objetivo / post-lanzamiento)
    df["Total reseñas"] = (df["Positive"] + df["Negative"]).astype("float64")
    df["% positivas"] = np.where(
        df["Total reseñas"] > 0,
        df["Positive"] / df["Total reseñas"] * 100.0,
        np.nan,
    )

    # 3. Rango de Estimated owners -> valores numéricos
    owners_split = df["Estimated owners"].astype("string").str.extract(r"(\d+)\s*-\s*(\d+)").astype(float)
    df["owners_min"] = owners_split[0]
    df["owners_max"] = owners_split[1]
    df["owners_mid"] = (df["owners_min"] + df["owners_max"]) / 2.0

    # 4. Banderas útiles y conteo de idiomas
    # Evita marcar juegos de pago retirados/en oferta (Price==0 & Discount>0 sin género Free To Play) como gratis
    is_f2p_genre = df["Genres"].fillna("").astype(str).str.contains("Free To Play", case=False, regex=False)
    df["es_gratis"] = (((df["Price"] == 0) & (df["Discount"].fillna(0) == 0)) | is_f2p_genre).astype("int8")
    df["tiene_metacritic"] = (df["Metacritic score"] > 0).astype("int8")
    df["n_idiomas"] = df["Supported languages"].apply(_count_list_items).astype("int16")
    df["n_idiomas_audio"] = df["Full audio languages"].apply(_count_list_items).astype("int16")

    # 5. Modos de juego
    cats = df["Categories"].fillna("").astype(str)
    df["Single-player"] = cats.str.contains("Single-player", case=False, regex=False).astype("int8")
    df["Multi-player"] = cats.str.contains("Multi-player", case=False, regex=False).astype("int8")
    df["Co-op"] = cats.str.contains("Co-op", case=False, regex=False).astype("int8")

    # 6. Top N géneros
    genres_series = df["Genres"].fillna("").astype(str)
    genre_lists = genres_series.apply(lambda s: {g.strip() for g in s.split(",") if g.strip()})

    if fixed_top_genres is None:
        top_genres = (
            df["Genres"]
            .dropna()
            .astype(str)
            .str.split(",")
            .explode()
            .str.strip()
            .loc[lambda s: s != ""]
            .value_counts()
            .head(top_n_genres)
            .index.tolist()
        )
    else:
        top_genres = list(fixed_top_genres)

    genre_cols: list[str] = []
    for g in top_genres:
        col_name = f"g_{g}"
        df[col_name] = genre_lists.apply(lambda st: int(g in st)).astype("int8")
        genre_cols.append(col_name)

    # 7. Historial previo del desarrollador (estrictamente anterior por fecha)
    df = df.sort_values(["Release date", "AppID"], kind="stable").reset_index(drop=True)
    has_dev = df["Developers"].notna()
    dev_key = df["Developers"].fillna("__MISSING_DEV__").astype(str)

    df["dev_juegos_previos"] = _strict_prior_group_count(dev_key, df["Release date"])
    df["dev_prev_pct_pos"] = _strict_prior_group_mean(
        df["% positivas"].where(df["Total reseñas"] >= CLS_MIN_REVIEWS_DEFAULT),
        dev_key,
        df["Release date"],
    )
    df["dev_prev_logCCU"] = _strict_prior_group_mean(
        np.log1p(df["Peak CCU"]).where(df["Peak CCU"] > 0),
        dev_key,
        df["Release date"],
    )

    cols_dev = ["dev_juegos_previos", "dev_prev_pct_pos", "dev_prev_logCCU"]
    df.loc[~has_dev, cols_dev] = np.nan

    # 8. Targets y columnas auxiliares para las 3 tareas
    df["log_ccu"] = np.log1p(df["Peak CCU"].clip(lower=0))
    df["tiene_ccu_activo"] = (df["Peak CCU"] > 0).astype("int8")

    cls_cat = pd.cut(
        df["% positivas"],
        bins=RECEPTION_BINS,
        right=False,
        labels=RECEPTION_LABELS,
    )
    df["clase_recepcion"] = cls_cat.astype("string")
    df["clase_recepcion_id"] = cls_cat.cat.codes.replace(-1, np.nan)

    return df, genre_cols


def build_task_datasets(df_feat: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Construye los subconjuntos validados para Regresión, Clasificación y Agrupamiento."""
    # 1. Regresión: catálogo completo (para Hurdle / Tweedie) y activos (Peak CCU > 0)
    df_reg_all = df_feat.copy()
    df_reg_active = df_feat.loc[df_feat["Peak CCU"] > 0].reset_index(drop=True)

    # 2. Clasificación: >= 10 reseñas (principal) y >= 50 reseñas (sensibilidad)
    df_cls_10 = df_feat.loc[df_feat["Total reseñas"] >= CLS_MIN_REVIEWS_DEFAULT].reset_index(drop=True)
    df_cls_50 = df_feat.loc[df_feat["Total reseñas"] >= CLS_MIN_REVIEWS_STRICT].reset_index(drop=True)

    # 3. Agrupamiento: juegos exitosos (>= 500 reseñas), con variables log1p para distancias
    df_exitosos = df_feat.loc[df_feat["Total reseñas"] >= SUCCESS_MIN_REVIEWS].copy().reset_index(drop=True)
    df_exitosos["criterio_owners_100k"] = (df_exitosos["owners_min"] >= SUCCESS_MIN_OWNERS).astype("int8")
    df_exitosos["log_price"] = np.log1p(df_exitosos["Price"].clip(lower=0))
    df_exitosos["log_dlc"] = np.log1p(df_exitosos["DLC count"].clip(lower=0))
    df_exitosos["log_ccu"] = np.log1p(df_exitosos["Peak CCU"].clip(lower=0))
    df_exitosos["log_playtime_med"] = np.log1p(df_exitosos["Median playtime forever"].clip(lower=0))
    df_exitosos["log_reviews"] = np.log1p(df_exitosos["Total reseñas"].clip(lower=0))
    df_exitosos["log_achievements"] = np.log1p(df_exitosos["Achievements"].clip(lower=0))
    df_exitosos["pct_positivas"] = df_exitosos["% positivas"]

    return {
        "steam_clean": df_reg_all,
        "reg_active": df_reg_active,
        "cls_10": df_cls_10,
        "cls_50": df_cls_50,
        "exitosos": df_exitosos,
    }
