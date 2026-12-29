"""Pruebas automatizadas del pipeline Steam ML (limpieza, features, fuga y splits)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steam_ml.cleaning import clean_steam_catalog
from steam_ml.config import CLUSTERING_CONTINUOUS_FEATURES, LEAKAGE_COLUMNS
from steam_ml.features import build_task_datasets, engineer_features
from steam_ml.pipelines import (
    QuantileClipper,
    build_clustering_preprocessor,
    build_supervised_preprocessor,
    get_supervised_feature_columns,
)
from steam_ml.plots import generate_all_figures
from steam_ml.splits import make_developer_groups, make_group_cv, temporal_train_test_split


def _make_sample_raw_df() -> pd.DataFrame:
    rows = [
        # Juego válido 1 del estudio A (2020)
        {
            "AppID": "100", "Name": "Alpha Quest", "Release date": "Jan 10, 2020",
            "Estimated owners": "20000 - 50000", "Peak CCU": "120", "Required age": "0",
            "Price": "19.99", "Discount": "0", "DLC count": "1",
            "Supported languages": "['English', 'Spanish']", "Full audio languages": "['English']",
            "Windows": "True", "Mac": "True", "Linux": "False", "Metacritic score": "82",
            "Positive": "90", "Negative": "10", "Achievements": "25", "Recommendations": "100",
            "Average playtime forever": "300", "Median playtime forever": "250",
            "Developers": "Studio A", "Publishers": "Pub A",
            "Categories": "Single-player, Multi-player", "Genres": "Action, Indie", "Tags": "Action, Fun",
        },
        # Dos juegos del mismo estudio A lanzados el MISMO día (2021) -> no deben filtrarse entre sí
        {
            "AppID": "101", "Name": "Alpha Quest 2", "Release date": "May 5, 2021",
            "Estimated owners": "50000 - 100000", "Peak CCU": "500", "Required age": "0",
            "Price": "29.99", "Discount": "10", "DLC count": "2",
            "Supported languages": "['English']", "Full audio languages": "[]",
            "Windows": "True", "Mac": "False", "Linux": "False", "Metacritic score": "0",
            "Positive": "400", "Negative": "100", "Achievements": "40", "Recommendations": "500",
            "Average playtime forever": "400", "Median playtime forever": "350",
            "Developers": "Studio A", "Publishers": "Pub A",
            "Categories": "Single-player, Co-op", "Genres": "Action, RPG", "Tags": "RPG",
        },
        {
            "AppID": "102", "Name": "Alpha Spin-Off", "Release date": "May 5, 2021",
            "Estimated owners": "0 - 20000", "Peak CCU": "10", "Required age": "0",
            "Price": "9.99", "Discount": "0", "DLC count": "0",
            "Supported languages": "['English']", "Full audio languages": "[]",
            "Windows": "True", "Mac": "False", "Linux": "True", "Metacritic score": "0",
            "Positive": "15", "Negative": "5", "Achievements": "10", "Recommendations": "20",
            "Average playtime forever": "60", "Median playtime forever": "45",
            "Developers": "Studio A", "Publishers": "Pub A",
            "Categories": "Single-player", "Genres": "Indie", "Tags": "Indie",
        },
        # Juego sin desarrollador (cadena vacía) -> historial debe quedar NaN
        {
            "AppID": "103", "Name": "Mystery Indie", "Release date": "Jun 1, 2022",
            "Estimated owners": "100000 - 200000", "Peak CCU": "800", "Required age": "0",
            "Price": "0.0", "Discount": "0", "DLC count": "0",
            "Supported languages": "['English', 'French', 'German']", "Full audio languages": "['English']",
            "Windows": "True", "Mac": "True", "Linux": "True", "Metacritic score": "75",
            "Positive": "550", "Negative": "50", "Achievements": "15", "Recommendations": "600",
            "Average playtime forever": "500", "Median playtime forever": "400",
            "Developers": "   ", "Publishers": "",
            "Categories": "Multi-player", "Genres": "Action, Free to Play", "Tags": "F2P",
        },
        # Juego reciente (2024) del estudio B
        {
            "AppID": "104", "Name": "Future Hit", "Release date": "Mar 15, 2024",
            "Estimated owners": "100000 - 200000", "Peak CCU": "1000", "Required age": "0",
            "Price": "999.0", "Discount": "50", "DLC count": "5",
            "Supported languages": "['English']", "Full audio languages": "[]",
            "Windows": "True", "Mac": "False", "Linux": "False", "Metacritic score": "90",
            "Positive": "900", "Negative": "100", "Achievements": "50", "Recommendations": "1000",
            "Average playtime forever": "600", "Median playtime forever": "500",
            "Developers": "Studio B", "Publishers": "Pub B",
            "Categories": "Single-player, Multi-player", "Genres": "RPG, Adventure", "Tags": "Hit",
        },
        # Ruido de catálogo (demo) -> debe ser filtrado
        {
            "AppID": "105", "Name": "Alpha Quest Demo", "Release date": "Jan 1, 2020",
            "Estimated owners": "0 - 0", "Peak CCU": "0", "Required age": "0",
            "Price": "0.0", "Discount": "0", "DLC count": "0",
            "Supported languages": "['English']", "Full audio languages": "[]",
            "Windows": "True", "Mac": "False", "Linux": "False", "Metacritic score": "0",
            "Positive": "0", "Negative": "0", "Achievements": "0", "Recommendations": "0",
            "Average playtime forever": "0", "Median playtime forever": "0",
            "Developers": "Studio A", "Publishers": "Pub A",
            "Categories": "Single-player", "Genres": "Action", "Tags": "",
        },
        # Duplicado de AppID 100 -> debe eliminarse
        {
            "AppID": "100", "Name": "Alpha Quest", "Release date": "Jan 10, 2020",
            "Estimated owners": "20000 - 50000", "Peak CCU": "120", "Required age": "0",
            "Price": "19.99", "Discount": "0", "DLC count": "1",
            "Supported languages": "['English', 'Spanish']", "Full audio languages": "['English']",
            "Windows": "True", "Mac": "True", "Linux": "False", "Metacritic score": "82",
            "Positive": "90", "Negative": "10", "Achievements": "25", "Recommendations": "100",
            "Average playtime forever": "300", "Median playtime forever": "250",
            "Developers": "Studio A", "Publishers": "Pub A",
            "Categories": "Single-player, Multi-player", "Genres": "Action, Indie", "Tags": "Action, Fun",
        },
    ]
    return pd.DataFrame(rows)


def test_cleaning_removes_noise_and_duplicates():
    raw = _make_sample_raw_df()
    clean, rep = clean_steam_catalog(raw)
    assert len(clean) == 5
    assert rep["duplicate_appids_removed"] == 1
    assert rep["rows_dropped_non_games"] == 1
    assert clean["AppID"].duplicated().sum() == 0
    # Cadena vacía en Developers normalizada a NA
    assert pd.isna(clean.loc[clean["AppID"] == 103, "Developers"].iloc[0])


def test_same_day_developer_history_has_no_leakage():
    raw = _make_sample_raw_df()
    clean, _ = clean_steam_catalog(raw)
    feat, _ = engineer_features(clean, top_n_genres=3)

    # AppID 101 y 102 se lanzaron el mismo día (May 5, 2021) por Studio A;
    # ambos deben ver exactamente 1 juego previo (AppID 100, con 90% positivas)
    row_101 = feat.loc[feat["AppID"] == 101].iloc[0]
    row_102 = feat.loc[feat["AppID"] == 102].iloc[0]
    assert row_101["dev_juegos_previos"] == 1.0
    assert row_102["dev_juegos_previos"] == 1.0
    assert np.isclose(row_101["dev_prev_pct_pos"], 90.0)
    assert np.isclose(row_102["dev_prev_pct_pos"], 90.0)

    # AppID 103 no tiene Developers -> historial estrictamente NaN
    row_103 = feat.loc[feat["AppID"] == 103].iloc[0]
    assert pd.isna(row_103["dev_juegos_previos"])
    assert pd.isna(row_103["dev_prev_pct_pos"])
    assert pd.isna(row_103["dev_prev_logCCU"])


def test_zero_leakage_and_ablation_feature_lists():
    genre_cols = ["g_Action", "g_Indie", "g_RPG"]
    full = get_supervised_feature_columns(genre_cols, include_snapshot_features=True)
    strict = get_supervised_feature_columns(genre_cols, include_snapshot_features=False)

    assert set(full).isdisjoint(LEAKAGE_COLUMNS)
    assert set(strict).isdisjoint(LEAKAGE_COLUMNS)
    assert "Discount" in full and "DLC count" in full
    assert "Discount" not in strict and "DLC count" not in strict


def test_quantile_clipper_fits_on_train_only():
    X_train = np.array([[10.0], [20.0], [30.0], [40.0]])
    X_test = np.array([[500.0]])
    clipper = QuantileClipper(lower_q=0.0, upper_q=1.0).fit(X_train)
    assert clipper.transform(X_test)[0, 0] == 40.0


def test_preprocessors_and_splits_end_to_end():
    raw = _make_sample_raw_df()
    clean, _ = clean_steam_catalog(raw)
    feat, genre_cols = engineer_features(clean, top_n_genres=3)
    datasets = build_task_datasets(feat)

    feats = get_supervised_feature_columns(genre_cols, include_snapshot_features=True)
    tr, te, cutoff = temporal_train_test_split(feat, test_start_year=2024)
    assert cutoff == 2024
    assert feat.iloc[tr]["Año"].max() < 2024
    assert feat.iloc[te]["Año"].min() >= 2024

    for fam in ("linear", "rf", "tree"):
        pre = build_supervised_preprocessor(genre_cols, model_family=fam)
        X_tr = pre.fit_transform(feat.iloc[tr][feats])
        X_te = pre.transform(feat.iloc[te][feats])
        assert not np.isinf(X_tr).any()
        assert not np.isinf(X_te).any()
        if fam != "tree":
            assert not np.isnan(X_tr).any()
            assert not np.isnan(X_te).any()

    # Developer groups: missing dev gets unique ID
    groups = make_developer_groups(feat)
    assert groups.loc[feat["AppID"] == 103].iloc[0] == "__unknown_dev_103"

    # Clustering preprocessor on exitosos
    df_exit = datasets["exitosos"]
    assert len(df_exit) == 3  # AppIDs 101, 103, 104 (>= 500 reseñas)
    cpipe = build_clustering_preprocessor(use_pca=False)
    Xc = cpipe.fit_transform(df_exit[CLUSTERING_CONTINUOUS_FEATURES])
    assert Xc.shape == (3, len(CLUSTERING_CONTINUOUS_FEATURES))
    assert not np.isnan(Xc).any()


def test_pure_software_removed_and_free_vs_discount_consistent():
    raw = _make_sample_raw_df()
    extra = pd.DataFrame([
        # Software puro -> debe filtrarse
        {
            "AppID": "200", "Name": "3D Modeler Pro", "Release date": "Jan 5, 2023",
            "Estimated owners": "0 - 20000", "Peak CCU": "5", "Required age": "0",
            "Price": "299.99", "Discount": "0", "DLC count": "0",
            "Supported languages": "['English']", "Full audio languages": "[]",
            "Windows": "True", "Mac": "False", "Linux": "False", "Metacritic score": "0",
            "Positive": "20", "Negative": "2", "Achievements": "0", "Recommendations": "22",
            "Average playtime forever": "100", "Median playtime forever": "90",
            "Developers": "SoftCorp", "Publishers": "SoftCorp",
            "Categories": "", "Genres": "Animation & Modeling, Utilities", "Tags": "Software",
        },
        # Juego de pago retirado/en descuento con Price==0 y Discount==80 (no F2P) -> es_gratis debe ser 0
        {
            "AppID": "201", "Name": "Legacy Action Game", "Release date": "Feb 5, 2023",
            "Estimated owners": "20000 - 50000", "Peak CCU": "10", "Required age": "0",
            "Price": "0.0", "Discount": "80", "DLC count": "0",
            "Supported languages": "['English']", "Full audio languages": "[]",
            "Windows": "True", "Mac": "False", "Linux": "False", "Metacritic score": "0",
            "Positive": "50", "Negative": "10", "Achievements": "10", "Recommendations": "60",
            "Average playtime forever": "100", "Median playtime forever": "90",
            "Developers": "Studio C", "Publishers": "Pub C",
            "Categories": "Single-player", "Genres": "Action, Adventure", "Tags": "Action",
        },
    ])
    clean, rep = clean_steam_catalog(pd.concat([raw, extra], ignore_index=True))
    assert rep["rows_dropped_pure_software"] == 1
    assert 200 not in set(clean["AppID"])

    feat, _ = engineer_features(clean, top_n_genres=3)
    row_201 = feat.loc[feat["AppID"] == 201].iloc[0]
    assert row_201["es_gratis"] == 0


def test_generate_all_figures_creates_pngs(tmp_path):
    raw = _make_sample_raw_df()
    clean, rep = clean_steam_catalog(raw)
    feat, _ = engineer_features(clean, top_n_genres=3)
    datasets = build_task_datasets(feat)

    paths = generate_all_figures(datasets, rep, figures_dir=tmp_path)
    assert len(paths) == 4
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000
