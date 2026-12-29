"""Auditoría automatizada del pipeline según las reglas de steam-ml-audit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .cleaning import is_pure_software_genre
from .config import (
    CLUSTERING_CONTINUOUS_FEATURES,
    LEAKAGE_COLUMNS,
    SNAPSHOT_SENSITIVE_FEATURES,
)
from .pipelines import (
    build_clustering_preprocessor,
    build_supervised_preprocessor,
    get_supervised_feature_columns,
)
from .splits import make_developer_groups, make_group_cv, temporal_train_test_split


def run_pipeline_audit(
    datasets: dict[str, pd.DataFrame],
    genre_cols: list[str],
    cleaning_report: dict[str, Any],
) -> dict[str, Any]:
    """Ejecuta verificaciones de integridad, cero fuga, splits y preprocesadores."""
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, details: str, severity: str = "error") -> None:
        checks.append({
            "check": name,
            "status": "PASS" if passed else ("WARN" if severity == "warn" else "FAIL"),
            "details": details,
        })

    df_clean = datasets["steam_clean"]
    df_reg = datasets["reg_active"]
    df_cls10 = datasets["cls_10"]
    df_cls50 = datasets["cls_50"]
    df_exit = datasets["exitosos"]

    # 1. Integridad básica
    add_check(
        "unique_appid",
        int(df_clean["AppID"].duplicated().sum()) == 0,
        f"Duplicados restantes en AppID: {int(df_clean['AppID'].duplicated().sum())}",
    )
    add_check(
        "chronological_sort",
        bool(df_clean["Release date"].is_monotonic_increasing),
        f"Rango de fechas: {df_clean['Release date'].min().date()} -> {df_clean['Release date'].max().date()}",
    )
    add_check(
        "missing_dev_history_is_nan",
        bool(df_clean.loc[df_clean["Developers"].isna(), ["dev_juegos_previos", "dev_prev_pct_pos", "dev_prev_logCCU"]].isna().all().all()),
        "El historial dev_* es estrictamente NaN cuando Developers falta.",
    )
    add_check(
        "no_negative_key_metrics",
        bool((df_clean[["Price", "Peak CCU", "Positive", "Negative", "Total reseñas"]] >= 0).all().all()),
        "Sin valores negativos en Price, Peak CCU ni conteos de reseñas.",
    )
    n_pure_sw = int(df_clean["Genres"].apply(is_pure_software_genre).sum())
    add_check(
        "no_pure_software_items",
        n_pure_sw == 0,
        f"Ítems de software puro restantes en el catálogo comercial: {n_pure_sw}",
    )
    is_f2p_genre = df_clean["Genres"].fillna("").astype(str).str.contains("Free To Play", case=False, regex=False)
    inconsistent_free = int(((df_clean["es_gratis"] == 1) & (df_clean["Discount"] > 0) & (~is_f2p_genre)).sum())
    add_check(
        "consistent_free_vs_discount",
        inconsistent_free == 0,
        f"Juegos de pago (no F2P) marcados erróneamente como es_gratis con Discount>0: {inconsistent_free}",
    )

    # 2. Auditoría de anomalías de fechas o precios extremos (warning informativo si existen)
    n_future_or_old = cleaning_report.get("anomalies_detected", {}).get("release_year_out_of_range", 0)
    add_check(
        "release_year_range",
        n_future_or_old == 0,
        f"Años fuera de [1995, 2026]: {n_future_or_old} (min={cleaning_report['year_min']}, max={cleaning_report['year_max']})",
        severity="warn",
    )
    n_extreme_price = cleaning_report.get("extreme_prices_over_200", 0)
    add_check(
        "extreme_price_visibility",
        True,
        f"Precios > $200 USD: {n_extreme_price} (p99=${cleaning_report['price_p99']:.2f}, max=${cleaning_report['price_max']:.2f}); recortados solo en fit() por QuantileClipper.",
    )

    # 3. Auditoría de cero fuga en listas de features (con y sin snapshot)
    for inc_snap in (True, False):
        feats = get_supervised_feature_columns(genre_cols, include_snapshot_features=inc_snap)
        leaked = set(feats).intersection(LEAKAGE_COLUMNS)
        add_check(
            f"zero_leakage_features_snapshot_{inc_snap}",
            len(leaked) == 0,
            f"{len(feats)} features válidas; intersección con LEAKAGE_COLUMNS={sorted(leaked)}",
        )
        if not inc_snap:
            snap_present = set(feats).intersection(SNAPSHOT_SENSITIVE_FEATURES)
            add_check(
                "ablation_excludes_snapshot_features",
                len(snap_present) == 0,
                f"Modo ablación excluye Discount y DLC count correctamente (presentes={sorted(snap_present)}).",
            )

    # 4. Auditoría de splits temporales y GroupKFold + fit/transform de pipelines
    features_full = get_supervised_feature_columns(genre_cols, include_snapshot_features=True)
    features_strict = get_supervised_feature_columns(genre_cols, include_snapshot_features=False)

    # 4A. Regresión (activos)
    tr_reg, te_reg, cutoff_reg = temporal_train_test_split(df_reg)
    add_check(
        "temporal_split_regression",
        int(df_reg.iloc[tr_reg]["Año"].max()) < int(df_reg.iloc[te_reg]["Año"].min()),
        f"Corte regresión Año >= {cutoff_reg}: train={len(tr_reg):,} (<{cutoff_reg}), test={len(te_reg):,} (>={cutoff_reg})",
    )

    for fam in ("linear", "rf", "tree"):
        for label, feats, inc_snap in [("full", features_full, True), ("ablation", features_strict, False)]:
            pre = build_supervised_preprocessor(
                genre_cols=genre_cols,
                model_family=fam,
                include_snapshot_features=inc_snap,
            )
            X_tr = pre.fit_transform(df_reg.iloc[tr_reg][feats])
            X_te = pre.transform(df_reg.iloc[te_reg][feats])
            has_inf = bool(np.isinf(X_tr).any() or np.isinf(X_te).any())
            has_nan = bool(np.isnan(X_tr).any() or np.isnan(X_te).any())
            ok = (not has_inf) and (True if fam == "tree" else not has_nan)
            add_check(
                f"preprocessor_reg_{fam}_{label}",
                ok,
                f"shape_train={X_tr.shape}, shape_test={X_te.shape}, has_nan={has_nan}, has_inf={has_inf}",
            )

    # 4B. Clasificación (>=10 reseñas) + StratifiedGroupKFold por desarrollador
    groups_cls = make_developer_groups(df_cls10)
    y_cls = df_cls10["clase_recepcion_id"].astype(int).to_numpy()
    sgkf = make_group_cv(n_splits=5, stratified=True)
    overlap_total = 0
    for tr_i, va_i in sgkf.split(df_cls10[features_full], y_cls, groups_cls):
        overlap_total += len(set(groups_cls.iloc[tr_i]).intersection(set(groups_cls.iloc[va_i])))
    add_check(
        "group_cv_zero_developer_overlap",
        overlap_total == 0,
        f"StratifiedGroupKFold (5 folds, n={len(df_cls10):,}): solapamiento de desarrolladores train/val = {overlap_total}",
    )

    # Verificar que no haya NaN en target de clasificación
    add_check(
        "classification_target_complete",
        bool(df_cls10["clase_recepcion_id"].notna().all() and df_cls50["clase_recepcion_id"].notna().all()),
        f"cls_10={len(df_cls10):,}, cls_50={len(df_cls50):,}; clases válidas en 100% de filas.",
    )

    # 4C. Agrupamiento (juegos exitosos)
    for use_pca in (False, True):
        cpipe = build_clustering_preprocessor(use_pca=use_pca)
        Xc = cpipe.fit_transform(df_exit[CLUSTERING_CONTINUOUS_FEATURES])
        ok = (not np.isnan(Xc).any()) and (not np.isinf(Xc).any())
        add_check(
            f"clustering_preprocessor_pca_{use_pca}",
            ok,
            f"df_exitosos shape={Xc.shape}, nan={bool(np.isnan(Xc).any())}, inf={bool(np.isinf(Xc).any())}",
        )

    # Resumen global
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_pass = sum(1 for c in checks if c["status"] == "PASS")

    summary = {
        "overall_status": "FAIL" if n_fail > 0 else ("PASS_WITH_WARNINGS" if n_warn > 0 else "PASS"),
        "counts": {"pass": n_pass, "warn": n_warn, "fail": n_fail},
        "dataset_shapes": {k: [int(v.shape[0]), int(v.shape[1])] for k, v in datasets.items()},
        "top_genre_columns": genre_cols,
        "cleaning_report": cleaning_report,
        "checks": checks,
    }
    return summary


def format_audit_markdown(audit_summary: dict[str, Any]) -> str:
    """Convierte el resultado de la auditoría a un reporte Markdown legible."""
    lines = [
        "# Reporte de Auditoría del Pipeline de Datos — Steam ML",
        "",
        f"**Estado global:** `{audit_summary['overall_status']}` "
        f"(PASS: {audit_summary['counts']['pass']} | "
        f"WARN: {audit_summary['counts']['warn']} | "
        f"FAIL: {audit_summary['counts']['fail']})",
        "",
        "## 1. Resumen de limpieza",
    ]
    cr = audit_summary["cleaning_report"]
    lines.extend([
        f"- Filas crudas leídas: **{cr['rows_raw']:,}**",
        f"- Filas descartadas por corrupción estructural: **{cr['rows_dropped_corrupt']:,}**",
        f"- Duplicados por `AppID` eliminados: **{cr['duplicate_appids_removed']:,}**",
        f"- Ítems de ruido de catálogo eliminados (demos/playtests/OST/etc.): **{cr['rows_dropped_non_games']:,}**",
        f"- Ítems de software puro eliminados (utilidades/3D/audio): **{cr.get('rows_dropped_pure_software', 0):,}**",
        f"- Filas limpias finales (catálogo comercial): **{cr['rows_clean']:,}** ({cr['retention_pct']}%)",
        f"- Rango de años: **{cr['year_min']} – {cr['year_max']}**",
        f"- Juegos con `Peak CCU == 0`: **{cr['pct_peak_ccu_zero']}%**",
        f"- Juegos sin `Developers` registrado: **{cr['pct_missing_developers']}%**",
        f"- Anomalías detectadas: `{cr['anomalies_detected']}`",
        "",
        "## 2. Datasets generados (`data/processed/`)",
        "",
        "| Dataset | Filas | Columnas |",
        "| :--- | ---: | ---: |",
    ])
    for name, shape in audit_summary["dataset_shapes"].items():
        lines.append(f"| `{name}.parquet` | {shape[0]:,} | {shape[1]} |")

    lines.extend([
        "",
        "## 3. Verificaciones de auditoría (`steam-ml-audit`)",
        "",
        "| Estado | Verificación | Detalle |",
        "| :--- | :--- | :--- |",
    ])
    for chk in audit_summary["checks"]:
        lines.append(f"| `{chk['status']}` | `{chk['check']}` | {chk['details']} |")

    return "\n".join(lines) + "\n"
