#!/usr/bin/env python3
"""Ejecuta el pipeline completo de limpieza, feature engineering, exportación, gráficas y auditoría."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Permitir ejecución directa sin instalación editable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steam_ml.audit import format_audit_markdown, run_pipeline_audit
from steam_ml.cleaning import clean_steam_catalog, load_raw_games_csv
from steam_ml.config import CSV_PROCESSED_DIR, FIGURES_DIR, PROCESSED_DIR, RAW_CSV_PATH, REPORTS_DIR
from steam_ml.features import build_task_datasets, engineer_features
from steam_ml.plots import generate_all_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline reproducible Steam Games ML.")
    parser.add_argument("--no-csv", action="store_true", help="Omitir exportación de archivos CSV limpios.")
    parser.add_argument("--no-plots", action="store_true", help="Omitir generación de gráficas diagnósticas.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Cargando dataset crudo: {RAW_CSV_PATH}")
    df_raw = load_raw_games_csv(RAW_CSV_PATH)
    print(f"      Cargadas {len(df_raw):,} filas x {df_raw.shape[1]} columnas")

    print("[2/6] Limpiando catálogo comercial...")
    df_clean, cleaning_report = clean_steam_catalog(df_raw)
    print(
        f"      Filas limpias: {cleaning_report['rows_clean']:,} "
        f"(corruptas={cleaning_report['rows_dropped_corrupt']:,}, "
        f"duplicados={cleaning_report['duplicate_appids_removed']:,}, "
        f"no-juegos={cleaning_report['rows_dropped_non_games']:,}, "
        f"software_puro={cleaning_report['rows_dropped_pure_software']:,})"
    )

    print("[3/6] Generando variables derivadas y datasets por tarea...")
    df_feat, genre_cols = engineer_features(df_clean)
    datasets = build_task_datasets(df_feat)

    print(f"[4/6] Guardando datasets procesados en {PROCESSED_DIR} ...")
    for name, frame in datasets.items():
        pq_path = PROCESSED_DIR / f"{name}.parquet"
        frame.to_parquet(pq_path, index=False)
        print(f"      - {pq_path.name}: {frame.shape[0]:,} filas x {frame.shape[1]} cols")

    csv_paths: list[str] = []
    if not args.no_csv:
        CSV_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        print(f"      Exportando CSVs limpios en {CSV_PROCESSED_DIR} ...")
        for name, frame in datasets.items():
            csv_path = CSV_PROCESSED_DIR / f"{name}.csv"
            frame.to_csv(csv_path, index=False, encoding="utf-8")
            size_mb = csv_path.stat().st_size / 1e6
            csv_paths.append(str(csv_path))
            print(f"      - csv/{csv_path.name}: {size_mb:.1f} MB")

    figure_paths: list[Path] = []
    if not args.no_plots:
        print(f"[5/6] Generando gráficas diagnósticas en {FIGURES_DIR} ...")
        figure_paths = generate_all_figures(datasets, cleaning_report, FIGURES_DIR)
        for fp in figure_paths:
            print(f"      - {fp.name}")
    else:
        print("[5/6] Generación de gráficas omitida (--no-plots).")

    metadata_path = PROCESSED_DIR / "pipeline_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "top_genre_columns": genre_cols,
                "cleaning_report": cleaning_report,
                "dataset_shapes": {k: list(v.shape) for k, v in datasets.items()},
                "csv_exports": csv_paths,
                "figures": [str(p) for p in figure_paths],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("[6/6] Ejecutando auditoría automática (steam-ml-audit)...")
    audit_summary = run_pipeline_audit(datasets, genre_cols, cleaning_report)

    json_report = REPORTS_DIR / "pipeline_audit_report.json"
    md_report = REPORTS_DIR / "pipeline_audit_report.md"
    with open(json_report, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2, ensure_ascii=False)
    with open(md_report, "w", encoding="utf-8") as f:
        f.write(format_audit_markdown(audit_summary))

    print(
        f"\nAuditoría finalizada -> Estado: {audit_summary['overall_status']} "
        f"(PASS={audit_summary['counts']['pass']}, "
        f"WARN={audit_summary['counts']['warn']}, "
        f"FAIL={audit_summary['counts']['fail']})"
    )
    print(f"Reportes guardados en:\n  - {md_report}\n  - {json_report}")
    return 0 if audit_summary["counts"]["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
