# Reporte de Auditoría del Pipeline de Datos — Steam ML

**Estado global:** `PASS` (PASS: 22 | WARN: 0 | FAIL: 0)

## 1. Resumen de limpieza
- Filas crudas leídas: **122,611**
- Filas descartadas por corrupción estructural: **0**
- Duplicados por `AppID` eliminados: **0**
- Ítems de ruido de catálogo eliminados (demos/playtests/OST/etc.): **8,871**
- Ítems de software puro eliminados (utilidades/3D/audio): **1,196**
- Filas limpias finales (catálogo comercial): **112,544** (91.79%)
- Rango de años: **1997 – 2026**
- Juegos con `Peak CCU == 0`: **82.87%**
- Juegos sin `Developers` registrado: **0.23%**
- Anomalías detectadas: `{'release_year_out_of_range': 0, 'price_zero_with_discount': 39}`

## 2. Datasets generados (`data/processed/`)

| Dataset | Filas | Columnas |
| :--- | ---: | ---: |
| `steam_clean.parquet` | 112,544 | 57 |
| `reg_active.parquet` | 19,280 | 57 |
| `cls_10.parquet` | 55,809 | 57 |
| `cls_50.parquet` | 30,203 | 57 |
| `exitosos.parquet` | 10,403 | 64 |

## 3. Verificaciones de auditoría (`steam-ml-audit`)

| Estado | Verificación | Detalle |
| :--- | :--- | :--- |
| `PASS` | `unique_appid` | Duplicados restantes en AppID: 0 |
| `PASS` | `chronological_sort` | Rango de fechas: 1997-06-30 -> 2026-01-05 |
| `PASS` | `missing_dev_history_is_nan` | El historial dev_* es estrictamente NaN cuando Developers falta. |
| `PASS` | `no_negative_key_metrics` | Sin valores negativos en Price, Peak CCU ni conteos de reseñas. |
| `PASS` | `no_pure_software_items` | Ítems de software puro restantes en el catálogo comercial: 0 |
| `PASS` | `consistent_free_vs_discount` | Juegos de pago (no F2P) marcados erróneamente como es_gratis con Discount>0: 0 |
| `PASS` | `release_year_range` | Años fuera de [1995, 2026]: 0 (min=1997, max=2026) |
| `PASS` | `extreme_price_visibility` | Precios > $200 USD: 4 (p99=$29.99, max=$999.98); recortados solo en fit() por QuantileClipper. |
| `PASS` | `zero_leakage_features_snapshot_True` | 28 features válidas; intersección con LEAKAGE_COLUMNS=[] |
| `PASS` | `zero_leakage_features_snapshot_False` | 26 features válidas; intersección con LEAKAGE_COLUMNS=[] |
| `PASS` | `ablation_excludes_snapshot_features` | Modo ablación excluye Discount y DLC count correctamente (presentes=[]). |
| `PASS` | `temporal_split_regression` | Corte regresión Año >= 2024: train=13,991 (<2024), test=5,289 (>=2024) |
| `PASS` | `preprocessor_reg_linear_full` | shape_train=(13991, 30), shape_test=(5289, 30), has_nan=False, has_inf=False |
| `PASS` | `preprocessor_reg_linear_ablation` | shape_train=(13991, 28), shape_test=(5289, 28), has_nan=False, has_inf=False |
| `PASS` | `preprocessor_reg_rf_full` | shape_train=(13991, 30), shape_test=(5289, 30), has_nan=False, has_inf=False |
| `PASS` | `preprocessor_reg_rf_ablation` | shape_train=(13991, 28), shape_test=(5289, 28), has_nan=False, has_inf=False |
| `PASS` | `preprocessor_reg_tree_full` | shape_train=(13991, 28), shape_test=(5289, 28), has_nan=True, has_inf=False |
| `PASS` | `preprocessor_reg_tree_ablation` | shape_train=(13991, 26), shape_test=(5289, 26), has_nan=True, has_inf=False |
| `PASS` | `group_cv_zero_developer_overlap` | StratifiedGroupKFold (5 folds, n=55,809): solapamiento de desarrolladores train/val = 0 |
| `PASS` | `classification_target_complete` | cls_10=55,809, cls_50=30,203; clases válidas en 100% de filas. |
| `PASS` | `clustering_preprocessor_pca_False` | df_exitosos shape=(10403, 8), nan=False, inf=False |
| `PASS` | `clustering_preprocessor_pca_True` | df_exitosos shape=(10403, 6), nan=False, inf=False |
