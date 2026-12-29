# Limpieza de Datos, Ingeniería de Características y Pipeline — Catálogo de Steam

Este documento resume todo el proceso reproducible de **ingesta, limpieza, corrección de inconsistencias, generación de variables, preprocesamiento sin fuga de datos y auditoría** aplicado sobre `games.csv`, tomando como base el análisis exploratorio ([EDA_Steam_Final_Colab.ipynb](EDA_Steam_Final_Colab.ipynb)) y las decisiones de modelado ([analisis_modelado_steam.md](analisis_modelado_steam.md)).

---

## 1. Arquitectura del pipeline

El flujo está organizado de forma modular dentro de `src/steam_ml/` y se ejecuta completo desde un solo punto de entrada (`scripts/run_pipeline.py`):

```text
├── scripts/
│   └── run_pipeline.py          # Orquestador principal (limpieza, exportación, gráficas y auditoría)
├── src/steam_ml/
│   ├── config.py                # Esquema de 40 columnas, listas de fuga, umbrales y rutas
│   ├── cleaning.py              # Ingesta defensiva por bloques y limpieza del catálogo
│   ├── features.py              # Ingeniería de características y subconjuntos por tarea
│   ├── pipelines.py             # ColumnTransformer / Pipeline de scikit-learn sin fuga
│   ├── splits.py                # Corte temporal y GroupKFold / StratifiedGroupKFold por estudio
│   ├── plots.py                 # Generación automática de gráficas diagnósticas
│   └── audit.py                 # Auditoría automática (22 verificaciones)
├── tests/
│   └── test_pipeline.py         # Pruebas unitarias automatizadas (pytest)
├── data/processed/              # Datasets limpios en Parquet y CSV (data/processed/csv/)
└── reports/
    ├── pipeline_audit_report.md # Reporte automático de auditoría
    └── figures/                 # Gráficas diagnósticas en PNG
```

### Cómo ejecutarlo

```bash
# Ejecutar pipeline completo (Parquet + CSV + gráficas + auditoría)
python scripts/run_pipeline.py

# Opciones rápidas (omitir CSVs o gráficas)
python scripts/run_pipeline.py --no-csv
python scripts/run_pipeline.py --no-plots

# Ejecutar pruebas unitarias
pytest tests/test_pipeline.py -v
```

---

## 2. Ingesta defensiva y corrección de esquema

Al inspeccionar `games.csv` se detectó un error estructural en la primera fila:
- El encabezado original contenía **39 nombres de columna**, pero cada registro tenía **40 valores**, debido a que `Discount` y `DLC count` estaban pegados sin coma como `DiscountDLC count`.
- **Solución ([`cleaning.py`](src/steam_ml/cleaning.py)):** se lee el archivo en bloques (`chunksize=30_000`) omitiendo el encabezado original (`header=None, skiprows=1, index_col=False`), asignando explícitamente los **40 nombres correctos** y conservando las **26 columnas con valor analítico** (descartando URLs, descripciones extensas y columnas vacías como `Score rank` y `Movies`).

---

## 3. Reglas de limpieza e inconsistencias corregidas

A partir de los **122,611 registros crudos**, se aplicaron las siguientes reglas y correcciones:

| Etapa / Filtro | Registros afectados | Acción aplicada |
| :--- | ---: | :--- |
| Filas crudas leídas | 122,611 | Ingesta con esquema corregido de 40 columnas. |
| Filas estructuralmente corruptas | 0 | Verificación de tipos en `AppID`, `Price`, `Release date`, `Mac`, `Linux`, `Positive`, `Negative`. |
| Duplicados por `AppID` | 0 | Regla explícita `drop_duplicates(subset=["AppID"], keep="first")`. |
| Ruido de catálogo (no-juegos) | 8,871 | Eliminación por nombre de *playtests*, *demos*, *soundtracks*, *betas*, *OST* y *prologues*. |
| Software puro (no videojuegos) | 1,196 | Eliminación de aplicaciones cuyos géneros son exclusivamente de software (`Utilities`, `Animation & Modeling`, `Design & Illustration`, `Audio/Video Production`, `Game Development`, etc.), como *Houdini Indie* ($269.99) o *Aartform Curvy 3D* ($299.99). |
| **Catálogo comercial limpio** | **112,544 (91.79%)** | **Base consolidada para modelado (años 1997 – 2026).** |

### Inconsistencias adicionales detectadas y resueltas

1. **Juegos de pago marcados erróneamente como gratuitos (39 registros):**
   - Se detectaron títulos comerciales con `Price = 0.0` y `Discount > 0` (por ejemplo, *Batman: Arkham City* con 80 % de descuento o *Yakuza 0* con 45 %, por estar retirados o en promoción temporal).
   - **Corrección:** `es_gratis` se define como `((Price == 0) & (Discount == 0)) | Genres contiene "Free To Play"`.
2. **Fuga de historial en lanzamientos del mismo día (2,349 registros):**
   - Cuando un mismo desarrollador publica varios juegos en la misma fecha, un acumulado simple por fila filtra información entre lanzamientos simultáneos.
   - **Corrección:** `dev_juegos_previos`, `dev_prev_pct_pos` y `dev_prev_logCCU` se calculan agregando por `(Developers, Release date)` tomando únicamente fechas **estrictamente anteriores**.
3. **Normalización de textos vacíos en `Developers`:**
   - Cadenas vacías o con espacios (`""`, `"   "`) se normalizan a `NaN` antes de calcular el historial, garantizando que los estudios sin registro mantengan `dev_* = NaN` (0.23 % del catálogo).
4. **Precios extremos (`> $200 USD`, 4 registros en el catálogo final; p99 = `$29.99`, máx = `$999.98`):**
   - No se eliminan arbitrariamente en los datos crudos limpios; se recortan **únicamente dentro de `fit()`** en entrenamiento mediante `QuantileClipper(upper_q=0.995)` para evitar fuga hacia validación/prueba.

![Resumen de limpieza y evolución temporal](reports/figures/01_catalogo_limpieza_y_evolucion.png)

---

## 4. Ingeniería de características y control de fuga de datos

En [`features.py`](src/steam_ml/features.py) se generan las variables derivadas:
- **Temporales:** `Año`, `Mes`.
- **Producto y mercado:** `es_gratis`, `tiene_metacritic`, `n_idiomas`, `n_idiomas_audio`, `Single-player`, `Multi-player`, `Co-op`.
- **Top 10 géneros binarios (`g_*`):** `g_Indie`, `g_Casual`, `g_Action`, `g_Adventure`, `g_Simulation`, `g_Strategy`, `g_RPG`, `g_Free To Play`, `g_Early Access`, `g_Sports`.
- **Historial del desarrollador:** `dev_juegos_previos`, `dev_prev_pct_pos`, `dev_prev_logCCU`.
- **Variables objetivo y auxiliares:** `Total reseñas`, `% positivas`, `owners_min/max/mid`, `log_ccu`, `tiene_ccu_activo`, `clase_recepcion` (`<70%`, `70-84%`, `>=85%`) y `clase_recepcion_id`.

### Reglas estrictas anti-fuga ([`config.py`](src/steam_ml/config.py) y [`pipelines.py`](src/steam_ml/pipelines.py))
- **Excluidas de cualquier modelo supervisado (`LEAKAGE_COLUMNS`):** `Positive`, `Negative`, `Total reseñas`, `% positivas`, `Recommendations`, `Average/Median playtime*`, `Estimated owners`, `owners_*`, `Reviews`, `Tags` y `Peak CCU`.
- **Modo de ablación temporal (`include_snapshot_features=True/False`):** permite entrenar y comparar exactamente los mismos modelos **con** (28 variables) y **sin** (26 variables) `Discount` y `DLC count`, ya que provienen de una fotografía estática del catálogo.

![Diagnóstico de Regresión y sensibilidad a DLC count / Discount](reports/figures/02_regresion_peak_ccu_y_ablacion.png)

---

## 5. Datasets generados por tarea

Cada ejecución guarda los 5 datasets limpios en formato **Parquet** (`data/processed/`) y **CSV** (`data/processed/csv/`):

| Dataset | Filas | Columnas | Criterio de selección | Uso principal |
| :--- | ---: | ---: | :--- | :--- |
| `steam_clean` | 112,544 | 57 | Catálogo comercial limpio completo | Regresión en 2 etapas (*Hurdle* / Tweedie) y base general |
| `reg_active` | 19,280 | 57 | `Peak CCU > 0` (17.13 % del catálogo) | Regresión sobre `log1p(Peak CCU)` en juegos activos |
| `cls_10` | 55,809 | 57 | `Total reseñas >= 10` | Clasificación multiclase/ordinal principal |
| `cls_50` | 30,203 | 57 | `Total reseñas >= 50` | Análisis de sensibilidad de clasificación |
| `exitosos` | 10,403 | 64 | `Total reseñas >= 500` (incluye `log_*`) | Agrupamiento (clustering) y perfilamiento de juegos exitosos |

### Diagnósticos visuales de Clasificación y Agrupamiento

![Diagnóstico de Clasificación](reports/figures/03_clasificacion_recepcion_y_clases.png)

![Diagnóstico de Agrupamiento](reports/figures/04_clustering_juegos_exitosos.png)

---

## 6. Preprocesamiento `scikit-learn` y estrategias de validación

- **Preprocesadores encapsulados ([`pipelines.py`](src/steam_ml/pipelines.py)):**
  - `"linear"`: `QuantileClipper` + `log1p` en variables sesgadas (`Price`, `Achievements`, `DLC count`, `dev_juegos_previos`), `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler`.
  - `"rf"`: `QuantileClipper` + `SimpleImputer(strategy="median", add_indicator=True)` sin escalado.
  - `"tree"` (LightGBM / XGBoost / CatBoost): `QuantileClipper` en sesgadas conservando `NaN` nativos para estudios debutantes.
  - Clustering (`build_clustering_preprocessor`): imputación mediana + `RobustScaler` + `PCA` opcional (90 % varianza) únicamente sobre variables continuas, dejando variables binarias, géneros y tags para perfilamiento *post-hoc*.
- **Validación sin fuga ([`splits.py`](src/steam_ml/splits.py)):**
  - **Corte temporal estricto:** entrenamiento en años anteriores y prueba en años recientes (`>= 2024`).
  - **Validación agrupada (`GroupKFold` / `StratifiedGroupKFold`) por `Developers`:** 0 solapamiento de estudios entre entrenamiento y validación (los juegos sin desarrollador reciben un identificador individual `__unknown_dev_<AppID>`).

---

## 7. Resumen de verificación y auditoría

- **Pruebas unitarias (`pytest tests/test_pipeline.py`):** **7/7 aprobadas** (limpieza, historial mismo día sin fuga, cero fuga y ablación, `QuantileClipper` solo en train, preprocesadores/splits, software puro + `es_gratis` y generación de las 4 gráficas).
- **Auditoría automática ([`reports/pipeline_audit_report.md`](reports/pipeline_audit_report.md)):** **`PASS` (22/22 verificaciones en verde, 0 advertencias, 0 fallos)**.
