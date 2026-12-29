# Steam Games ML — Limpieza, Pipeline de Datos y Modelado

Proyecto de ciencia de datos y aprendizaje automático sobre el catálogo histórico de videojuegos de Steam (`games.csv`), estructurado para abordar tres tareas principales:

1. **Regresión:** predecir jugadores simultáneos máximos (`Peak CCU`).
2. **Clasificación:** predecir la recepción entre jugadores (`<70%`, `70–84%`, `>=85%`).
3. **Agrupamiento (Clustering):** descubrir perfiles de videojuegos exitosos (`Total reseñas >= 500`).

![Resumen de limpieza y evolución temporal](reports/figures/01_catalogo_limpieza_y_evolucion.png)

## Documentación principal

- **[limpieza_y_pipeline_datos.md](limpieza_y_pipeline_datos.md):** resumen detallado de la limpieza, corrección de inconsistencias, ingeniería de características, control de fuga de datos y verificación.
- **[analisis_modelado_steam.md](analisis_modelado_steam.md):** diseño técnico de modelos, métricas, funciones de pérdida y validación para las 3 tareas.
- **[EDA_Steam_Final_Colab.ipynb](EDA_Steam_Final_Colab.ipynb):** análisis exploratorio de datos (EDA) base.
- **[reports/pipeline_audit_report.md](reports/pipeline_audit_report.md):** reporte automático de auditoría (`22/22 PASS`).

## Estructura del proyecto

```text
├── scripts/
│   └── run_pipeline.py          # Ejecuta limpieza, features, exportación, gráficas y auditoría
├── src/steam_ml/
│   ├── config.py                # Esquema de 40 columnas, reglas anti-fuga y umbrales
│   ├── cleaning.py              # Ingesta defensiva y filtrado de ruido/software puro
│   ├── features.py              # Ingeniería de características e historial sin fuga de mismo día
│   ├── pipelines.py             # Preprocesadores scikit-learn (linear, rf, tree, clustering)
│   ├── splits.py                # Corte temporal y GroupKFold / StratifiedGroupKFold
│   ├── plots.py                 # Gráficas diagnósticas en reports/figures/
│   └── audit.py                 # Auditoría automática del pipeline
├── tests/
│   └── test_pipeline.py         # Pruebas unitarias (pytest)
└── reports/
    ├── pipeline_audit_report.md
    └── figures/
```

## Inicio rápido

1. Coloca el archivo `games.csv` en la raíz del proyecto (no se versiona en Git por su tamaño de 389 MB).
2. Instala las dependencias:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Ejecuta las pruebas y el pipeline completo:

```bash
pytest tests/test_pipeline.py -v
python scripts/run_pipeline.py
```

Esto generará los datasets limpios en `data/processed/` (`.parquet`) y `data/processed/csv/` (`.csv`), las gráficas en `reports/figures/` y los reportes en `reports/`.
