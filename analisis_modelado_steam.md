# Análisis de Modelado: Catálogo de Videojuegos de Steam

Este documento sintetiza las **métricas, algoritmos, modelos y funciones** recomendadas para abordar las tres preguntas propuestas en el análisis exploratorio (`EDA_Steam_Final_Colab.ipynb`), incluyendo justificación técnica, ventajas, desventajas y consideraciones metodológicas.

---

## Consideraciones metodológicas previas al modelado

El EDA resuelve adecuadamente la corrección del encabezado (`DiscountDLC count`), el filtrado de ruido de catálogo (*demos*, *playtests*, *soundtracks*), la distinción entre ceros reales y ausencias de medición, y la detección de fuga de datos (*data leakage*) en `Tags` y en las métricas post-lanzamiento.

Antes de entrenar, conviene cuidar dos aspectos sutiles:
1. **Posible fuga temporal parcial en variables "pre-lanzamiento":** `DLC count`, `Discount`, `tiene_metacritic` (y `dev_prev_*`, como ya se documenta en el notebook) provienen de una fotografía estática del catálogo. Un juego exitoso suele recibir más DLCs y descuentos *después* del lanzamiento. Es recomendable evaluar los modelos **con y sin** `DLC count` / `Discount` para medir cuánto depende el desempeño predictivo de esas señales.
2. **Estrategia de validación (temporal y agrupada):** Dado que el volumen y dinámica de Steam cambian fuertemente por `Año` y un mismo estudio publica múltiples juegos, además de `KFold` / `StratifiedKFold`, conviene validar con:
   - **Corte temporal** (entrenar con años anteriores y evaluar en años recientes).
   - **`GroupKFold` por `Developers`** (para evaluar la generalización a estudios debutantes).

---

## 1. Regresión: *¿Cuántos jugadores simultáneos (`Peak CCU`) puede alcanzar un videojuego?*

**Diagnóstico del problema:** Más del 80 % de los juegos registra `Peak CCU = 0` (inflación extrema de ceros) y el resto presenta una cola extremadamente pesada (desde 1 jugador hasta millones en títulos masivos).

### Modelos y algoritmos recomendados

| Algoritmo / Modelo | Por qué aplicarlo | Ventajas | Desventajas |
| :--- | :--- | :--- | :--- |
| **LightGBM / XGBoost / CatBoost** *(Recomendado principal)* | Capturan relaciones no lineales e interacciones complejas (ej. `Multi-player` + `es_gratis` + `dev_prev_logCCU`) y manejan `NaN` de forma nativa. | Alto rendimiento en datos tabulares; no requieren escalado; manejan nativamente los `NaN` de estudios debutantes (`dev_*`). | Mayor riesgo de sobreajuste si no se regularizan (`max_depth`, `min_child_samples`, `learning_rate`); menos interpretables sin SHAP. |
| **Enfoque en 2 etapas (*Hurdle Model*)**: Clasificador binario (`Peak CCU > 0`) + Regresor (`log1p(Peak CCU)`) | Resuelve directamente el >80 % de ceros sin descartar la mayoría del catálogo comercial. | Permite predecir sobre **cualquier** juego nuevo (primero probabilidad de tener actividad y luego magnitud esperada). | Doble mantenimiento y propagación de error entre la etapa 1 y la etapa 2. |
| **Regresión Ridge / ElasticNet / HuberRegressor** *(Baseline)* | Punto de referencia lineal rápido sobre `log1p(Peak CCU)`. | Muy interpretables; rápidos; `HuberRegressor` resiste outliers sin perder estabilidad; `ElasticNet` lidia con la colinealidad entre variables de entrada. | No capturan interacciones no lineales complejas; requieren imputación explícita y escalado (`StandardScaler`). |
| **Random Forest / Extra Trees** | Comparativa de *bagging* frente a *boosting*. | Robustos frente a ruido y menos sensibles a hiperparámetros que el *boosting*. | Más pesados en memoria, más lentos en datasets grandes y suelen rendir algo por debajo de LightGBM/CatBoost. |
| **LightGBM / GLM con pérdida Tweedie** | Alternativa de **una sola etapa** diseñada para variables no negativas con masa en cero y cola positiva. | Evita dividir el modelo en dos etapas. | El hiperparámetro de potencia `tweedie_variance_power` ($1 < p < 2$) requiere ajuste fino y puede ser inestable ante valores extremos. |

### Funciones de transformación y pérdida clave
- **Transformación objetivo `np.log1p(y)` / `np.expm1(y_pred)`:** Estabiliza la varianza y evita que unos pocos megahits dominen los gradientes. *Nota:* al volver a la escala original con `expm1`, la predicción estima la **mediana** condicional y no la media (subestima ligeramente el promedio real salvo que se aplique corrección de sesgo como el estimador *smearing* de Duan).
- **Función de pérdida `Huber` o `L1 (MAE)` sobre `log1p(y)`:** Menos sensible que `MSE` a lanzamientos virales atípicos (outliers reales).
- **Imputación + indicador de faltante (`SimpleImputer(add_indicator=True)`):** Para modelos lineales o Random Forest, permite distinguir "estudio nuevo sin historial" de "estudio con historial promedio".

### Métricas de evaluación
- **RMSLE** (equivalente a **RMSE sobre `log1p(y)`**): Penaliza errores relativos (equivocarse entre 10 y 100 jugadores pesa igual que entre 1,000 y 10,000). *Desventaja:* no está expresada directamente en número de jugadores.
- **MAE en escala logarítmica:** Más robusta ante outliers que RMSE y fácil de interpretar como factor multiplicativo aproximado ($\exp(\text{MAE})$).
- **$R^2$ en escala logarítmica:** Indica qué proporción de la varianza de `log1p(Peak CCU)` explican las variables pre-lanzamiento.
- **Correlación de Spearman ($\rho$) entre $y$ y $\hat{y}$:** Evalúa si el modelo ordena correctamente los juegos de menor a mayor éxito potencial, independientemente de errores de calibración.
- **Nota sobre RMSE/MAE en escala original:** Conviene evitarlas como métricas principales, ya que un solo megahit con error de cientos de miles de jugadores distorsiona toda la evaluación.

---

## 2. Clasificación: *¿Qué recepción tiene un videojuego entre los jugadores?*

**Diagnóstico del problema:** Clasificación multiclase en 3 categorías (`<70%`, `70–84%`, `>=85%`) con **orden natural (ordinal)**, desbalanceo moderado y ruido en las fronteras (un juego con 69.8 % y otro con 70.2 % caen en clases distintas).

### Modelos y algoritmos recomendados

| Algoritmo / Modelo | Por qué aplicarlo | Ventajas | Desventajas |
| :--- | :--- | :--- | :--- |
| **LightGBM / CatBoost / XGBoost (Multiclase)** *(Recomendado principal)* | Manejan relaciones no lineales, variables binarias (géneros/modos) y `NaN` de `dev_prev_pct_pos`. | Excelente desempeño; soportan `sample_weight` para desbalanceo; compatibles con explicabilidad mediante SHAP. | Ignoran por defecto el orden entre clases (tratan igual confundir `<70%` con `>=85%` que con `70–84%`). |
| **Clasificación Ordinal (Enfoque acumulativo de Frank & Hall o `LogisticAT` / `mord`)** | Explota explícitamente el orden `Mixta/Negativa < Positiva < Muy positiva`. | Reduce errores graves (saltar entre clases extremas); suele mejorar la calibración en categorías ordenadas. | Menos directo en `scikit-learn` estándar (requiere entrenar $K-1$ clasificadores binarios: `>=70%` y `>=85%`, o usar librerías externas). |
| **Regresión Logística Multinomial (`class_weight="balanced"`)** *(Baseline)* | Línea base lineal, probabilística e interpretable. | Coeficientes claros (*odds ratios*); probabilidades bien calibradas; muy rápida. | Supone fronteras lineales; requiere imputación, escalado y control de colinealidad (`Price` vs `es_gratis`). |
| **Random Forest (`class_weight="balanced_subsample"`)** | Benchmark no lineal estable. | Poco sensible a outliers; buen rendimiento sin ajuste intensivo. | Probabilidades peor calibradas; más lento que LightGBM. |
| **Alternativa: Regresión sobre `% positivas` + discretización** | Evita la pérdida de información en los cortes del 70 % y 85 %. | Aprovecha la naturaleza continua del porcentaje y permite ponderar por `log1p(Total reseñas)` durante el entrenamiento. | Si se requieren probabilidades calibradas por clase, exige un paso adicional de calibración. |

### Funciones y técnicas clave
- **Manejo del desbalanceo:** Usar `class_weight="balanced"` o `compute_sample_weight("balanced")` en lugar de SMOTE, ya que SMOTE genera puntos sintéticos interpolados que distorsionan variables binarias (géneros, plataformas) y valores faltantes (`dev_*`).
- **Función de pérdida:** `Cross-Entropy` ponderada (estándar) o **Focal Loss** si la clase intermedia (`70–84%`) presenta alta confusión en las fronteras.
- **Suavizado Bayesiano / Límite inferior de Wilson (opcional):** En el umbral `>= 10` reseñas, juegos con 10–15 reseñas tienen alta varianza en `% positivas`. Comparar resultados con umbral `>= 10` vs `>= 50` permite cuantificar el impacto de ese ruido.

### Métricas de evaluación
- **F1-score Macro:** Otorga el mismo peso a las 3 clases independientemente de su frecuencia. *Desventaja:* no distingue la distancia ordinal del error.
- **Matriz de confusión normalizada (por fila / recall):** Muestra exactamente dónde ocurren las confusiones (usualmente entre `Positiva` y las clases adyacentes).
- **Recall y Precision por clase:** Esenciales para detectar si el modelo colapsa hacia la clase mayoritaria.
- **Quadratic Weighted Kappa (QWK) o MAE ordinal:** Penaliza más fuertemente confundir `<70%` con `>=85%` que confundir clases adyacentes; especialmente adecuado para etiquetas ordinales.
- **ROC-AUC (One-vs-Rest, macro) y Log-Loss:** Evalúan la calidad de las probabilidades predichas, no solo la clase asignada.

---

## 3. Agrupamiento: *¿Qué perfiles caracterizan a los videojuegos exitosos?*

**Diagnóstico del problema:** Segmentación no supervisada sobre el subconjunto de juegos exitosos (`Total reseñas >= 500`, y/o `owners_min >= 100k`). Se combinan **variables continuas transformadas (`log1p`)** con **variables binarias** (`es_gratis`, `tiene_metacritic`, `Multi-player`) y persisten valores extremos (megahits).

### Modelos y algoritmos recomendados

| Algoritmo / Modelo | Por qué aplicarlo | Ventajas | Desventajas |
| :--- | :--- | :--- | :--- |
| **K-Means** *(Baseline obligatorio)* | Estándar rápido e interpretable para definir arquetipos (ej. Indie barato, AAA con DLC, F2P multijugador). | Escala muy bien; centroides fáciles de explicar en términos de negocio. | Asume clusters esféricos de igual varianza; sensible a outliers (megahits); la distancia euclidiana no es ideal para mezclar variables continuas y binarias. |
| **Gaussian Mixture Models (GMM)** *(Recomendado)* | Permite clusters con distinta forma, tamaño y correlación entre variables (ej. `log_reviews` y `log_ccu`). | Asignación probabilística (*soft clustering*): un juego híbrido puede pertenecer parcialmente a varios perfiles; ofrece **BIC/AIC** para elegir $K$. | Sensible a la inicialización y a variables binarias (no siguen distribución gaussiana; conviene aplicarlo sobre variables continuas y perfilar las binarias *post-hoc*). |
| **Clustering Jerárquico Aglomerativo (Ward / Average)** | Al filtrar a juegos exitosos, el tamaño de muestra es manejable (unos pocos miles), haciendo viable el enfoque jerárquico. | No exige fijar $K$ de antemano; el **dendrograma** visualiza jerarquías de perfiles (ej. subdividir "Indies" en narrativos vs rejugables). | Costo computacional $O(n^2)$ en memoria; una vez fusionados dos puntos no se reasignan. |
| **HDBSCAN** | Detecta clusters de densidad variable y aísla automáticamente los **megahits atípicos** como ruido (`-1`) sin deformar los demás grupos. | No requiere fijar $K$; no asume esfericidad; excelente para descubrir nichos densos y separar outliers extremos. | Puede etiquetar un porcentaje alto de juegos como ruido si las densidades se solapan; más complejo de explicar a audiencias no técnicas. |
| **K-Prototypes o K-Medoids (PAM) con distancia de Gower** | Específico para **datos mixtos** (continuas + binarias/categóricas como `es_gratis`, `Multi-player`, `tiene_metacritic`). | Trata adecuadamente cada tipo de variable sin sesgar la distancia euclidiana; K-Medoids es robusto frente a outliers. | Mayor costo computacional que K-Means (aunque viable en `df_exitosos`). |

### Funciones de preprocesamiento y apoyo clave
- **Escalado robusto (`RobustScaler`) en lugar de solo `StandardScaler`:** Aunque `log1p` reduce mucho la asimetría, los megahits aún sesgan la media y la desviación estándar; `RobustScaler` usa mediana y rango intercuartílico (IQR).
- **Separar variables de clustering vs. variables de perfilamiento (*post-hoc*):**
  - *Para calcular distancias:* preferir variables continuas poco redundantes (si `log_reviews` y `log_ccu` tienen correlación muy alta, aplicar **PCA** reteniendo 85–90 % de varianza para evitar doble conteo de "popularidad").
  - *Para interpretar y nombrar los clusters:* usar `Genres`, `Tags` (mediante TF-IDF o *Lift* por cluster), `es_gratis`, `Multi-player` y medianas en **escala original** (precio en USD, horas jugadas, reseñas).
- **UMAP / t-SNE:** Recomendados únicamente para **visualización en 2D** de los clusters encontrados (evitar ejecutar K-Means directamente sobre t-SNE porque distorsiona distancias globales).

### Métricas de evaluación
- **Silhouette Score** ($[-1, 1]$): Mide cohesión interna vs separación entre clusters. *Desventaja:* favorece clusters convexos/esféricos (puede penalizar injustamente a HDBSCAN o formas alargadas).
- **Davies-Bouldin Index (DBI)** *(menor es mejor)* y **Calinski-Harabasz Index (CHI)** *(mayor es mejor)*: Complementan al Silhouette evaluando dispersión intra-cluster vs inter-cluster para confirmar el $K$ óptimo.
- **Método del Codo (Inercia)** para K-Means y **BIC / AIC** para GMM: Ayudan a elegir el número de clusters equilibrando ajuste y parsimonia.
- **Estabilidad de clusters (Bootstrap + Adjusted Rand Index / ARI):** Verifica que los grupos sean estables ante re-muestreos (ej. 80 % de los datos) o cambios de semilla aleatoria.
- **Validación estadística e interpretabilidad (Kruskal-Wallis + perfil de medianas):** Confirma que las diferencias entre segmentos sean estadísticamente significativas y accionables.

---

## Resumen práctico para la fase de modelado

1. **Arquitectura sin fuga de datos:** Encapsular imputación, `log1p`, escalado y modelo dentro de `sklearn.pipeline.Pipeline` + `ColumnTransformer` durante toda la validación cruzada.
2. **Escalera de modelos:** En Regresión y Clasificación, entrenar siempre un **baseline lineal** (Ridge / Regresión Logística), un modelo de **bagging** (Random Forest) y uno de **boosting** (LightGBM o CatBoost), comparándolos sobre exactamente las mismas particiones.
3. **Explicabilidad:** Aplicar **SHAP** (`TreeExplainer`) sobre los mejores modelos supervisados para explicar qué variables impulsan tanto el `Peak CCU` como la recepción de los jugadores.
