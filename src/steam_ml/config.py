"""Configuración central, esquemas y listas de variables del proyecto Steam ML."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV_PATH = PROJECT_ROOT / "games.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CSV_PROCESSED_DIR = PROCESSED_DIR / "csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Esquema exacto de 40 columnas (corrige el encabezado pegado "DiscountDLC count")
ALL_40_COLUMNS = [
    "AppID", "Name", "Release date", "Estimated owners", "Peak CCU", "Required age",
    "Price", "Discount", "DLC count", "About the game", "Supported languages",
    "Full audio languages", "Reviews", "Header image", "Website", "Support url",
    "Support email", "Windows", "Mac", "Linux", "Metacritic score", "Metacritic url",
    "User score", "Positive", "Negative", "Score rank", "Achievements",
    "Recommendations", "Notes", "Average playtime forever", "Average playtime two weeks",
    "Median playtime forever", "Median playtime two weeks", "Developers", "Publishers",
    "Categories", "Genres", "Tags", "Screenshots", "Movies",
]

USEFUL_COLUMNS = [
    "AppID", "Name", "Release date", "Estimated owners", "Peak CCU", "Required age",
    "Price", "Discount", "DLC count", "Supported languages", "Full audio languages",
    "Windows", "Mac", "Linux", "Metacritic score", "Positive", "Negative",
    "Achievements", "Recommendations", "Average playtime forever",
    "Median playtime forever", "Developers", "Publishers", "Categories", "Genres", "Tags",
]

NUMERIC_COLUMNS = [
    "AppID", "Peak CCU", "Required age", "Price", "Discount", "DLC count",
    "Metacritic score", "Positive", "Negative", "Achievements", "Recommendations",
    "Average playtime forever", "Median playtime forever",
]

BOOLEAN_OS_COLUMNS = ["Windows", "Mac", "Linux"]

# Filtro de ruido de catálogo (ítems que no son juegos comerciales completos)
NON_GAME_NAME_PATTERN = r"\b(?:playtest|demo|soundtrack|beta|ost|prologue)\b"

# Géneros exclusivamente de software/utilidades (no son videojuegos comerciales)
PURE_SOFTWARE_GENRES = frozenset({
    "Utilities",
    "Design & Illustration",
    "Audio Production",
    "Video Production",
    "Web Publishing",
    "Education",
    "Software Training",
    "Game Development",
    "Photo Editing",
    "Animation & Modeling",
    "Accounting",
})

# Columnas estrictamente prohibidas como predictores en modelos supervisados (fuga post-lanzamiento)
LEAKAGE_COLUMNS = frozenset({
    "Positive",
    "Negative",
    "Total reseñas",
    "% positivas",
    "Recommendations",
    "Average playtime forever",
    "Average playtime two weeks",
    "Median playtime forever",
    "Median playtime two weeks",
    "Estimated owners",
    "owners_min",
    "owners_max",
    "owners_mid",
    "Reviews",
    "Tags",
    "Peak CCU",
    "log_ccu",
    "tiene_ccu_activo",
    "clase_recepcion",
    "clase_recepcion_id",
})

# Variables con posible fuga temporal parcial (instantánea estática del catálogo)
SNAPSHOT_SENSITIVE_FEATURES = ["Discount", "DLC count"]

# Variables numéricas continuas / conteo pre-lanzamiento (sin fuga)
SUPERVISED_BASE_NUMERIC = [
    "Price",
    "Achievements",
    "n_idiomas",
    "n_idiomas_audio",
    "Año",
    "Mes",
]

# Variables de historial del desarrollador (pueden tener NaN en estudios debutantes)
DEVELOPER_HISTORY_FEATURES = [
    "dev_juegos_previos",
    "dev_prev_pct_pos",
    "dev_prev_logCCU",
]

# Variables binarias pre-lanzamiento
SUPERVISED_BINARY_FEATURES = [
    "Mac",
    "Linux",
    "es_gratis",
    "tiene_metacritic",
    "Single-player",
    "Multi-player",
    "Co-op",
]

# Variables con cola pesada que se benefician de log1p en modelos lineales
SKEWED_INPUT_FEATURES = ["Price", "Achievements", "DLC count", "dev_juegos_previos"]

# Umbrales de subconjuntos definidos en el EDA
CLS_MIN_REVIEWS_DEFAULT = 10
CLS_MIN_REVIEWS_STRICT = 50
SUCCESS_MIN_REVIEWS = 500
SUCCESS_MIN_OWNERS = 100_000

# Etiquetas ordinales de recepción
RECEPTION_BINS = [-0.01, 70.0, 85.0, 100.01]
RECEPTION_LABELS = [
    "Mixta/Negativa (<70%)",
    "Positiva (70-84%)",
    "Muy positiva (>=85%)",
]

# Agrupamiento: separación estricta entre variables de distancia vs perfilamiento post-hoc
CLUSTERING_CONTINUOUS_FEATURES = [
    "log_price",
    "log_dlc",
    "log_ccu",
    "log_playtime_med",
    "log_reviews",
    "log_achievements",
    "pct_positivas",
    "n_idiomas",
]

CLUSTERING_PROFILING_FEATURES = [
    "Price",
    "DLC count",
    "Peak CCU",
    "Median playtime forever",
    "Total reseñas",
    "Achievements",
    "% positivas",
    "n_idiomas",
    "es_gratis",
    "tiene_metacritic",
    "Multi-player",
    "Single-player",
    "Co-op",
    "Genres",
    "Tags",
]
