"""Generación de gráficas diagnósticas del pipeline Steam ML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import (
    CLUSTERING_CONTINUOUS_FEATURES,
    FIGURES_DIR,
    RECEPTION_LABELS,
    SNAPSHOT_SENSITIVE_FEATURES,
)

# Paleta accesible para daltonismo (azul / naranja / verde / rojo suave / morado)
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def _configure_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.titlesize": 14,
    })


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_catalog_and_evolution(
    datasets: dict[str, pd.DataFrame],
    cleaning_report: dict[str, Any],
    out_path: Path,
) -> Path:
    """Figura 1: Embudo de limpieza / subconjuntos y evolución anual de lanzamientos."""
    df_clean = datasets["steam_clean"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel izquierdo: Embudo de registros y tamaños de subconjuntos
    stages = [
        ("Catálogo crudo", cleaning_report["rows_raw"], PALETTE[5]),
        ("Catálogo comercial limpio", len(df_clean), PALETTE[0]),
        ("Clasificación (>=10 res.)", len(datasets["cls_10"]), PALETTE[2]),
        ("Clasificación (>=50 res.)", len(datasets["cls_50"]), PALETTE[2]),
        ("Regresión activos (CCU>0)", len(datasets["reg_active"]), PALETTE[1]),
        ("Clustering exitosos (>=500)", len(datasets["exitosos"]), PALETTE[4]),
    ]
    labels = [s[0] for s in stages][::-1]
    counts = [s[1] for s in stages][::-1]
    colors = [s[2] for s in stages][::-1]

    bars = axes[0].barh(labels, counts, color=colors, edgecolor="white")
    max_c = max(counts) if counts else 1
    for bar, val in zip(bars, counts):
        pct = val / max(cleaning_report["rows_raw"], 1) * 100
        axes[0].text(
            val + max_c * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
        )
    axes[0].set_xlim(0, max_c * 1.28)
    axes[0].set_title("Volumen por etapa de limpieza y subconjunto de modelado")
    axes[0].set_xlabel("Número de registros")
    _clean_spines(axes[0])

    # Panel derecho: Evolución anual (2010–2025) marcando el corte temporal (>=2024)
    yearly = df_clean[(df_clean["Año"] >= 2010) & (df_clean["Año"] <= 2025)]["Año"].value_counts().sort_index()
    bar_colors = [PALETTE[1] if y >= 2024 else PALETTE[0] for y in yearly.index]
    axes[1].bar(yearly.index.astype(str), yearly.values, color=bar_colors, edgecolor="white")
    axes[1].set_title("Lanzamientos comerciales por año (2010–2025)")
    axes[1].set_xlabel("Año de lanzamiento (naranja = corte temporal >=2024)")
    axes[1].set_ylabel("Cantidad de videojuegos")
    axes[1].tick_params(axis="x", rotation=45)
    _clean_spines(axes[1])

    fig.suptitle("Resumen del catálogo limpio de Steam y partición temporal", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_regression_ccu_diagnostics(
    datasets: dict[str, pd.DataFrame],
    out_path: Path,
) -> Path:
    """Figura 2: Distribución de Peak CCU (ceros vs log1p) y correlaciones con ablación."""
    df_all = datasets["steam_clean"]
    df_reg = datasets["reg_active"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [0.9, 1.2, 1.4]})

    # Panel 1: Inflación de ceros
    n_zero = int((df_all["Peak CCU"] == 0).sum())
    n_pos = int((df_all["Peak CCU"] > 0).sum())
    pct_zero = n_zero / max(len(df_all), 1) * 100
    pct_pos = n_pos / max(len(df_all), 1) * 100
    bars = axes[0].bar(
        ["Peak CCU = 0\n(sin actividad)", "Peak CCU > 0\n(activos)"],
        [pct_zero, pct_pos],
        color=[PALETTE[5], PALETTE[0]],
        edgecolor="white",
    )
    for bar, val, cnt in zip(bars, [pct_zero, pct_pos], [n_zero, n_pos]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.1f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("% del catálogo comercial")
    axes[0].set_title("Inflación de ceros en Peak CCU")
    _clean_spines(axes[0])

    # Panel 2: Histograma de log1p(Peak CCU) en activos
    log_ccu = df_reg["log_ccu"].dropna()
    axes[1].hist(log_ccu, bins=30, color=PALETTE[0], edgecolor="white", alpha=0.85)
    med = float(log_ccu.median())
    mean = float(log_ccu.mean())
    axes[1].axvline(med, color=PALETTE[2], linestyle="--", linewidth=1.8, label=f"Mediana: {med:.2f} (~{np.expm1(med):.0f} CCU)")
    axes[1].axvline(mean, color=PALETTE[1], linestyle=":", linewidth=1.8, label=f"Media: {mean:.2f}")
    axes[1].set_title("Distribución de log1p(Peak CCU) en activos")
    axes[1].set_xlabel("log1p(Peak CCU)")
    axes[1].set_ylabel("Frecuencia (juegos)")
    axes[1].legend(frameon=True)
    _clean_spines(axes[1])

    # Panel 3: Correlación Spearman de variables pre-lanzamiento (destacando Discount / DLC count)
    cand_vars = [
        "Price", "Discount", "DLC count", "Achievements", "n_idiomas", "n_idiomas_audio",
        "es_gratis", "tiene_metacritic", "Mac", "Linux", "Multi-player", "Co-op",
        "dev_juegos_previos", "dev_prev_pct_pos", "dev_prev_logCCU", "Año",
    ]
    present = [c for c in cand_vars if c in df_reg.columns]
    corr = df_reg[present].corrwith(df_reg["log_ccu"], method="spearman").dropna().sort_values()
    bar_colors = [PALETTE[1] if c in SNAPSHOT_SENSITIVE_FEATURES else PALETTE[0] for c in corr.index]
    axes[2].barh(corr.index, corr.values, color=bar_colors, edgecolor="white")
    axes[2].axvline(0, color="#333333", linewidth=0.9)
    axes[2].set_title("Spearman con log1p(Peak CCU)\n(naranja = sensibles a instantánea)")
    axes[2].set_xlabel("Correlación de Spearman (ρ)")
    _clean_spines(axes[2])

    fig.suptitle("Diagnóstico para Regresión: Peak CCU y sensibilidad a DLC count / Discount", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_classification_reception(
    datasets: dict[str, pd.DataFrame],
    out_path: Path,
) -> Path:
    """Figura 3: Distribución de % positivas, balance cls_10 vs cls_50 e historial dev."""
    df_10 = datasets["cls_10"]
    df_50 = datasets["cls_50"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel 1: Histograma de % positivas
    axes[0].hist(df_10["% positivas"].dropna(), bins=35, color=PALETTE[0], edgecolor="white", alpha=0.85)
    axes[0].axvline(70, color=PALETTE[3], linestyle="--", linewidth=1.8, label="Corte 70%")
    axes[0].axvline(85, color=PALETTE[2], linestyle="--", linewidth=1.8, label="Corte 85%")
    axes[0].set_title("Distribución de % positivas (>=10 reseñas)")
    axes[0].set_xlabel("% de reseñas positivas")
    axes[0].set_ylabel("Frecuencia (juegos)")
    axes[0].legend(frameon=True)
    _clean_spines(axes[0])

    # Panel 2: Balance de clases cls_10 vs cls_50
    x = np.arange(len(RECEPTION_LABELS))
    width = 0.36
    pct_10 = [(df_10["clase_recepcion"] == lbl).mean() * 100 for lbl in RECEPTION_LABELS]
    pct_50 = [(df_50["clase_recepcion"] == lbl).mean() * 100 for lbl in RECEPTION_LABELS]

    b1 = axes[1].bar(x - width / 2, pct_10, width, label=f">=10 res. (n={len(df_10):,})", color=PALETTE[0], edgecolor="white")
    b2 = axes[1].bar(x + width / 2, pct_50, width, label=f">=50 res. (n={len(df_50):,})", color=PALETTE[1], edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["<70%\nMixta/Neg.", "70–84%\nPositiva", ">=85%\nMuy pos."])
    axes[1].set_ylim(0, max(pct_10 + pct_50) + 9)
    axes[1].set_ylabel("% del subconjunto")
    axes[1].set_title("Balance de clases: umbral >=10 vs >=50")
    axes[1].legend(frameon=True)
    _clean_spines(axes[1])

    # Panel 3: Boxplot historial previo del desarrollador por clase
    sub_dev = df_10.dropna(subset=["dev_prev_pct_pos"]).copy()
    if len(sub_dev) > 0:
        sns.boxplot(
            data=sub_dev,
            x="clase_recepcion",
            y="dev_prev_pct_pos",
            order=RECEPTION_LABELS,
            hue="clase_recepcion",
            hue_order=RECEPTION_LABELS,
            palette=[PALETTE[3], PALETTE[1], PALETTE[2]],
            legend=False,
            ax=axes[2],
            showfliers=False,
        )
    axes[2].set_xticks(range(len(RECEPTION_LABELS)))
    axes[2].set_xticklabels(["<70%", "70–84%", ">=85%"])
    axes[2].set_xlabel("Clase de recepción del juego actual")
    axes[2].set_ylabel("Historial previo del estudio (% positivas)")
    axes[2].set_title("Señal del historial del desarrollador")
    _clean_spines(axes[2])

    fig.suptitle("Diagnóstico para Clasificación: recepción de jugadores y señal histórica", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_clustering_profiles(
    datasets: dict[str, pd.DataFrame],
    out_path: Path,
) -> Path:
    """Figura 4: Correlación entre variables de clustering y espacio Precio vs Playtime."""
    df_exit = datasets["exitosos"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Panel 1: Matriz de correlación de Spearman
    corr = df_exit[CLUSTERING_CONTINUOUS_FEATURES].corr(method="spearman")
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.5,
        ax=axes[0],
        cbar_kws={"label": "Spearman ρ"},
    )
    axes[0].set_title("Correlación (Spearman) — Variables de clustering")

    # Panel 2: Espacio log_price vs log_playtime_med coloreado por Multi-player
    sample = df_exit.sample(min(3000, len(df_exit)), random_state=42)
    for val, lbl, col in [(0, "Solo Single-player / Otro", PALETTE[0]), (1, "Multi-player", PALETTE[1])]:
        sub = sample[sample["Multi-player"] == val]
        axes[1].scatter(
            sub["log_price"],
            sub["log_playtime_med"],
            alpha=0.45,
            s=18,
            label=f"{lbl} (n={len(sub):,})",
            color=col,
            edgecolors="none",
        )
    axes[1].set_title("Juegos exitosos: log1p(Price) vs log1p(Playtime mediano)")
    axes[1].set_xlabel("log1p(Price en USD)")
    axes[1].set_ylabel("log1p(Median playtime forever en min)")
    axes[1].legend(frameon=True)
    _clean_spines(axes[1])

    fig.suptitle(f"Diagnóstico para Agrupamiento: juegos exitosos (n = {len(df_exit):,})", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    datasets: dict[str, pd.DataFrame],
    cleaning_report: dict[str, Any],
    figures_dir: str | Path = FIGURES_DIR,
) -> list[Path]:
    """Genera y guarda todas las gráficas diagnósticas del pipeline."""
    _configure_style()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_catalog_and_evolution(datasets, cleaning_report, out_dir / "01_catalogo_limpieza_y_evolucion.png"),
        plot_regression_ccu_diagnostics(datasets, out_dir / "02_regresion_peak_ccu_y_ablacion.png"),
        plot_classification_reception(datasets, out_dir / "03_clasificacion_recepcion_y_clases.png"),
        plot_clustering_profiles(datasets, out_dir / "04_clustering_juegos_exitosos.png"),
    ]
    return paths
