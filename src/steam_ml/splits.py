"""Estrategias de validación temporal y agrupada por desarrollador sin fuga."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def make_developer_groups(df: pd.DataFrame) -> pd.Series:
    """Genera claves de grupo por desarrollador sin colapsar estudios faltantes.

    Cada juego sin `Developers` recibe un ID único (`__unknown_dev_<AppID>`)
    para que `GroupKFold` no mezcle miles de estudios independientes en un solo grupo.
    """
    dev = df["Developers"].astype("string").str.strip().str.lower()
    fallback = "__unknown_dev_" + df["AppID"].astype(str)
    groups = dev.where(dev.notna() & (dev != ""), fallback)
    return pd.Series(groups.to_numpy(), index=df.index, name="dev_group")


def temporal_train_test_split(
    df: pd.DataFrame,
    test_start_year: int | None = None,
    test_fraction: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Genera índices de entrenamiento y prueba por corte temporal estricto.

    Si `test_start_year` es None, selecciona automáticamente el año de corte más
    cercano a `test_fraction` en la cola reciente.
    """
    years = df["Año"].to_numpy()
    if test_start_year is None:
        unique_years = np.sort(np.unique(years))
        best_year = int(unique_years[-1])
        best_diff = float("inf")
        for yr in unique_years[1:]:
            frac = float((years >= yr).mean())
            diff = abs(frac - test_fraction)
            if 0.05 <= frac <= 0.40 and diff < best_diff:
                best_diff = diff
                best_year = int(yr)
        test_start_year = best_year

    train_idx = np.flatnonzero(years < test_start_year)
    test_idx = np.flatnonzero(years >= test_start_year)

    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"Corte temporal inválido en año {test_start_year}: "
            f"train={len(train_idx)}, test={len(test_idx)}"
        )

    return train_idx, test_idx, int(test_start_year)


def make_group_cv(n_splits: int = 5, stratified: bool = False):
    """Devuelve GroupKFold o StratifiedGroupKFold para validación por estudio."""
    if stratified:
        return StratifiedGroupKFold(n_splits=n_splits)
    return GroupKFold(n_splits=n_splits)
