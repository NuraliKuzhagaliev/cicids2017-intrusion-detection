"""Helpers for the error analysis: who is misclassified and what surrounds it."""

import numpy as np
import pandas as pd
import torch

from .mlp import DEVICE


def nearest_train_neighbours(
    queries: np.ndarray, x_train: np.ndarray, labels: np.ndarray, k: int = 25, chunk: int = 200_000
) -> pd.DataFrame:
    """Exact k nearest Train flows (Euclidean, standardised space) per query.

    Returns, per query, the distance to the nearest neighbour, the share of
    attacks among the k neighbours and the most common neighbour label.
    """
    query = torch.from_numpy(queries).to(DEVICE)
    best = torch.full((len(query), k), torch.inf, device=DEVICE)
    index = torch.zeros((len(query), k), dtype=torch.long, device=DEVICE)
    for start in range(0, len(x_train), chunk):
        distance = torch.cdist(
            query,
            torch.from_numpy(x_train[start : start + chunk]).to(DEVICE),
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        values, rows = distance.topk(k, largest=False)
        merged = torch.cat([best, values], dim=1)
        best, order = merged.topk(k, largest=False)
        index = torch.cat([index, rows + start], dim=1).gather(1, order)
    neighbour_labels = labels[index.cpu().numpy()]
    return pd.DataFrame(
        {
            "nearest distance": best[:, 0].cpu().numpy(),
            "attack share": (neighbour_labels != "BENIGN").mean(axis=1),
            "top label": [pd.Series(row).mode()[0] for row in neighbour_labels],
        }
    )


def feature_medians(
    x: np.ndarray, names: list[str], groups: dict[str, np.ndarray], top: int = 8
) -> pd.DataFrame:
    """Raw medians of the features that separate the first two groups best.

    Separation is the gap between medians on the log1p scale, divided by the
    pooled interquartile range.
    """
    first, second = (np.log1p(x[rows]) for rows in list(groups.values())[:2])
    gap = np.abs(np.nanmedian(first, axis=0) - np.nanmedian(second, axis=0))
    spread = sum(np.nanpercentile(g, 75, axis=0) - np.nanpercentile(g, 25, axis=0) for g in (first, second))
    order = np.argsort(-gap / (spread + 0.1))[:top]
    table = {name: np.nanmedian(x[rows][:, order], axis=0) for name, rows in groups.items()}
    return pd.DataFrame(table, index=[names[i] for i in order])
