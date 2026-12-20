"""Metrics, validation threshold selection and latency measurement."""

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

from .config import MAX_VAL_FPR


def threshold_sweep(y: np.ndarray, score: np.ndarray, points: int = 2000) -> pd.DataFrame:
    """Recall, FPR, precision and F1 for thresholds taken from score quantiles."""
    score = np.asarray(score, dtype=np.float64)  # thresholds are compared in float64
    grid = np.unique(
        np.concatenate(
            [
                np.quantile(score, np.linspace(0, 1, points)),
                np.quantile(score[y == 0], 1 - np.geomspace(1e-5, 0.5, points)),
            ]
        )
    )
    positives, negatives = np.sort(score[y == 1]), np.sort(score[y == 0])
    tp = len(positives) - np.searchsorted(positives, grid, side="left")
    fp = len(negatives) - np.searchsorted(negatives, grid, side="left")
    recall = tp / len(positives)
    precision = np.divide(tp, tp + fp, out=np.ones(len(grid)), where=(tp + fp) > 0)
    f1 = np.divide(
        2 * precision * recall, precision + recall, out=np.zeros(len(grid)), where=(precision + recall) > 0
    )
    return pd.DataFrame(
        {"threshold": grid, "recall": recall, "fpr": fp / len(negatives), "precision": precision, "f1": f1}
    )


def select_threshold(y: np.ndarray, score: np.ndarray, max_fpr: float = MAX_VAL_FPR) -> float:
    """Highest-F1 threshold among those whose validation FPR is within budget."""
    sweep = threshold_sweep(y, score)
    allowed = sweep[sweep["fpr"] <= max_fpr]
    if allowed.empty:
        raise ValueError(f"no threshold keeps the FPR within {max_fpr}")
    return float(allowed.loc[allowed["f1"].idxmax(), "threshold"])


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    """Threshold-free and threshold-dependent metrics for the attack class."""
    score = np.asarray(score, dtype=np.float64)
    pred = (score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "PR-AUC": float(average_precision_score(y, score)) if both else float("nan"),
        "ROC-AUC": float(roc_auc_score(y, score)) if both else float("nan"),
        "Precision": float(tp / max(tp + fp, 1)),
        "Recall": float(tp / max(tp + fn, 1)),
        "Macro F1": float(f1_score(y, pred, average="macro")),
        "Weighted F1": float(f1_score(y, pred, average="weighted")),
        "FPR": float(fp / max(fp + tn, 1)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "threshold": float(threshold),
    }


def recall_by_class(labels: pd.Series, score: np.ndarray, threshold: float) -> pd.Series:
    """Share of flows flagged as attack per original label (FPR for BENIGN)."""
    flagged = pd.Series(score >= threshold, index=labels.index)
    return flagged.groupby(labels.astype(str)).mean()


def latency_ms_per_1000(predict: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> dict[str, float]:
    """Median latency of a 1,000-flow call, and of a bulk call per 1,000 flows."""
    batch, bulk = x[:1000], x[:200_000]
    predict(batch)  # warm-up

    def median_ms(data: np.ndarray, repeats: int) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            predict(data)
            times.append(time.perf_counter() - start)
        return float(np.median(times) * 1e3)

    return {
        "batch_1000": median_ms(batch, 100),
        "bulk": median_ms(bulk, 5) / (len(bulk) / 1000),
    }
