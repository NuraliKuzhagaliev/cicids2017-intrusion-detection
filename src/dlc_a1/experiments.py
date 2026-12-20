"""Experiment stages. Each stage writes one JSON file and is reused afterwards.

Run one stage with ``python -m dlc_a1.experiments <stage>`` or everything, in
order, with ``python -m dlc_a1.experiments all``.
"""

import argparse
import itertools
import json
import os
import platform
import shutil
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .config import ARTIFACTS, ROOT, SEEDS
from .dataset import CACHE, TEST, TRAIN, VAL, Dataset, load_dataset
from .evaluate import evaluate, latency_ms_per_1000, recall_by_class, select_threshold
from .features import FINGERPRINTS, RATE_FEATURES, TIME_FEATURES, make_preprocessor
from .leakage import single_feature_audit
from .mlp import DEVICE, MLPConfig, count_parameters, predict_proba, train_mlp

RESULTS = ROOT / "reports" / "results"
MODELS = ARTIFACTS / "models"
THREADS = min(8, os.cpu_count() or 1)
TUNING_SEED = 7
NAMES = {"lr": "Logistic Regression", "hgb": "HistGradientBoosting", "mlp": "Residual MLP"}
HELD_OUT_DAYS = ("Tuesday", "Wednesday", "Thursday", "Friday")
STRETCH_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
EXPORTER_IDLE_US, EXPORTER_TIMEOUT_US = 5e6, 120e6  # CICFlowMeter defaults

# "C" is the parameter named in the assignment; scikit-learn 1.10 renames it.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


@dataclass
class Fitted:
    """A trained classifier with a uniform probability interface."""

    predict: Callable[[np.ndarray], np.ndarray]
    seconds: float
    model: object
    history: dict | None = None


@dataclass
class Arrays:
    """Standardised Train/Validation arrays and the fitted preprocessor."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    transform: Callable[[np.ndarray], np.ndarray]


def make_arrays(x: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray) -> Arrays:
    """Fit imputer and scaler on the Train rows only, then transform."""
    preprocessor = make_preprocessor(x.shape[1]).fit(x[train])

    def transform(rows: np.ndarray) -> np.ndarray:
        return preprocessor.transform(rows).astype(np.float32)

    return Arrays(transform(x[train]), y[train], transform(x[val]), y[val], transform)


def lr_proba(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    """Float64 probabilities; float32 would round confident scores to exactly 1."""
    return expit(model.decision_function(x).astype(np.float64))


def fit_lr(data: Arrays, params: dict, seed: int = 0) -> Fitted:
    start = time.perf_counter()
    model = LogisticRegression(max_iter=1000, random_state=seed, **params)
    model.fit(data.x_train, data.y_train)
    seconds = time.perf_counter() - start
    return Fitted(lambda x: lr_proba(model, x), seconds, model)


def fit_hgb(data: Arrays, params: dict, seed: int = 0) -> Fitted:
    # Built-in early stopping would hold out random Train rows, so it stays off.
    start = time.perf_counter()
    model = HistGradientBoostingClassifier(
        max_iter=200, early_stopping=False, class_weight="balanced", random_state=seed, **params
    )
    model.fit(data.x_train, data.y_train)
    seconds = time.perf_counter() - start
    return Fitted(lambda x: model.predict_proba(x)[:, 1], seconds, model)


def fit_mlp(data: Arrays, params: dict, seed: int) -> Fitted:
    model, history = train_mlp(data.x_train, data.y_train, data.x_val, data.y_val, MLPConfig(**params), seed)
    return Fitted(lambda x: predict_proba(model, x), history["train_seconds"], model, history)


FITTERS = {"lr": fit_lr, "hgb": fit_hgb, "mlp": fit_mlp}


def model_seeds(name: str) -> tuple[int, ...]:
    """Logistic Regression (lbfgs) is deterministic, so one run is enough."""
    return SEEDS[:1] if name == "lr" else SEEDS


def main_arrays(data: Dataset) -> Arrays:
    return make_arrays(data.x, data.y, data.rows(TRAIN), data.rows(VAL))


def feature_audit() -> dict:
    """Single-feature shortcut audit, including the dropped fingerprints."""
    data = load_dataset()
    names = [*data.features, *FINGERPRINTS]
    x = np.hstack([data.x, data.extra])
    table = single_feature_audit(x, names, data.meta, data.rows(TRAIN))
    return {"chance": table.attrs["chance"], "rows": table.to_dict("records")}


# --------------------------------------------------------------------- tuning
def _tune(name: str, grid: list[dict]) -> dict:
    arrays = main_arrays(load_dataset())
    trials = []
    for params in grid:
        fitted = FITTERS[name](arrays, params, TUNING_SEED)
        score = fitted.predict(arrays.x_val)
        metrics = evaluate(arrays.y_val, score, select_threshold(arrays.y_val, score))
        trial = {"params": params, "train_seconds": fitted.seconds, **metrics}
        if fitted.history:
            trial["best_epoch"] = fitted.history["best_epoch"]
        trials.append(trial)
        print(name, params, f"val PR-AUC={metrics['PR-AUC']:.5f} {fitted.seconds:.1f}s", flush=True)
    best = max(trials, key=lambda trial: trial["PR-AUC"])
    return {"best": best["params"], "trials": trials}


def tune_lr() -> dict:
    grid = itertools.product((0.1, 1.0, 10.0, 100.0), (None, "balanced"))
    return _tune("lr", [{"C": c, "class_weight": w} for c, w in grid])


def tune_hgb() -> dict:
    grid = itertools.product((3, 6, None), (0.05, 0.1, 0.2), (20, 500))
    return _tune(
        "hgb",
        [{"max_depth": d, "learning_rate": r, "min_samples_leaf": m} for d, r, m in grid],
    )


def tune_mlp() -> dict:
    grid = itertools.product(("weighted_bce", "focal"), (1e-3, 3e-3, 1e-2), (1e-4, 1e-2))
    return _tune("mlp", [{"loss": k, "lr": r, "weight_decay": w} for k, r, w in grid])


def best_params(name: str) -> dict:
    return stage(f"tune_{name}")["best"]


# ------------------------------------------------------------------ main table
def hardware() -> dict:
    return {
        "cpu": platform.processor(),
        "cpu_threads_used": THREADS,
        "RAM (GB)": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def _cpu_epoch_seconds(arrays: Arrays, params: dict) -> float:
    """Wall-clock of one MLP training epoch on the CPU used by the baselines."""
    config = MLPConfig(**{**params, "max_epochs": 1})
    _, history = train_mlp(
        arrays.x_train,
        arrays.y_train,
        arrays.x_val[:1000],
        arrays.y_val[:1000],
        config,
        0,
        device=torch.device("cpu"),
    )
    return history["train_seconds"]


def final() -> dict:
    """Train every model on Train, lock thresholds on Validation, score Test."""
    data = load_dataset()
    arrays = main_arrays(data)
    test = data.rows(TEST)
    x_test, y_test = arrays.transform(data.x[test]), data.y[test]
    labels = data.meta["Label"].iloc[test]
    MODELS.mkdir(parents=True, exist_ok=True)
    runs, histories = [], []
    for name in NAMES:
        for seed in model_seeds(name):
            fitted = FITTERS[name](arrays, best_params(name), seed)
            val_score, test_score = fitted.predict(arrays.x_val), fitted.predict(x_test)
            threshold = select_threshold(arrays.y_val, val_score)
            run = {"model": name, "seed": seed, "train_seconds": fitted.seconds}
            if name == "mlp":
                histories.append(fitted.history)
                run["parameters"] = count_parameters(fitted.model)
                run["gpu_latency"] = latency_ms_per_1000(fitted.predict, x_test)
                fitted.model.cpu()  # same hardware as the baselines
                torch.save(fitted.model.state_dict(), MODELS / f"mlp_{seed}.pt")
            else:
                joblib.dump(fitted.model, MODELS / f"{name}_{seed}.joblib")
            run["cpu_latency"] = latency_ms_per_1000(fitted.predict, x_test)
            run["val"] = evaluate(arrays.y_val, val_score, threshold)
            run["test"] = evaluate(y_test, test_score, threshold)
            run["test_at_0.5"] = evaluate(y_test, test_score, 0.5)
            run["recall_by_class"] = recall_by_class(labels, test_score, threshold).to_dict()
            runs.append(run)
            np.save(MODELS / f"val_{name}_{seed}.npy", val_score)
            np.save(MODELS / f"test_{name}_{seed}.npy", test_score)
            print(name, seed, {k: round(v, 4) for k, v in run["test"].items()}, flush=True)
    return {
        "hardware": hardware(),
        "runs": runs,
        "histories": histories,
        "mlp_cpu_seconds_per_epoch": _cpu_epoch_seconds(arrays, best_params("mlp")),
    }


# ------------------------------------------------------------------- ablations
def mlp_ablation() -> dict:
    """Validation PR-AUC without the skip connection and without cosine decay."""
    arrays = main_arrays(load_dataset())
    base = best_params("mlp")
    variants = {
        "residual + cosine (chosen)": {},
        "no residual": {"residual": False},
        "constant learning rate": {"cosine": False},
    }
    rows = []
    for (name, change), seed in itertools.product(variants.items(), SEEDS):
        fitted = fit_mlp(arrays, {**base, **change}, seed)
        rows.append(
            {
                "variant": name,
                "seed": seed,
                "val_pr_auc": fitted.history["val_pr_auc"],
                "best_epoch": fitted.history["best_epoch"],
            }
        )
        print(rows[-1], flush=True)
    return {"rows": rows}


def false_positive_sources(meta: pd.DataFrame, flagged: np.ndarray, top: int = 5) -> dict[str, int]:
    """Source addresses behind most false alarms (analysis only)."""
    alarms = meta[flagged & (meta["Label"] == "BENIGN").to_numpy()]
    return {str(k): int(v) for k, v in alarms["Source IP"].value_counts().head(top).items()}


def _protocol(
    x: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray, test: np.ndarray, meta: pd.DataFrame
) -> list[dict]:
    """Retrain all models with the tuned settings on another set of rows."""
    arrays = make_arrays(x, y, train, val)
    x_test = arrays.transform(x[test])
    rows = []
    for name in NAMES:
        for seed in model_seeds(name):
            fitted = FITTERS[name](arrays, best_params(name), seed)
            val_score, score = fitted.predict(arrays.x_val), fitted.predict(x_test)
            threshold = select_threshold(arrays.y_val, val_score)
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "val": evaluate(arrays.y_val, val_score, threshold),
                    "test": evaluate(y[test], score, threshold),
                    "recall_by_class": recall_by_class(meta["Label"].iloc[test], score, threshold).to_dict(),
                    "false_positive_sources": false_positive_sources(meta.iloc[test], score >= threshold),
                }
            )
            print(name, seed, {k: round(v, 4) for k, v in rows[-1]["test"].items()}, flush=True)
    return rows


def with_fingerprints() -> dict:
    """Ablation: what the dropped host-fingerprint columns would add."""
    data = load_dataset()
    # -1 means "no TCP window seen"; shift by one so that log1p is defined.
    extra = np.clip(data.extra, -1, None) + 1
    x = np.hstack([data.x, extra])
    rows = [data.rows(s) for s in (TRAIN, VAL, TEST)]
    return {"runs": _protocol(x, data.y, *rows, data.meta)}


def random_split() -> dict:
    """Counter-example: the usual shuffled 70/15/15 split of the same flows."""
    data = load_dataset()
    order = np.random.default_rng(0).permutation(len(data.x))
    train, val, test = np.split(order, [int(0.70 * len(order)), int(0.85 * len(order))])
    return {"runs": _protocol(data.x, data.y, np.sort(train), np.sort(val), np.sort(test), data.meta)}


def held_out_day(day: str) -> dict:
    """Remove one day from Train and Validation, then test on that whole day."""
    data = load_dataset()
    is_day = (data.meta["day"] == day).to_numpy()
    train, val = data.rows(TRAIN), data.rows(VAL)
    train, val = train[~is_day[train]], val[~is_day[val]]
    return {"runs": _protocol(data.x, data.y, train, val, np.flatnonzero(is_day), data.meta)}


# ---------------------------------------------------------------- stress tests
def stretch_time(x: np.ndarray, features: list[str], factor: float) -> np.ndarray:
    """Slow a flow down by ``factor``: times grow, rates shrink, sizes stay."""
    out = x.copy()
    out[:, [features.index(c) for c in TIME_FEATURES]] *= factor
    out[:, [features.index(c) for c in RATE_FEATURES]] /= factor
    return out


def consistent_under_stretch(x: np.ndarray, features: list[str], largest: float) -> np.ndarray:
    """Flows whose record keeps its structure for every factor up to ``largest``.

    CICFlowMeter starts an idle period after 5 s of silence and closes a flow
    after 120 s. Flows that could cross either limit would be exported in a
    different shape, so scaling their features would create impossible inputs.
    """
    gap, duration = (x[:, features.index(c)] for c in ("Flow IAT Max", "Flow Duration"))
    return (gap * largest < EXPORTER_IDLE_US) & (duration * largest < EXPORTER_TIMEOUT_US)


def load_predictors(n_features: int) -> dict[tuple[str, int], Callable[[np.ndarray], np.ndarray]]:
    """Reload the models saved by the ``final`` stage."""
    from .mlp import FlowMLP

    result = {}
    for name in NAMES:
        for seed in model_seeds(name):
            if name == "mlp":
                model = FlowMLP(n_features, MLPConfig(**best_params("mlp")))
                model.load_state_dict(torch.load(MODELS / f"mlp_{seed}.pt", weights_only=True))
                model.to(DEVICE)
                result[name, seed] = lambda x, m=model: predict_proba(m, x)
            else:
                model = joblib.load(MODELS / f"{name}_{seed}.joblib")
                if name == "lr":
                    result[name, seed] = lambda x, m=model: lr_proba(m, x)
                else:
                    result[name, seed] = lambda x, m=model: m.predict_proba(x)[:, 1]
    return result


def stress() -> dict:
    """Shifted slices of Test, scored by the models of the ``final`` stage."""
    main = {(r["model"], r["seed"]): r["test"]["threshold"] for r in stage("final")["runs"]}
    data = load_dataset()
    train, test = data.rows(TRAIN), data.rows(TEST)
    transform = make_arrays(data.x, data.y, train, data.rows(VAL)).transform
    x, y = data.x[test], data.y[test]
    rate = data.features.index("Flow Packets/s")
    high_rate = np.nanquantile(data.x[train, rate], 0.90)
    train_vectors = data.meta["feature_hash"].iloc[train].unique()
    train_tuples = data.meta["five_tuple"].iloc[train].unique()
    slices = {
        "full test": np.ones(len(test), bool),
        # A missing rate means zero duration, i.e. an infinite rate.
        "high packet rate (above Train P90)": (x[:, rate] > high_rate) | np.isnan(x[:, rate]),
        "feature vector unseen in Train": ~data.meta["feature_hash"]
        .iloc[test]
        .isin(train_vectors)
        .to_numpy(),
        "5-tuple unseen in Train": ~data.meta["five_tuple"].iloc[test].isin(train_tuples).to_numpy(),
    }
    predictors = load_predictors(len(data.features))
    rows, stretched = [], []
    base = transform(x)
    for (name, seed), predict in predictors.items():
        score = predict(base)
        for label, mask in slices.items():
            rows.append(
                {
                    "slice": label,
                    "model": name,
                    "seed": seed,
                    "flows": int(mask.sum()),
                    "attacks": int(y[mask].sum()),
                    **evaluate(y[mask], score[mask], main[name, seed]),
                }
            )
    stretchable = consistent_under_stretch(x, data.features, max(STRETCH_FACTORS))
    attacks = np.flatnonzero((y == 1) & stretchable)
    rows_used = np.concatenate([np.flatnonzero(y == 0), attacks])
    for factor in STRETCH_FACTORS:
        # The attacker changes the pace; benign flows stay as they are.
        shifted = x[rows_used]
        shifted[-len(attacks) :] = stretch_time(x[attacks], data.features, factor)
        z = transform(shifted)
        for (name, seed), predict in predictors.items():
            metrics = evaluate(y[rows_used], predict(z), main[name, seed])
            stretched.append({"factor": factor, "model": name, "seed": seed, **metrics})
    classes = data.meta["Label"].iloc[test[attacks]].value_counts().to_dict()
    return {
        "high_rate_threshold": float(high_rate),
        "slices": rows,
        "stretched_classes": classes,
        "time_stretch": stretched,
    }


STAGES: dict[str, Callable[[], dict]] = {
    "feature_audit": feature_audit,
    "tune_lr": tune_lr,
    "tune_hgb": tune_hgb,
    "tune_mlp": tune_mlp,
    "final": final,
    "mlp_ablation": mlp_ablation,
    "with_fingerprints": with_fingerprints,
    "random_split": random_split,
    **{f"held_out_{day.lower()}": (lambda d=day: held_out_day(d)) for day in HELD_OUT_DAYS},
    "stress": stress,
}


def stage(name: str, force: bool = False) -> dict:
    """Return the stored result of a stage, computing it when it is missing."""
    path = RESULTS / f"{name}.json"
    if force or not path.exists():
        RESULTS.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(THREADS)
        with threadpool_limits(THREADS):
            result = STAGES[name]()
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--force", action="store_true", help="recompute existing results")
    args = parser.parse_args()
    if args.stage == "all" and args.force:
        shutil.rmtree(CACHE, ignore_errors=True)  # rebuild the dataset as well
    for name in STAGES if args.stage == "all" else [args.stage]:
        print(f"== {name}", flush=True)
        stage(name, force=args.force)


if __name__ == "__main__":
    main()
