"""Feature audit, documented drop list and the train-only preprocessing."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

NEAR_CONSTANT_SHARE = 0.999
BLOCK_SIZE = 8  # columns processed together by the preprocessor

IDENTIFIERS = {
    "Flow ID": "Concatenated 5-tuple: identifies the session, not its behaviour.",
    "Source IP": "One attacker address (172.16.0.1) emits almost every attack.",
    "Source Port": "Ephemeral port; enumerates connections of an attack tool.",
    "Destination IP": "One victim (192.168.10.50) receives almost every attack.",
    "Destination Port": "Reveals the scenario (21 FTP-Patator, 22 SSH-Patator, 444 Heartbleed).",
    "Timestamp": "Attacks ran in fixed windows; used only to build the split.",
    "Capture": "File name equals the scenario name.",
}
FINGERPRINTS = {
    "Init_Win_bytes_forward": "Initial TCP window is set by the sender's OS/tool, not by the "
    "attack; best single predictor of the host inside BENIGN traffic.",
    "Init_Win_bytes_backward": "Same fingerprint for the responding host (one victim server).",
    "min_seg_size_forward": "Minimum TCP header size: depends on the sender's TCP options.",
    "Fwd Header Length": "Divided by the packet count it gives the mean TCP header size, "
    "the same fingerprint as min_seg_size_forward.",
    "Bwd Header Length": "Same for the responding host.",
}
DUPLICATES = {
    "Fwd Header Length.1": "Fwd Header Length",
    "Subflow Fwd Packets": "Total Fwd Packets",
    "Subflow Bwd Packets": "Total Backward Packets",
    "Subflow Fwd Bytes": "Total Length of Fwd Packets",
    "Subflow Bwd Bytes": "Total Length of Bwd Packets",
    "Avg Fwd Segment Size": "Fwd Packet Length Mean",
    "Avg Bwd Segment Size": "Bwd Packet Length Mean",
    "SYN Flag Count": "Fwd PSH Flags",
    "Packet Length Variance": "Packet Length Std",
}
# Scale with the time unit: multiplying time by s multiplies these by s.
TIME_FEATURES = [
    "Flow Duration",
    *[f"Flow IAT {s}" for s in ("Mean", "Std", "Max", "Min")],
    *[f"Fwd IAT {s}" for s in ("Total", "Mean", "Std", "Max", "Min")],
    *[f"Bwd IAT {s}" for s in ("Total", "Mean", "Std", "Max", "Min")],
    *[f"Active {s}" for s in ("Mean", "Std", "Max", "Min")],
    *[f"Idle {s}" for s in ("Mean", "Std", "Max", "Min")],
]
RATE_FEATURES = ["Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"]


def duplicate_agreement(frame: pd.DataFrame) -> dict[str, float]:
    """Share of flows on which a dropped column repeats its retained twin."""
    result = {}
    for dropped, twin in DUPLICATES.items():
        other = frame[twin] ** 2 if dropped == "Packet Length Variance" else frame[twin]
        result[dropped] = float(np.isclose(frame[dropped], other, rtol=1e-3, equal_nan=True).mean())
    return result


def constant_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Share of the most frequent value for (near-)constant numeric columns."""
    rows = []
    for name in frame.columns:
        counts = frame[name].value_counts(normalize=True, dropna=False)
        if counts.iloc[0] >= NEAR_CONSTANT_SHARE:
            kind = "constant" if len(counts) == 1 else "near-constant"
            rows.append({"feature": name, "kind": kind, "top share": counts.iloc[0], "unique": len(counts)})
    return pd.DataFrame(rows, columns=["feature", "kind", "top share", "unique"])


def feature_decisions(candidates: list[str], train_constants: pd.DataFrame) -> pd.DataFrame:
    """One row per raw column: kept or dropped, and why."""
    constants = train_constants.set_index("feature")
    rows = [(c, "dropped", "identifier", why) for c, why in IDENTIFIERS.items()]
    rows.append(("Protocol", "kept", "encoded", "Re-encoded as two indicators, Is TCP and Is UDP."))
    for name in candidates:
        if name in FINGERPRINTS:
            rows.append((name, "dropped", "host fingerprint", FINGERPRINTS[name]))
        elif name in constants.index:
            entry = constants.loc[name]
            why = f"Most frequent value covers {entry['top share']:.4%} of Train."
            rows.append((name, "dropped", entry["kind"], why))
        elif name in DUPLICATES:
            rows.append((name, "dropped", "duplicate", f"Same information as {DUPLICATES[name]}."))
        else:
            if name in TIME_FEATURES:
                why = "Timing of the flow; audited, stress-tested by time stretching."
            elif name in RATE_FEATURES:
                why = "Rate of the flow; NaN/Inf repaired, stress-tested."
            else:
                why = "Packet count, size or flag statistic of the flow itself."
            rows.append((name, "kept", "behavioural", why))
    return pd.DataFrame(rows, columns=["column", "decision", "category", "reason"])


def to_model_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Select features as float32; impossible values become NaN.

    No retained feature can be negative, so a negative value is an extraction
    error. The rule is stateless, hence identical for all splits.
    """
    matrix = frame[columns].to_numpy(dtype=np.float32, copy=True)
    matrix[~np.isfinite(matrix) | (matrix < 0)] = np.nan
    return matrix


def make_preprocessor(n_features: int) -> ColumnTransformer:
    """Median imputation, log1p and standardisation; fit it on Train only.

    Every column is treated independently. Working in blocks of columns gives
    the same numbers as one large pipeline at a fraction of the peak memory.
    """
    blocks = [slice(start, min(start + BLOCK_SIZE, n_features)) for start in range(0, n_features, BLOCK_SIZE)]
    steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, validate=False)),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer([(f"columns_{b.start}", steps, b) for b in blocks])
