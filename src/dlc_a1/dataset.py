"""Build the audited, split and encoded dataset once and cache it on disk."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ARTIFACTS
from .data import ID_COLUMNS, LABEL, build_parquet, normalise_label, parse_timestamps
from .features import (
    FINGERPRINTS,
    constant_columns,
    duplicate_agreement,
    feature_decisions,
    to_model_matrix,
)
from .splits import TEST, TRAIN, VAL, make_split, overlap_report

CACHE = ARTIFACTS / "dataset"


@dataclass
class Dataset:
    """Flows after cleaning. Row i of ``x`` describes row i of ``meta``."""

    x: np.ndarray  # unscaled float32, NaN where a value was impossible
    meta: pd.DataFrame  # label, split, time and session keys
    features: list[str]  # names of the retained columns of ``x``
    extra: np.ndarray  # dropped host-fingerprint columns (ablation only)
    audit: dict  # counts measured on the raw files
    decisions: pd.DataFrame
    overlap: pd.DataFrame

    @property
    def y(self) -> np.ndarray:
        return (self.meta["Label"] != "BENIGN").to_numpy(dtype=np.int8)

    def rows(self, split: int) -> np.ndarray:
        return np.flatnonzero(self.meta["split"].to_numpy() == split)


def _load_clean() -> tuple[pd.DataFrame, dict]:
    """Drop blank and fully duplicated rows while counting what was found."""
    frames, rows_per_file, blank = [], {}, 0
    for path in build_parquet():
        frame = pd.read_parquet(path)
        rows_per_file[path.stem] = len(frame)
        empty = frame["Flow ID"].isna()
        blank += int(empty.sum())
        frame = frame[~empty].copy()
        # Only files with blank rows load counters as float64; unify before hashing.
        numeric = frame.select_dtypes("number").columns
        frame[numeric] = frame[numeric].astype(np.float64)
        frame["row_hash"] = pd.util.hash_pandas_object(frame.drop(columns="Capture"), index=False)
        measured = [c for c in numeric if c not in ID_COLUMNS]
        frame["feature_hash"] = pd.util.hash_pandas_object(frame[measured], index=False)
        frame["Timestamp"] = parse_timestamps(frame["Timestamp"])
        frame[numeric] = frame[numeric].astype(np.float32)
        frames.append(frame)
    flows = pd.concat(frames, ignore_index=True)
    del frames
    flows[LABEL] = normalise_label(flows[LABEL])
    numeric = [c for c in flows.select_dtypes(np.float32).columns if c not in ID_COLUMNS]
    feature_hash = flows["feature_hash"]
    is_attack = flows[LABEL] != "BENIGN"
    mixed = is_attack.groupby(feature_hash).agg(["mean", "size"])
    mixed = mixed[(mixed["mean"] > 0) & (mixed["mean"] < 1)]
    duplicated = flows["row_hash"].duplicated()
    audit = {
        "rows_per_file": rows_per_file,
        "raw_rows": sum(rows_per_file.values()),
        "raw_columns": 85,
        "blank_rows": blank,
        "labelled_rows": len(flows),
        "label_counts": flows[LABEL].value_counts().to_dict(),
        "nan": {c: int(n) for c in numeric if (n := flows[c].isna().sum())},
        "pos_inf": {c: int(n) for c in numeric if (n := np.isposinf(flows[c]).sum())},
        "neg_inf": {c: int(n) for c in numeric if (n := np.isneginf(flows[c]).sum())},
        "negative": {c: int(n) for c in numeric if (n := (flows[c] < 0).sum())},
        "constant": constant_columns(flows[numeric]).to_dict("records"),
        "duplicate_columns": duplicate_agreement(flows),
        "duplicate_records": int(duplicated.sum()),
        "duplicate_feature_vectors": int(feature_hash.duplicated().sum()),
        "ambiguous_vectors": len(mixed),
        "ambiguous_rows": int(mixed["size"].sum()),
    }
    return flows[~duplicated].reset_index(drop=True), audit


def build_dataset() -> Dataset:
    """Run the full data pipeline from the raw archive."""
    flows, audit = _load_clean()
    flows["minute"] = flows["Timestamp"].dt.floor("min")
    flows["date"] = flows["Timestamp"].dt.normalize()
    info, blocks = make_split(flows)
    overlap = overlap_report(flows, info)
    candidates = [c for c in flows.select_dtypes(np.float32).columns if c not in ID_COLUMNS]
    decisions = feature_decisions(candidates, constant_columns(flows.loc[info["split"] == TRAIN, candidates]))
    kept = decisions.query("decision == 'kept' and column != 'Protocol'")["column"].tolist()
    x = to_model_matrix(flows, kept)
    protocol = flows["Protocol"].to_numpy()
    flags = np.column_stack([protocol == 6, protocol == 17]).astype(np.float32)
    x = np.hstack([x, flags])
    model_hash = pd.util.hash_pandas_object(pd.DataFrame(x), index=False)
    by_vector = (flows[LABEL] != "BENIGN").groupby(model_hash).agg(["mean", "size"])
    mixed = by_vector[(by_vector["mean"] > 0) & (by_vector["mean"] < 1)]
    audit["ambiguous_model_vectors"] = len(mixed)
    audit["ambiguous_model_rows"] = int(mixed["size"].sum())
    meta = pd.DataFrame(
        {
            "Label": flows[LABEL].astype(str),
            "split": info["split"],
            "segment": info["segment"],
            "purge_reason": info["purge_reason"],
            "minute": flows["minute"],
            "day": flows["Timestamp"].dt.day_name(),
            "session": info["session"],
            "five_tuple": info["five_tuple"],
            "feature_hash": model_hash,  # of the model input, not of the raw record
            "Flow ID": flows["Flow ID"],
            "Source IP": flows["Source IP"],
            "Destination IP": flows["Destination IP"],
            "Destination Port": flows["Destination Port"].astype(np.int32),
        }
    )
    blocks.to_parquet(ARTIFACTS / "minute_blocks.parquet")
    return Dataset(
        x=x,
        meta=meta,
        features=[*kept, "Is TCP", "Is UDP"],
        extra=flows[list(FINGERPRINTS)].to_numpy(np.float32),
        audit=audit,
        decisions=decisions,
        overlap=overlap,
    )


def load_dataset() -> Dataset:
    """Return the cached dataset, building it on first use."""
    if not (CACHE / "audit.json").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        data = build_dataset()
        np.save(CACHE / "x.npy", data.x)
        np.save(CACHE / "extra.npy", data.extra)
        data.meta.to_parquet(CACHE / "meta.parquet")
        data.decisions.to_parquet(CACHE / "decisions.parquet")
        data.overlap.to_parquet(CACHE / "overlap.parquet")
        payload = {"features": data.features, "audit": data.audit}
        (CACHE / "audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload = json.loads((CACHE / "audit.json").read_text(encoding="utf-8"))
    return Dataset(
        x=np.load(CACHE / "x.npy", mmap_mode="r"),
        meta=pd.read_parquet(CACHE / "meta.parquet"),
        features=payload["features"],
        extra=np.load(CACHE / "extra.npy"),
        audit=payload["audit"],
        decisions=pd.read_parquet(CACHE / "decisions.parquet"),
        overlap=pd.read_parquet(CACHE / "overlap.parquet"),
    )


__all__ = ["TEST", "TRAIN", "VAL", "Dataset", "load_dataset"]
