"""Chronological, session-aware 70/15/15 split of the CIC-IDS2017 flows.

Two keys define independence:

* minute block - (capture day, minute). A minute is never shared by two splits.
* session id   - consecutive records of one bidirectional 5-tuple that belong to
  the same connection. CICFlowMeter often exports one connection as several
  records: trailing packets become a new record at once, and a connection
  longer than 120 s is cut into pieces. Both cases must stay together.
"""

import numpy as np
import pandas as pd

from .config import SPLIT_FRACTIONS

TRAIN, VAL, TEST, PURGED = 0, 1, 2, -1
SPLIT_NAMES = {TRAIN: "train", VAL: "val", TEST: "test", PURGED: "purged"}
SESSION_GAP_MINUTES = 1
# A record this long was closed by the 120 s exporter timeout; its continuation
# starts at most three minute stamps later (stamps are rounded down).
TIMEOUT_SECONDS, TIMEOUT_GAP_MINUTES = 115, 3
ONE_MINUTE = pd.Timedelta(minutes=1)


def five_tuple_key(meta: pd.DataFrame) -> pd.Series:
    """Direction-independent hash of (endpoint A, endpoint B, protocol)."""
    source = meta["Source IP"] + ":" + meta["Source Port"].astype("int64").astype(str)
    target = meta["Destination IP"] + ":" + meta["Destination Port"].astype("int64").astype(str)
    low, high = source.where(source < target, target), target.where(source < target, source)
    text = low + "|" + high + "|" + meta["Protocol"].astype("int64").astype(str)
    return pd.util.hash_pandas_object(text, index=False).set_axis(meta.index)


def session_ids(key: pd.Series, minute: pd.Series, duration_us: pd.Series) -> pd.Series:
    """Number the sessions of every 5-tuple.

    A record continues the session when it starts within SESSION_GAP_MINUTES of
    the previous one, or when the previous one was cut by the exporter timeout.
    A longer pause means that the ephemeral port was reused by a new connection.
    """
    frame = pd.DataFrame({"key": key, "minute": minute, "duration": duration_us})
    frame = frame.sort_values(["key", "minute"], kind="stable")
    gap = (frame["minute"] - frame["minute"].shift()).dt.total_seconds() / 60
    was_cut = frame["duration"].shift() >= TIMEOUT_SECONDS * 1e6
    continues = (gap <= SESSION_GAP_MINUTES) | (was_cut & (gap <= TIMEOUT_GAP_MINUTES))
    starts = frame["key"].ne(frame["key"].shift()) | ~continues
    return starts.cumsum().reindex(key.index)


def campaign_breakpoints(meta: pd.DataFrame) -> dict[pd.Timestamp, np.ndarray]:
    """Start and end minute (1st-99th percentile) of every attack campaign."""
    attacks = meta[meta["Label"] != "BENIGN"]
    if attacks.empty:
        return {}
    window = attacks.groupby(["date", "Label"], observed=True)["minute"].quantile([0.01, 0.99])
    result: dict[pd.Timestamp, np.ndarray] = {}
    for date, part in window.unstack().groupby(level="date"):
        edges = set(part[0.01].dt.floor("min")) | set(part[0.99].dt.floor("min") + ONE_MINUTE)
        result[date] = np.array(sorted(edges), dtype="datetime64[ns]")
    return result


def cut_segment(flows_per_minute: np.ndarray) -> np.ndarray:
    """Cut one contiguous run of minutes into train < val < test.

    Each minute is placed by the midpoint of its cumulative flow share. When the
    segment has at least three minutes, every split receives at least one.
    """
    counts = np.asarray(flows_per_minute, dtype=float)
    midpoint = (counts.cumsum() - counts / 2) / counts.sum()
    train_end, val_end = SPLIT_FRACTIONS[0], SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1]
    n = len(counts)
    first_val = int((midpoint < train_end).sum())
    first_test = int((midpoint < val_end).sum())
    if n >= 3:
        first_val = min(max(first_val, 1), n - 2)
        first_test = min(max(first_test, first_val + 1), n - 1)
    positions = np.arange(n)
    return np.where(positions < first_val, TRAIN, np.where(positions < first_test, VAL, TEST))


def assign_minutes(meta: pd.DataFrame) -> pd.DataFrame:
    """Map every (date, minute) block to a segment and a split."""
    breakpoints = campaign_breakpoints(meta)
    blocks = []
    for date, counts in meta.groupby("date")["minute"]:
        per_minute = counts.value_counts().sort_index()
        edges = breakpoints.get(date, np.array([], dtype="datetime64[ns]"))
        stamps = per_minute.index.to_numpy().astype("datetime64[ns]")
        segment = np.searchsorted(edges, stamps, side="right")
        table = pd.DataFrame(
            {"date": date, "minute": per_minute.index, "segment": segment, "flows": per_minute.values}
        )
        table["split"] = np.concatenate(
            [cut_segment(part["flows"].to_numpy()) for _, part in table.groupby("segment")]
        )
        blocks.append(table)
    return pd.concat(blocks, ignore_index=True)


def make_split(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-flow split info and the minute-block table.

    A session found in several splits keeps only the part in the first of
    Train, Validation, Test; the rest is purged. Flows that are still open when
    the next block begins (Train to Validation, Validation to Test, Test to the
    Train block of the next segment) are purged as well.
    """
    blocks = assign_minutes(meta)
    lookup = blocks.set_index("minute")[["split", "segment"]]
    info = pd.DataFrame(index=meta.index)
    info["split"] = meta["minute"].map(lookup["split"]).astype("int8")
    info["segment"] = meta["minute"].map(lookup["segment"]).astype("int8")
    info["five_tuple"] = five_tuple_key(meta)
    info["session"] = session_ids(info["five_tuple"], meta["minute"], meta["Flow Duration"])

    first = info.groupby("session")["split"].transform("min")
    crosses = info["split"].ne(first)

    # End of the last minute block of the same split inside the same segment.
    block_end = blocks.groupby(["date", "segment", "split"])["minute"].max() + ONE_MINUTE
    keys = pd.MultiIndex.from_arrays([meta["date"], info["segment"], info["split"]])
    boundary = pd.Series(block_end.reindex(keys).to_numpy(), index=meta.index)
    duration = pd.to_timedelta(meta["Flow Duration"].clip(lower=0), unit="us")
    last_segment = blocks.groupby("date")["segment"].max()
    nothing_follows = info["split"].eq(TEST) & info["segment"].eq(meta["date"].map(last_segment))
    straddles = (meta["minute"] + duration >= boundary) & ~nothing_follows

    info["purge_reason"] = np.select(
        [crosses, straddles], ["session crosses boundary", "open at boundary"], default=""
    )
    info.loc[crosses | straddles, "split"] = PURGED
    return info, blocks


def overlap_report(meta: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    """Count keys present in each pair of splits (must be zero for group keys)."""
    keys = {
        "minute block": meta["minute"],
        "session id": info["session"],
        "raw 5-tuple (informative)": info["five_tuple"],
    }
    rows = []
    for name, key in keys.items():
        members = {s: set(key[info["split"] == s].unique()) for s in (TRAIN, VAL, TEST)}
        rows.append(
            {
                "key": name,
                "train keys": len(members[TRAIN]),
                "val keys": len(members[VAL]),
                "test keys": len(members[TEST]),
                "train & val": len(members[TRAIN] & members[VAL]),
                "train & test": len(members[TRAIN] & members[TEST]),
                "val & test": len(members[VAL] & members[TEST]),
            }
        )
    return pd.DataFrame(rows).set_index("key")
