import numpy as np
import pandas as pd
import pytest

from dlc_a1.splits import (
    PURGED,
    TEST,
    TRAIN,
    VAL,
    cut_segment,
    five_tuple_key,
    make_split,
    overlap_report,
    session_ids,
)


def make_meta(n_minutes: int = 120, per_minute: int = 20, seed: int = 0) -> pd.DataFrame:
    """One synthetic day with an attack campaign and heavy port reuse."""
    rng = np.random.default_rng(seed)
    n = n_minutes * per_minute
    minute = pd.Timestamp("2017-07-04 09:00") + pd.to_timedelta(
        np.repeat(np.arange(n_minutes), per_minute), "min"
    )
    offset = np.repeat(np.arange(n_minutes), per_minute)
    attack = (offset >= 30) & (offset < 50) & (rng.random(n) < 0.5)
    meta = pd.DataFrame(
        {
            "Source IP": np.where(attack, "172.16.0.1", "192.168.10.5"),
            "Source Port": rng.integers(50000, 50200, n).astype(float),
            "Destination IP": "192.168.10.50",
            "Destination Port": 80.0,
            "Protocol": 6.0,
            "Flow Duration": rng.integers(0, 90_000_000, n).astype(float),
            "Label": np.where(attack, "DoS Hulk", "BENIGN"),
            "minute": minute,
        }
    )
    meta["date"] = meta["minute"].dt.normalize()
    return meta


@pytest.fixture(scope="module")
def split():
    meta = make_meta()
    info, blocks = make_split(meta)
    return meta, info, blocks


def test_group_keys_never_overlap(split):
    meta, info, _ = split
    report = overlap_report(meta, info).loc[["minute block", "session id"]]
    assert (report[["train & val", "train & test", "val & test"]] == 0).all().all()


def test_segments_are_chronological(split):
    _, _, blocks = split
    for _, part in blocks.groupby(["date", "segment"]):
        assert part.sort_values("minute")["split"].is_monotonic_increasing


def test_campaign_is_present_in_every_split(split):
    meta, info, _ = split
    attacks = info.loc[meta["Label"] != "BENIGN", "split"]
    assert {TRAIN, VAL, TEST} <= set(attacks)


def test_no_open_flow_crosses_into_the_next_block(split):
    meta, info, blocks = split
    ends = blocks.groupby(["segment", "split"])["minute"].max() + pd.Timedelta(minutes=1)
    last = (blocks["segment"].max(), TEST)  # the day ends here, nothing follows
    for segment, part in ends.index.drop(last):
        rows = (info["split"] == part) & (info["segment"] == segment)
        finish = meta.loc[rows, "minute"] + pd.to_timedelta(meta.loc[rows, "Flow Duration"], unit="us")
        assert (finish < ends[segment, part]).all()


def test_purged_rows_have_a_reason(split):
    _, info, _ = split
    assert ((info["split"] == PURGED) == (info["purge_reason"] != "")).all()


@pytest.mark.parametrize("counts", [[5, 1, 1], [1, 100, 1], [100, 1, 1, 1], list(range(1, 40))])
def test_cut_segment_uses_all_splits_in_order(counts):
    result = cut_segment(np.array(counts))
    assert set(result) == {TRAIN, VAL, TEST}
    assert (np.diff(result) >= 0).all()


def test_five_tuple_is_direction_independent():
    forward = {
        "Source IP": "a",
        "Source Port": 1.0,
        "Destination IP": "b",
        "Destination Port": 2.0,
        "Protocol": 6.0,
    }
    backward = {
        "Source IP": "b",
        "Source Port": 2.0,
        "Destination IP": "a",
        "Destination Port": 1.0,
        "Protocol": 6.0,
    }
    key = five_tuple_key(pd.DataFrame([forward, backward]))
    assert key[0] == key[1]


def test_sessions_break_on_long_gaps_only():
    stamps = ["2017-07-04 09:00", "2017-07-04 09:01", "2017-07-04 09:04"]
    ids = session_ids(pd.Series([1, 1, 1]), pd.Series(pd.to_datetime(stamps)), pd.Series([1e6] * 3))
    assert ids[0] == ids[1] != ids[2]


def test_connection_cut_by_exporter_timeout_is_one_session():
    # Heartbleed pattern: one TCP connection exported as a record every two minutes.
    stamps = pd.Series(pd.date_range("2017-07-05 15:12", periods=10, freq="2min"))
    ids = session_ids(pd.Series([1] * 10), stamps, pd.Series([119.3e6] * 10))
    assert ids.nunique() == 1
