"""Load the original CIC-IDS2017 labelled flows and normalise their schema."""

import hashlib
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .config import PARQUET_DIR, RAW_ZIP, ZIP_SHA256, ZIP_URL

ID_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp",
]
LABEL = "Label"


def verify_archive(path: Path = RAW_ZIP) -> str:
    """Return the SHA-256 of the archive, raising if it is absent or altered."""
    if not path.exists():
        raise FileNotFoundError(f"Place the dataset at {path} (source: {ZIP_URL})")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    if digest.hexdigest() != ZIP_SHA256:
        raise ValueError(f"Unexpected SHA-256 for {path}: {digest.hexdigest()}")
    return digest.hexdigest()


def parse_timestamps(raw: pd.Series) -> pd.Series:
    """Parse day-first timestamps and repair the missing AM/PM marker.

    The capture ran 09:00-17:00 local time but the CSVs store a 12-hour clock
    without a marker, so hours 1-7 are afternoon hours.
    """
    text = raw.str.strip()
    with_seconds = text.str.count(":") == 2
    parsed = pd.to_datetime(text.where(with_seconds, text + ":00"), format="%d/%m/%Y %H:%M:%S")
    return parsed.where(parsed.dt.hour >= 8, parsed + pd.Timedelta(hours=12))


def normalise_label(raw: pd.Series) -> pd.Series:
    """Strip labels and replace the mangled dash of the web-attack names."""
    return (
        raw.str.strip().str.replace(r"^Web Attack\s*\W+\s*", "Web Attack - ", regex=True).astype("category")
    )


def _target_path(member: str) -> Path:
    return PARQUET_DIR / f"{Path(member).name.replace('.pcap_ISCX.csv', '')}.parquet"


def _convert_member(member: str) -> Path:
    """Convert one CSV of the archive to parquet; values are left untouched."""
    target = _target_path(member)
    if target.exists():
        return target
    with zipfile.ZipFile(RAW_ZIP) as archive, archive.open(member) as handle:
        # pandas renames the second "Fwd Header Length" to "Fwd Header Length.1"
        frame = pd.read_csv(handle, encoding="cp1252", skipinitialspace=True, low_memory=False)
    frame.columns = frame.columns.str.strip()
    frame["Capture"] = target.stem
    frame.to_parquet(target, index=False)
    return target


def build_parquet(workers: int = 4) -> list[Path]:
    """Convert all CSV members in parallel (skips files that already exist)."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAW_ZIP) as archive:
        members = [m for m in archive.namelist() if m.endswith(".csv")]
    targets = [_target_path(m) for m in members]
    if all(path.exists() for path in targets):
        return sorted(targets)  # avoids spawning workers (and a __main__ guard)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return sorted(pool.map(_convert_member, members))


def load_raw() -> pd.DataFrame:
    """Concatenate the captures without dropping any row."""
    frames = [pd.read_parquet(path) for path in build_parquet()]
    return pd.concat(frames, ignore_index=True)
