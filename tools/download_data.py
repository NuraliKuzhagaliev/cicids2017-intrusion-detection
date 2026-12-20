"""Download GeneratedLabelledFlows.zip (284 MB) and verify its SHA-256."""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dlc_a1.config import RAW_ZIP, ZIP_URL
from dlc_a1.data import verify_archive


def main() -> None:
    if not RAW_ZIP.exists():
        RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
        partial = RAW_ZIP.with_suffix(".part")
        print(f"downloading {ZIP_URL}")
        urllib.request.urlretrieve(ZIP_URL, partial)
        partial.rename(RAW_ZIP)
    print("SHA-256 verified:", verify_archive())


if __name__ == "__main__":
    main()
