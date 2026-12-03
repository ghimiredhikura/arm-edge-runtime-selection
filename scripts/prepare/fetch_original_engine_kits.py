"""Fetch the vendor runtime kits pinned in the study's asset manifest."""

import argparse
import json
from pathlib import Path

from download_assets import fetch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    sources = json.loads((args.root / "assets/runtime-kits.json").read_text(encoding="utf-8"))
    for record in sources:
        path = args.root / ".env/original-engine-kits" / record["name"]
        fetch(record["url"], path, record["sha256"])
        print(f"{record['name']}: SHA-256 verified")
