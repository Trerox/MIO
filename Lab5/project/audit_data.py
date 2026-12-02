"""Standalone audit script verifying Lab 5 dataset integrity against manifest.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data import verify_data_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify dataset files against data/manifest.json.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    report = verify_data_manifest(args.data_dir)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
