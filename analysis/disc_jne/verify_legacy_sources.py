#!/usr/bin/env python3
"""Verify preserved legacy snapshots against read-only original paths."""
import argparse
import csv
from pathlib import Path

from common import sha256_file, write_json
from config import HERE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=HERE / "legacy_file_inventory.csv")
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    with args.inventory.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    repo_root = HERE.parents[1]
    results = []
    for row in rows:
        original = Path(row["original_absolute_path"])
        preserved = repo_root / row["repository_path"]
        item = {"original": str(original), "preserved": str(preserved),
                "expected_sha256": row["sha256"], "original_exists": original.is_file(),
                "preserved_exists": preserved.is_file()}
        if item["original_exists"]:
            item["original_sha256"] = sha256_file(original)
        if item["preserved_exists"]:
            item["preserved_sha256"] = sha256_file(preserved)
        item["match"] = (item.get("original_sha256") == row["sha256"] ==
                         item.get("preserved_sha256"))
        results.append(item)
    report = {"pass": all(item["match"] for item in results),
              "files_checked": len(results),
              "failures": [item for item in results if not item["match"]]}
    write_json(args.json_out, report)
    print(args.json_out.read_text())
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
