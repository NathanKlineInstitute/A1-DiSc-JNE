#!/usr/bin/env python3
"""Validate frozen manifests against immutable DISC inputs without loading pickles."""
from __future__ import print_function

import argparse
import json
from collections import Counter
from pathlib import Path

from common import included_rows, read_manifest
from config import FIG2_CONDITIONS, FIG2_MANIFEST, FIG3_MANIFEST, FIG3_TRIALS


EXPECTED_DRIVE = {"Peak": 20.0, "Mid": 16.0, "Low": 8.0, "Off-best": 3.0}
EXPECTED_CONNSEED = {"Peak": 1, "Mid": 2, "Low": 3, "Off-best": 4}


def validate_file(row, field):
    path = Path(row[field])
    result = {"path": str(path), "exists": path.is_file()}
    if result["exists"]:
        stat = path.stat()
        result.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        recorded = row.get(field + "_size_bytes", "")
        if recorded:
            result["size_matches_manifest"] = stat.st_size == int(recorded)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig2-manifest", type=Path, default=FIG2_MANIFEST)
    parser.add_argument("--fig3-manifest", type=Path, default=FIG3_MANIFEST)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    fig2_all = read_manifest(args.fig2_manifest)
    fig2 = included_rows(args.fig2_manifest)
    fig3 = included_rows(args.fig3_manifest)
    kinds = Counter(row["row_type"] for row in fig2)
    conditions = Counter(row["condition"] for row in fig2 if row["row_type"] == "stimulated")

    checks = []
    for row in fig2:
        checks.append(validate_file(row, "simdata_path"))
        checks.append(validate_file(row, "simconfig_path"))
    for row in fig3:
        checks.append(validate_file(row, "simdata_path"))
        checks.append(validate_file(row, "lfp_reconstruction_path"))
        checks.append(validate_file(row, "mua_reconstruction_path"))

    problems = [item for item in checks if not item["exists"] or item.get("size_matches_manifest") is False]
    stimulated = [row for row in fig2 if row["row_type"] == "stimulated"]
    seed_identities = [(row["condition"], int(row["connseed"]), int(row["stimseed"]))
                       for row in stimulated]
    duplicate_seed_identities = sorted(identity for identity, count in Counter(seed_identities).items()
                                       if count != 1)
    mapping_problems = []
    for row in stimulated:
        condition = row["condition"]
        if float(row["drive_value"]) != EXPECTED_DRIVE[condition]:
            mapping_problems.append("%s drive=%s" % (row["attempt_id"], row["drive_value"]))
        if int(row["connseed"]) != EXPECTED_CONNSEED[condition]:
            mapping_problems.append("%s connseed=%s" % (row["attempt_id"], row["connseed"]))
    peak_fig2 = {(int(row["connseed"]), int(row["stimseed"])) for row in stimulated
                 if row["condition"] == "Peak"}
    peak_fig3 = {(int(row["connseed"]), int(row["stimseed"])) for row in fig3}
    structural = {
        "fig2_total_manifest_rows": len(fig2_all),
        "fig2_included_rows": len(fig2),
        "fig2_included_kinds": dict(kinds),
        "fig2_stimulated_conditions": dict(conditions),
        "fig3_included_trials": len(fig3),
        "duplicate_included_seed_identities": duplicate_seed_identities,
        "mapping_problems": mapping_problems,
        "figure3_matches_figure2_peak": peak_fig3 == peak_fig2,
    }
    expected_structure = (
        kinds == Counter({"stimulated": 100, "baseline": 4})
        and conditions == Counter({"Peak": 25, "Mid": 25, "Low": 25, "Off-best": 25})
        and len(fig3) == 25
        and tuple(sorted(conditions)) == tuple(sorted(FIG2_CONDITIONS))
        and tuple(int(row["trial"]) for row in fig3) == FIG3_TRIALS
        and not duplicate_seed_identities
        and not mapping_problems
        and peak_fig3 == peak_fig2
    )
    report = {"pass": expected_structure and not problems,
              "structure_pass": expected_structure,
              "structure": structural, "problems": problems}
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n")
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
