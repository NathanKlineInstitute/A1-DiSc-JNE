"""Shared manifest validation and numerical comparison helpers."""
from __future__ import print_function

import csv
import hashlib
import json
import math
import platform
from pathlib import Path


def read_manifest(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def included_rows(path):
    return [row for row in read_manifest(path) if row["included"] == "yes"]


def sem(values):
    values = [float(value) for value in values]
    if len(values) < 2:
        return float("nan")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_sha256(path):
    """Hash an immutable file identity tuple without reading a multi-GB payload."""
    path = Path(path)
    stat = path.stat()
    identity = "%s|%d|%d" % (path, stat.st_size, stat.st_mtime_ns)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest(), stat


def software_versions():
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for module_name in ("numpy", "scipy", "matplotlib"):
        try:
            module = __import__(module_name)
            versions[module_name] = module.__version__
        except Exception as exc:
            versions[module_name] = "unavailable: %s" % exc
    return versions


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def compare_numeric_csv(actual_path, expected_path, key_columns, atol=1e-8, rtol=1e-8):
    """Compare matching numeric CSV cells; return a machine-readable result."""
    actual = read_manifest(actual_path)
    expected = read_manifest(expected_path)
    key_columns = tuple(key_columns)

    def index(rows):
        return {tuple(row[column] for column in key_columns): row for row in rows}

    actual_index = index(actual)
    expected_index = index(expected)
    missing = sorted(set(expected_index) - set(actual_index))
    extra = sorted(set(actual_index) - set(expected_index))
    mismatches = []
    maximum_absolute_error = 0.0

    for key in sorted(set(actual_index) & set(expected_index)):
        arow = actual_index[key]
        erow = expected_index[key]
        for column in erow:
            if column in key_columns or column not in arow:
                continue
            try:
                aval = float(arow[column])
                eval_ = float(erow[column])
            except (TypeError, ValueError):
                if arow[column] != erow[column]:
                    mismatches.append({"key": key, "column": column,
                                       "actual": arow[column], "expected": erow[column]})
                continue
            error = abs(aval - eval_)
            maximum_absolute_error = max(maximum_absolute_error, error)
            if not math.isclose(aval, eval_, abs_tol=atol, rel_tol=rtol):
                mismatches.append({"key": key, "column": column,
                                   "actual": aval, "expected": eval_,
                                   "absolute_error": error})

    return {
        "match": not missing and not extra and not mismatches,
        "missing_keys": missing,
        "extra_keys": extra,
        "mismatches": mismatches,
        "maximum_absolute_error": maximum_absolute_error,
        "atol": atol,
        "rtol": rtol,
    }
