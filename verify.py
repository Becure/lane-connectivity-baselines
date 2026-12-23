"""Compare all published aggregate tables to a local run, ignoring newline style."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ("summary", "by_fold", "thresholds", "area", "comparison", "complete_only", "direction", "direction_folds")


def rows(folder, name):
    with (ROOT / folder / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def equal(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-6)
    except ValueError:
        return False


def verify():
    for name in TABLES:
        ref, new = rows("reference", name), rows("results", name)
        if len(ref) != len(new) or ref[0] != new[0]:
            raise ValueError(f"{name}: row count or columns changed")
        for idx, (expected, actual) in enumerate(zip(ref, new), start=1):
            if len(expected) != len(actual):
                raise ValueError(f"{name}: column count differs at row {idx}")
            for key, a, b in zip(ref[0], expected, actual):
                if not equal(a, b):
                    raise ValueError(f"{name}, row {idx}, {key}: expected {a}, found {b}")
        print(f"PASS {name}.csv ({len(ref)-1} rows)")


if __name__ == "__main__":
    verify()
