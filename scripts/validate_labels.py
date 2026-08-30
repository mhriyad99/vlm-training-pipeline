"""
validate_labels.py

Preflight check on label files, to be run BEFORE uploading a dataset or
launching a training job.

src/utils.py:build_conversations() raises on the FIRST label that fails to
parse, so a single bad file aborts the whole run at dataset-build time — after
the base model has already been downloaded and loaded onto the GPU. This script
reports every bad file at once, on the CPU, in seconds.

It checks two separate things:

  1. Does each label parse as JSON?  A file that doesn't parse is a hard
     blocker: training cannot start.
  2. What is each label's top-level shape?  The extraction prompt documents a
     bare object, and extract.py / scripts/vllm_client.py both expect one. A
     label wrapped as [ {...} ] trains the model to emit brackets it has no way
     to predict, so a mixed dataset is a silent quality bug rather than a crash.

Usage (run from the repo root):
    uv run python scripts/validate_labels.py
    uv run python scripts/validate_labels.py --dirs dataset/labels
    uv run python scripts/validate_labels.py --show-lines 0    # errors only, no context

Exit status is 1 if any file failed to parse, so this can gate a run:
    uv run python scripts/validate_labels.py && uv run python src/train.py
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

DEFAULT_DIRS = ["dataset/labels", "dataset/holdout_labels"]


def check_dir(directory: Path, show_lines: int) -> tuple[int, int]:
    """Validate every *.json in `directory`. Returns (n_checked, n_invalid)."""
    print(f"\n=== {directory} ===")
    if not directory.exists():
        print("  MISSING: directory does not exist")
        return 0, 0

    paths = sorted(directory.glob("*.json"))
    if not paths:
        print("  EMPTY: no .json files found")
        return 0, 0

    invalid = []
    shapes = Counter()

    for path in paths:
        text = path.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            invalid.append((path, e, text))
            continue
        if isinstance(data, dict):
            shapes["object {...}"] += 1
        elif isinstance(data, list):
            # Length matters: [ {...} ] is a stray wrapper to unwrap, while a
            # longer list is a genuinely multi-table document needing a real
            # decision about how to represent it.
            shapes[f"array of {len(data)} [ ... ]"] += 1
        else:
            shapes[f"{type(data).__name__} (unexpected)"] += 1

    print(f"  checked : {len(paths)} file(s)")
    print(f"  valid   : {len(paths) - len(invalid)}")
    print(f"  INVALID : {len(invalid)}")

    if invalid:
        print("\n  --- parse failures ---")
        for path, err, text in invalid:
            print(f"  {path.name}: {err.msg} (line {err.lineno}, col {err.colno})")
            if show_lines:
                # The failing line alone is usually not enough: a missing comma
                # is reported on the line AFTER the one actually missing it.
                lines = text.splitlines()
                start = max(0, err.lineno - 1 - show_lines)
                end = min(len(lines), err.lineno + show_lines)
                for i in range(start, end):
                    marker = ">>" if i == err.lineno - 1 else "  "
                    print(f"      {marker} {i + 1:4d} | {lines[i]}")
                print()

    if shapes:
        print("\n  --- top-level shape (parsed files only) ---")
        for shape, count in shapes.most_common():
            print(f"  {count:5d}  {shape}")
        if len(shapes) > 1:
            print("  WARNING: mixed shapes. The prompt documents a bare object, and")
            print("           extract.py returns a dict — normalize before training.")

    return len(paths), len(invalid)


def main():
    parser = argparse.ArgumentParser(
        description="Check that label JSON files parse, and report their top-level shape"
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=DEFAULT_DIRS,
        help=f"Label directories to check (default: {' '.join(DEFAULT_DIRS)})",
    )
    parser.add_argument(
        "--show-lines",
        type=int,
        default=2,
        help="Lines of context to print around each parse error (0 to disable, default: 2)",
    )
    args = parser.parse_args()

    total = invalid = 0
    for d in args.dirs:
        n, bad = check_dir(Path(d), args.show_lines)
        total += n
        invalid += bad

    print(f"\n{'=' * 40}")
    if invalid:
        print(f"FAIL: {invalid} of {total} label file(s) are not valid JSON.")
        print("Training will abort at dataset build until these are fixed.")
        return 1
    print(f"OK: all {total} label file(s) are valid JSON.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
