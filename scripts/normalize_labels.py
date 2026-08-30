"""
normalize_labels.py

Unwrap labels stored as a single-element array so every label is a bare object.

Why this matters: the extraction prompt (prompts/extraction_prompt.txt) documents
a bare object as the target, and both extract.py and scripts/vllm_client.py parse
predictions as a dict. A label saved as [ {...} ] teaches the model to emit
brackets that nothing in the image or prompt predicts, so the model learns to
guess — and roughly a third of a mixed dataset is enough for it to guess wrong
often. Unlike a JSON syntax error this never crashes; it just degrades output
quality and breaks the downstream parse at inference time.

Only length-1 arrays are unwrapped, because that transformation is lossless.
A longer array is a genuinely multi-table document that cannot become one
object, so this script refuses to touch it and reports it for a human decision.

By default nothing is written — run it, read the plan, then pass --write.

Usage (run from the repo root):
    uv run python scripts/normalize_labels.py                  # dry run
    uv run python scripts/normalize_labels.py --write          # rewrite in place
    uv run python scripts/normalize_labels.py --write --backup # keep .json.bak copies

Verify afterwards with:
    uv run python scripts/validate_labels.py
"""

import argparse
import json
import sys
from pathlib import Path

DEFAULT_DIRS = ["dataset/labels", "dataset/holdout_labels"]


def normalize_dir(directory: Path, write: bool, backup: bool, indent: int) -> tuple[int, int]:
    """Unwrap [ {...} ] -> {...} for every label in `directory`.

    Returns (n_unwrapped, n_needs_attention).
    """
    print(f"\n=== {directory} ===")
    if not directory.exists():
        print("  MISSING: directory does not exist")
        return 0, 0

    paths = sorted(directory.glob("*.json"))
    unwrapped, already_ok, attention = [], [], []

    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            # validate_labels.py is the tool for this; don't half-report it here.
            attention.append((path, f"does not parse: {e.msg} (line {e.lineno})"))
            continue

        if isinstance(data, dict):
            already_ok.append(path)
        elif isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
            unwrapped.append((path, data[0]))
        elif isinstance(data, list):
            attention.append(
                (path, f"array of {len(data)} — multi-table, needs a human decision")
            )
        else:
            attention.append((path, f"top level is {type(data).__name__}, not an object"))

    print(f"  already objects : {len(already_ok)}")
    print(f"  to unwrap       : {len(unwrapped)}")
    print(f"  needs attention : {len(attention)}")

    if attention:
        print("\n  --- NOT touched ---")
        for path, reason in attention:
            print(f"  {path.name}: {reason}")

    if unwrapped:
        print(f"\n  --- {'unwrapping' if write else 'would unwrap (dry run)'} ---")
        preview = unwrapped if len(unwrapped) <= 10 else unwrapped[:10]
        for path, _ in preview:
            print(f"  {path.name}")
        if len(unwrapped) > len(preview):
            print(f"  ... and {len(unwrapped) - len(preview)} more")

    if write:
        for path, obj in unwrapped:
            if backup:
                path.with_suffix(".json.bak").write_text(
                    path.read_text(encoding="utf-8"), encoding="utf-8"
                )
            # ensure_ascii=False keeps the Bangla readable in the file. It has no
            # effect on training: utils.build_conversations() re-serializes with
            # its own json.dumps() before the text ever reaches the model.
            path.write_text(
                json.dumps(obj, ensure_ascii=False, indent=indent) + "\n",
                encoding="utf-8",
            )

    return len(unwrapped), len(attention)


def main():
    parser = argparse.ArgumentParser(
        description="Unwrap single-element-array labels into bare objects"
    )
    parser.add_argument("--dirs", nargs="+", default=DEFAULT_DIRS,
                        help=f"Label directories (default: {' '.join(DEFAULT_DIRS)})")
    parser.add_argument("--write", action="store_true",
                        help="Actually rewrite the files (default is a dry run)")
    parser.add_argument("--backup", action="store_true",
                        help="With --write, save the original as <name>.json.bak first")
    parser.add_argument("--indent", type=int, default=2,
                        help="Indent for rewritten files (default: 2)")
    args = parser.parse_args()

    total_unwrapped = total_attention = 0
    for d in args.dirs:
        n, a = normalize_dir(Path(d), args.write, args.backup, args.indent)
        total_unwrapped += n
        total_attention += a

    print(f"\n{'=' * 40}")
    if args.write:
        print(f"Rewrote {total_unwrapped} file(s) as bare objects.")
    else:
        print(f"DRY RUN: {total_unwrapped} file(s) would be rewritten. "
              f"Re-run with --write to apply.")
    if total_attention:
        print(f"{total_attention} file(s) need a manual decision — see above.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
