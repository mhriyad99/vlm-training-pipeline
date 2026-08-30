"""
make_subsets.py

Build nested training subsets and their configs, so a learning curve can be
trained without touching src/train.py.

WHY THIS EXISTS
    The repo has two adapters — 87 images and 409 images — and the second
    scores 3.2 F1 points higher. That single comparison cannot answer the
    question it looks like it answers, for two reasons.

    First it is confounded: the runs differ in training-set size AND in
    training precision (4-bit QLoRA vs bf16) AND in checkpoint selection (the
    87-image run kept its last epoch with no eval_loss recorded; the 409-image
    run kept the best of three). Any of the three could be the cause.

    Second, and worse, two points have no curvature. "Is +3.2 points for 4.7x
    the data a steep return or a flattening one" is unanswerable from the
    endpoints alone, and it is exactly the question that decides whether to
    fund another labelling round.

    So: train on nested subsets of the SAME 409 images with everything else
    held identical, and read the shape of the curve.

NESTED, NOT INDEPENDENT
    S50 ⊂ S100 ⊂ S200 ⊂ S409. Independent samples at each size would mix the
    effect of quantity with the luck of which documents got drawn, and at n=50
    that luck is larger than the effect being measured. Nesting makes every
    step a pure addition of data.

STRATIFIED
    Sampling is stratified by form variant, because the corpus is 78% variant A
    / 22% variant B and an unstratified draw of 50 can easily land at 90/10.
    That would confound "more data" with "better variant coverage" — the very
    two things the experiment exists to separate.

WHAT IT WRITES
    dataset/subsets/n<N>/images/*.jpg    symlinks (no image is copied)
    dataset/subsets/n<N>/labels/*.json   symlinks
    configs/subsets/n<N>.yaml            the base config with dataset.*_dir and
                                         training.output_dir overridden

    Nothing else changes: same base model, LoRA rank, epochs, learning rate,
    seed, image_resize, prompt, and the same untouched 40-image holdout.

Usage (run from the repo root):
    uv run python scripts/make_subsets.py                    # 50, 100, 200
    uv run python scripts/make_subsets.py --sizes 25 50 100 200
    uv run python scripts/make_subsets.py --check            # verify, write nothing

Then, per subset:
    uv run python src/train.py --config configs/subsets/n100.yaml
    uv run python scripts/quick_eval.py --adapter outputs/adapters/n100 \
        --load-in-4bit --out tmp/eval/n100_4bit
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.score import form_variant  # noqa: E402  (same definition as the scorer)
from src.utils import load_config  # noqa: E402


def load_gt(labels_dir: Path) -> dict:
    docs = {}
    for f in sorted(labels_dir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(d, list) and len(d) == 1:
            d = d[0]
        docs[f.stem] = d
    return docs


def nested_stratified(stems_by_variant: dict, sizes: list[int], seed: int) -> dict:
    """Nested subsets that preserve the corpus's form-variant proportions.

    Built by shuffling each variant once and then taking a prefix of each —
    prefixes of a fixed shuffle are nested by construction, so S50 ⊂ S100
    holds without any extra bookkeeping.
    """
    rng = random.Random(seed)
    shuffled = {}
    for v, stems in sorted(stems_by_variant.items()):
        s = sorted(stems)
        rng.shuffle(s)
        shuffled[v] = s
    total = sum(len(s) for s in shuffled.values())

    out = {}
    for n in sizes:
        take, allocated = {}, 0
        # Largest-remainder allocation, so the proportions hold exactly rather
        # than drifting by a document per variant.
        rema = []
        for v, s in shuffled.items():
            exact = n * len(s) / total
            k = min(int(exact), len(s))
            take[v] = k
            allocated += k
            rema.append((exact - k, v))
        for _, v in sorted(rema, reverse=True):
            if allocated >= n:
                break
            if take[v] < len(shuffled[v]):
                take[v] += 1
                allocated += 1
        out[n] = sorted(st for v, k in take.items() for st in shuffled[v][:k])
    return out


def write_subset(root: Path, name: str, stems: list[str],
                 images_dir: Path, labels_dir: Path, image_ext: str) -> Path:
    d = root / name
    for sub in ("images", "labels"):
        (d / sub).mkdir(parents=True, exist_ok=True)
        for old in (d / sub).iterdir():
            old.unlink()  # rebuild from scratch so a rerun is not additive
    for stem in stems:
        img, lab = images_dir / f"{stem}{image_ext}", labels_dir / f"{stem}.json"
        # Relative symlinks so the tree survives being moved or mounted
        # elsewhere (the RunPod box does not share this machine's paths).
        # Config paths may be relative or absolute, so resolve both ends before
        # taking the difference.
        for src, sub in ((img, "images"), (lab, "labels")):
            rel = Path(os.path.relpath(src.resolve(), (d / sub).resolve()))
            (d / sub / src.name).symlink_to(rel)
    return d


def write_config(config: dict, cfg_dir: Path, name: str, subset_dir: Path) -> Path:
    cfg = json.loads(json.dumps(config))  # deep copy of plain YAML scalars
    cfg["dataset"]["images_dir"] = str(subset_dir / "images")
    cfg["dataset"]["labels_dir"] = str(subset_dir / "labels")
    cfg["training"]["output_dir"] = f"outputs/adapters/{name}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out = cfg_dir / f"{name}.yaml"
    header = (
        f"# GENERATED by scripts/make_subsets.py — do not hand-edit.\n"
        f"# Learning-curve point: {name}. Identical to configs/config.yaml except\n"
        f"# dataset.images_dir / dataset.labels_dir / training.output_dir, so any\n"
        f"# F1 difference against another point is attributable to data volume\n"
        f"# alone. Holdout is untouched and shared across every point.\n"
    )
    out.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                   encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Build nested, form-variant-stratified training subsets "
                    "and their configs for a learning curve.")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200],
                    help="Subset sizes (default: 50 100 200). The full set is "
                         "already trained as run1_4b_409img and is the last point.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Sampling seed (default: training.seed from the config)")
    ap.add_argument("--subsets-dir", default="dataset/subsets")
    ap.add_argument("--configs-dir", default="configs/subsets")
    ap.add_argument("--check", action="store_true",
                    help="Report what would be built and verify the invariants; "
                         "write nothing")
    args = ap.parse_args()

    config = load_config(args.config)
    ds = config["dataset"]
    images_dir, labels_dir = Path(ds["images_dir"]), Path(ds["labels_dir"])
    seed = args.seed if args.seed is not None else config["training"]["seed"]

    gt = load_gt(labels_dir)
    holdout = {p.stem for p in Path(ds["holdout_labels_dir"]).glob("*.json")}

    usable, missing_img = {}, []
    for stem, doc in gt.items():
        if not (images_dir / f"{stem}{ds['image_ext']}").exists():
            missing_img.append(stem)
            continue
        usable.setdefault(form_variant(doc), []).append(stem)
    if missing_img:
        print(f"WARNING: {len(missing_img)} label(s) have no image and are excluded: "
              f"{', '.join(sorted(missing_img)[:5])}"
              f"{' …' if len(missing_img) > 5 else ''}")

    total = sum(len(v) for v in usable.values())
    print(f"Pool: {total} train documents in {labels_dir}")
    for v, s in sorted(usable.items()):
        print(f"  variant {v}: {len(s):>4}  ({100 * len(s) / total:.0f}%)")

    sizes = sorted(s for s in args.sizes if s < total)
    if len(sizes) != len(args.sizes):
        print(f"NOTE: dropped size(s) >= pool size {total}; the full pool is "
              f"already trained as {config['training']['output_dir']}")
    if not sizes:
        raise SystemExit("No valid subset sizes below the pool size.")

    subsets = nested_stratified(usable, sizes, seed)

    # --- invariants, checked before anything is written -------------------
    ordered = sorted(subsets)
    for a, b in zip(ordered, ordered[1:]):
        sa, sb = set(subsets[a]), set(subsets[b])
        if not sa <= sb:
            raise SystemExit(f"BUG: n{a} is not a subset of n{b} "
                             f"({len(sa - sb)} stems lost)")
    for n, stems in subsets.items():
        if len(stems) != n:
            raise SystemExit(f"BUG: n{n} has {len(stems)} stems")
        leak = set(stems) & holdout
        if leak:
            raise SystemExit(f"BUG: n{n} overlaps the holdout split: "
                             f"{sorted(leak)[:5]}")
    print(f"\nInvariants OK: nested, exact sizes, zero holdout overlap "
          f"(seed={seed}, holdout={len(holdout)} docs).")

    print(f"\n{'subset':<10}{'n':>6}   variant mix")
    for n in ordered:
        mix = {}
        for stem in subsets[n]:
            mix[form_variant(gt[stem])] = mix.get(form_variant(gt[stem]), 0) + 1
        print(f"{'n' + str(n):<10}{n:>6}   " + "  ".join(
            f"{v}:{c} ({100 * c / n:.0f}%)" for v, c in sorted(mix.items())))

    if args.check:
        print("\n--check: nothing written.")
        return 0

    print()
    root, cfg_dir = Path(args.subsets_dir), Path(args.configs_dir)
    for n in ordered:
        name = f"n{n}"
        d = write_subset(root, name, subsets[n], images_dir, labels_dir,
                         ds["image_ext"])
        c = write_config(config, cfg_dir, name, d)
        print(f"  {name:<8} -> {d}/ ({n} symlinked pairs)  +  {c}")

    print("\nNext, per subset (order matters — train, then eval, then score):")
    for n in ordered:
        print(f"  uv run python src/train.py --config configs/subsets/n{n}.yaml")
    print()
    for n in ordered:
        print(f"  uv run python scripts/quick_eval.py --adapter outputs/adapters/n{n} "
              f"--load-in-4bit --out tmp/eval/n{n}_4bit")
    print(f"\n  uv run python scripts/score.py "
          f"{' '.join(f'tmp/eval/n{n}_4bit' for n in ordered)} tmp/eval/409img_4bit \\\n"
          f"      --per-field --strata --json outputs/evals/scaling.json")
    print("  uv run python scripts/learning_curve.py outputs/evals/scaling.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
