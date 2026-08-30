"""
learning_curve.py

Fit F1 against training-set size and say whether labelling more documents is
worth it.

WHY THIS EXISTS
    "409 images beat 87 images by 3.2 F1 points" is a fact about two runs, not
    a forecast. The decision it gets used for — fund another labelling round or
    not — needs the SLOPE at the current dataset size, and a slope needs three
    or more points. scripts/make_subsets.py produces those points; this reads
    them back.

THE MODEL
    F1(n) = a - b * n**(-c),  fitted on the mean per-document F1 of each run.

    A power law with a ceiling, because that is the shape data-scaling actually
    has: steep early, flattening, asymptoting at `a` — the accuracy no amount
    of MORE data will pass, because what remains is label noise, illegible
    scans, and genuine ambiguity. `a` is therefore the interesting parameter,
    not the projection: if `a` is barely above where you already are, the
    bottleneck is not volume and no labelling round will fix it.

    Fitted by grid search over c plus a closed-form least squares for (a, b) at
    each c. Deliberately dependency-free — scipy is not in this project's lock
    file, and a 1-D grid over four points is not worth adding it for.

HONESTY ABOUT THE FIT
    Four points, each measured on 40 documents, cannot pin down three
    parameters tightly. So:
      - every projection carries an interval built by resampling the 40
        holdout DOCUMENTS and refitting, so the holdout's own noise reaches
        the projection instead of being hidden by it;
      - the interval is usually wide, and that is the finding, not a defect;
      - with fewer than 3 points no fit is attempted at all, only the
        point-to-point deltas, which are what the data actually supports;
      - extrapolating far past the largest trained point is flagged, because
        no interval covers being wrong about the curve's SHAPE.

Usage (run from the repo root):
    uv run python scripts/learning_curve.py outputs/evals/scaling.json
    uv run python scripts/learning_curve.py outputs/evals/scaling.json --at 600 800 1200
    uv run python scripts/learning_curve.py outputs/evals/scaling.json --target 95
"""

import argparse
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

# n=409 is the full training pool; anything else must be inferred from the run
# name. quick_eval.py stamps model_path into _meta.json, and make_subsets.py
# names its adapters outputs/adapters/n<N>, so "n200" is recoverable.
KNOWN_SIZES = {
    "409img_4bit": 409,
    "87img_4bit": 87,
}


def run_size(result, explicit):
    name = result["run"]
    if name in explicit:
        return explicit[name]
    if name in KNOWN_SIZES:
        return KNOWN_SIZES[name]
    m = re.search(r"(?:^|[^0-9a-z])n(\d+)", name)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)img", name)
    if m:
        return int(m.group(1))
    return None


def load_results(paths):
    """Accept both --json shapes: the pre-2026-08-30 bare list and the current
    object with runs/comparisons/settings."""
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        runs = d["runs"] if isinstance(d, dict) else d
        for r in runs:
            out.append(r)
    return out


def fit_power(ns, ys):
    """Least squares for F1(n) = a - b*n**(-c) over a grid of c.

    For a fixed c, x = n**(-c) makes the model linear in (a, b), so the inner
    solve is exact and only c needs searching.
    """
    best = None
    c = 0.05
    while c <= 3.0:
        xs = [n ** (-c) for n in ns]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx > 1e-15:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            a = my - slope * mx
            b = -slope
            sse = sum((y - (a - b * (n ** (-c)))) ** 2 for n, y in zip(ns, ys))
            if best is None or sse < best[0]:
                best = (sse, a, b, c)
        c += 0.005
    if best is None:
        return None
    _, a, b, c = best
    return {"a": a, "b": b, "c": c,
            "predict": lambda n: a - b * (n ** (-c))}


def doc_bootstrap_band(per_doc_by_n, at, n_boot=2000, seed=3407, pct=(5, 95)):
    """Uncertainty on the fit, propagated from the holdout's own noise.

    Each curve point is a mean over the SAME 40 documents, so the honest error
    model is "what if the holdout had been a different 40 documents". Resample
    documents (paired — the same stems for every run, which cancels per-document
    difficulty exactly as score.py's paired bootstrap does), refit the curve on
    each resample, and take percentiles of the projection.

    This replaced a leave-one-out band, which was measurably too optimistic:
    on synthetic data with realistic +/-0.6 pt holdout noise, LOO intervals
    excluded the true value on 2 of 3 trials, because dropping a point does not
    simulate the thing that actually varies.
    """
    stems = sorted(set.intersection(*(set(d) for d in per_doc_by_n.values())))
    if len(stems) < 5 or len(per_doc_by_n) < 3:
        return None
    ns = sorted(per_doc_by_n)
    rng = random.Random(seed)
    draws = {n: [] for n in at}
    ceilings = []
    for _ in range(n_boot):
        pick = [rng.choice(stems) for _ in stems]
        ys = [100 * statistics.mean(per_doc_by_n[n][s] for s in pick) for n in ns]
        f = fit_power(ns, ys)
        if not f:
            continue
        ceilings.append(f["a"])
        for n in at:
            draws[n].append(f["predict"](n))
    if not ceilings:
        return None

    def pctile(v, q):
        v = sorted(v)
        k = (len(v) - 1) * q / 100
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (k - lo)

    return {
        "at": {n: (pctile(draws[n], pct[0]), pctile(draws[n], pct[1]))
               for n in at if draws[n]},
        "ceiling": (pctile(ceilings, pct[0]), pctile(ceilings, pct[1])),
        "n_boot": len(ceilings),
        "pct": pct,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Fit F1 vs training-set size and project the return on more data.")
    ap.add_argument("json", nargs="+",
                    help="Eval JSON written by score.py --json (repeatable)")
    ap.add_argument("--at", type=int, nargs="+", default=[600, 800, 1200],
                    help="Training-set sizes to project F1 for (default 600 800 1200)")
    ap.add_argument("--target", type=float, default=None,
                    help="Report the n needed to reach this F1, if the fitted "
                         "ceiling allows it at all")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="Document resamples for the projection interval (default 2000)")
    ap.add_argument("--size", action="append", default=[],
                    metavar="RUN=N",
                    help="Training-set size for a run the name does not encode "
                         "(e.g. --size baseline_v2=250). Repeatable.")
    args = ap.parse_args()

    explicit = {}
    for s in args.size:
        k, _, v = s.partition("=")
        explicit[k.strip()] = int(v)

    results = load_results(args.json)
    points, skipped, per_doc_by_n = [], [], {}
    for r in results:
        n = run_size(r, explicit)
        # The un-finetuned base model is not a point on a training curve.
        if n is None or (r.get("meta") or {}).get("is_base_model"):
            skipped.append(r["run"])
            continue
        f1 = statistics.mean(d["f1"] for d in r["per_doc"].values())
        points.append((n, 100 * f1, r["run"], 100 * r["overall"]["f1"]))
        per_doc_by_n[n] = {s: d["f1"] for s, d in r["per_doc"].items()}
    points.sort()

    if skipped:
        print(f"Excluded (no training-set size, or base model): {', '.join(skipped)}")
    if len(points) < 2:
        raise SystemExit("Need at least two runs with a known training-set size.")

    print(f"\n{'=' * 78}\nLEARNING CURVE  ({len(points)} points)\n{'=' * 78}")
    print(f"{'run':<16}{'n':>7}{'mean doc F1':>14}{'micro F1':>11}{'Δ vs prev':>12}"
          f"{'per 2x data':>14}")
    prev = None
    for n, y, name, micro in points:
        if prev is None:
            d = pd = ""
        else:
            pn, py = prev
            d = f"{y - py:+.2f}"
            # Points are not evenly spaced, so raw deltas are not comparable
            # along the curve. Per-doubling normalizes them, and a shrinking
            # per-doubling gain IS the flattening you are looking for.
            ratio = n / pn
            pd = f"{(y - py) / math.log2(ratio):+.2f}" if ratio > 1 else ""
        print(f"{name:<16}{n:>7}{y:>14.2f}{micro:>11.2f}{d:>12}{pd:>14}")
        prev = (n, y)

    ns = [p[0] for p in points]
    ys = [p[1] for p in points]
    fit = fit_power(ns, ys) if len(points) >= 3 else None

    if not fit:
        print(f"\n{'-' * 78}")
        print("Fewer than 3 points: no curve fitted. The deltas above are all the")
        print("data supports — run scripts/make_subsets.py and train the missing")
        print("points before drawing a conclusion about the slope.")
        return 0

    a, b, c = fit["a"], fit["b"], fit["c"]
    resid = max(abs(y - fit["predict"](n)) for n, y in zip(ns, ys))
    print(f"\n{'-' * 78}\nFIT   F1(n) = {a:.2f} - {b:.2f} * n^-{c:.3f}"
          f"   (max residual {resid:.2f} pts)\n{'-' * 78}")
    print(f"  ceiling as n -> infinity : {a:.2f} F1  (point estimate)")
    cur_n, cur_y = points[-1][0], points[-1][1]

    band = doc_bootstrap_band(per_doc_by_n, args.at, n_boot=args.bootstrap)
    if band:
        blo, bhi = band["ceiling"]
        # F1 cannot exceed 100. When the fit says otherwise the curve is simply
        # not yet constrained enough to locate a ceiling, which is worth saying
        # out loud rather than printing an impossible number.
        unbounded = bhi > 100
        blo, bhi = min(blo, 100.0), min(bhi, 100.0)
        print(f"  ceiling {band['pct'][0]}-{band['pct'][1]}% interval  : "
              f"[{blo:.2f}, {bhi:.2f}]   ({band['n_boot']} resamples of the holdout)"
              + ("  [clamped at 100]" if unbounded else ""))
        if unbounded:
            print("      the fit does not locate a ceiling at all yet — too few points, "
                  "or still\n      early enough on the curve that any ceiling is "
                  "consistent with the data")
    # The verdict has to come from the interval, not the point estimate.
    # Fitting three parameters to four noisy points biases the ceiling DOWN --
    # on synthetic data with a true ceiling of 96 the point estimate lands near
    # 94 -- so "no headroom" read off the point estimate is exactly the wrong
    # call to make confidently. The upper end is the one that decides whether
    # more data COULD still pay.
    head_pt = a - cur_y
    head_hi = (bhi - cur_y) if band else None
    print(f"  headroom left at n={cur_n:<6}  : {head_pt:+.2f} pts at the point "
          f"estimate" + (f", up to {head_hi:+.2f} at the interval's top"
                         if head_hi is not None else ""))
    if head_hi is None:
        verdict = ("no interval available -- treat the point estimate as a hint, "
                   "not a decision")
    elif head_hi < 1.0:
        verdict = ("STOP. Even the optimistic end of the fit leaves under a point "
                   "on the table.\n           More data will not move this; label "
                   "quality and the weak fields will.")
    elif head_pt > 2.0:
        verdict = ("COLLECT. The curve is still climbing at the point estimate, "
                   "not just at the\n           interval's edge.")
    else:
        verdict = ("UNRESOLVED. The point estimate says flat, the interval says "
                   "maybe not.\n           A 40-document holdout cannot separate "
                   "those -- widen the holdout before\n           committing to a "
                   "labelling round, or treat the next batch as a probe.")
    print(f"  verdict                  : {verdict}")
    print(f"\n  {'n':>7}{'projected F1':>15}{'gain vs now':>14}"
          f"{'   ' + str(band['pct'][0]) + '-' + str(band['pct'][1]) + '% interval' if band else ''}")
    for n in args.at:
        v = fit["predict"](n)
        rng = ""
        if band and n in band["at"]:
            lo, hi = band["at"][n]
            rng = f"   [{lo:.2f}, {hi:.2f}]"
        print(f"  {n:>7}{v:>15.2f}{v - cur_y:>+14.2f}{rng}")
    far = max(args.at) / max(ns)
    if far > 3:
        print(f"\n  NOTE: {max(args.at)} is {far:.1f}x beyond the largest trained point "
              f"({max(ns)}). That is extrapolation, not\n        measurement — the "
              f"interval above does not cover being wrong about the curve's SHAPE.")

    if args.target is not None:
        t = args.target
        if t >= a:
            print(f"\n  Target {t:.1f} F1 is at or above the fitted ceiling "
                  f"({a:.2f}). More data alone will not reach it — the remaining")
            print("  error is label noise, illegible scans, or prompt/schema issues.")
        else:
            need = (b / (a - t)) ** (1 / c)
            print(f"\n  To reach {t:.1f} F1: n ≈ {need:,.0f} training documents "
                  f"({need / cur_n:.1f}x the current {cur_n}).")

    print(f"\n{'-' * 78}\nHOW TO READ THIS\n{'-' * 78}")
    print("  The projection is a 3-parameter fit to a handful of points, each")
    print("  measured on a 40-document holdout, so the INTERVAL is the result and")
    print("  the point estimate is only its centre. Fitting three parameters to four")
    print("  noisy points biases the ceiling downward -- do not read a low point")
    print("  estimate as proof that the data is exhausted.")
    print()
    print("  If the verdict is STOP, spend the next effort on label quality and the")
    print("  weakest fields (scripts/score.py --per-field) or on coverage")
    print("  (--strata), not on volume. If it is UNRESOLVED, the cheapest next move")
    print("  is a bigger holdout, not a bigger training set: every number here is")
    print("  limited by the 40 documents it was measured on.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
