"""
score.py

Turn directories of predicted JSON into accuracy numbers, and tell you whether
the difference between two runs is real.

WHY THIS EXISTS
    eval_loss and "did it parse as JSON" are the only signals this repo had, and
    neither measures extraction accuracy. Loss is averaged over every token, and
    in a Khatian response most tokens are braces, quotes, and the dozen Bangla
    header labels that repeat across every document — a model can reproduce all
    of that perfectly and still misread the one digit that matters. This script
    scores the values.

WHAT IT MEASURES
    Leaf-level micro-F1 over (path, value) pairs, pooled across documents. This
    is the headline metric: it moves smoothly enough to detect a real change on
    a 40-document holdout, unlike exact-document match where one wrong cell
    destroys a whole document.

    Blank values are EXCLUDED from the accounting. Most fields in a Khatian
    label are "", and counting agreement-on-blank as a true positive would
    inflate every score toward 1.0 and hide all real differences. Only non-empty
    values are scored, so the metric answers "of the values that exist, how many
    did you get right", which is the question you care about.

    A value mismatch counts as both a false positive and a false negative — the
    standard convention. Precision therefore reads as "of what it emitted, how
    much was right" and recall as "of what was there, how much did it find".

NORMALIZATION (this is load-bearing, not cosmetic)
    Bangla text arrives in multiple valid Unicode encodings, so raw string
    comparison reports differences that do not exist. Observed in the real data:
    ground truth has "জে,এল,নং" while a correct prediction has "জে, এল, নং" —
    naive comparison scores that as both a miss and a hallucination, punishing
    the model twice for being right. So: NFC, collapse whitespace, and for
    metadata KEYS also drop spaces adjacent to commas.

    Bangla-to-ASCII digit folding is available via --fold-digits but is OFF by
    default, because the prompt explicitly demands numerals "exactly as printed"
    — folding would mark a genuine transcription error as correct.

LIST ALIGNMENT
    owners/dags/remarks are lists, and a single missing row must not shift every
    subsequent row and tank the score. Sections are aligned with a sequence
    matcher (insert/delete tolerated) keyed on the field that identifies a row —
    owner name, দাগ number, remark's starting দাগ — then compared field by field
    within each aligned pair. An unmatched ground-truth row contributes false
    negatives; an unmatched predicted row contributes false positives.

IS THE DIFFERENCE REAL?
    At n=40 a three-document difference is 7.5 points and easily noise. Both
    runs see the SAME documents, so a paired bootstrap (resampling documents,
    not runs) cancels per-document difficulty and is far tighter than comparing
    two independent proportions. McNemar's exact test does the same job for the
    binary exact-match outcome. Reported automatically whenever you pass two or
    more run directories.

Usage (run from the repo root):
    uv run python scripts/score.py tmp/eval/409img_4bit
    uv run python scripts/score.py tmp/eval/base_4bit tmp/eval/87img_4bit tmp/eval/409img_4bit
    uv run python scripts/score.py tmp/eval/*_4bit --dump-diffs tmp/eval/diffs
    uv run python scripts/score.py tmp/eval/*_4bit --json outputs/evals/2026-08-26.json
"""

import argparse
import difflib
import json
import math
import random
import re
import statistics
import sys
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OWNER_FIELDS = ("serial", "top_row", "name", "father_name", "mother_name",
                "spouse_name", "address", "share")
SUMMARY_FIELDS = ("dag_count_note", "total_land_acre", "total_land_percentage",
                  "total_shotangsho_words", "case_reference", "other")
TOP_LEVEL_KEYS = ("page", "table", "metadata", "headers", "owners", "dags",
                  "remarks", "summary")
SECTIONS = ("metadata", "headers", "owners", "dags", "remarks", "summary", "scalar")

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------

def norm_value(v, fold_digits=False):
    """Canonical form of a leaf value. Returns "" for anything blank/absent."""
    if v is None:
        return ""
    if isinstance(v, (int, float)):
        v = str(v)
    if not isinstance(v, str):
        v = json.dumps(v, ensure_ascii=False, sort_keys=True)
    v = unicodedata.normalize("NFC", v)
    v = re.sub(r"\s+", " ", v).strip()
    if fold_digits:
        v = v.translate(BN_DIGITS)
    return v


def norm_key(k, fold_digits=False):
    """Metadata keys additionally lose spaces around commas/colons, so the
    observed "জে, এল, নং" vs "জে,এল,নং" pair compares equal."""
    k = norm_value(k, fold_digits)
    return re.sub(r"\s*([,:;])\s*", r"\1", k)


# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------

def align(gt_items, pred_items, keyfn):
    """Pair up two lists of row-dicts, tolerating inserted/deleted rows.

    Returns [(gt_row_or_None, pred_row_or_None), ...]. Within a 'replace' block
    rows are paired positionally so that a row whose KEY is wrong (a misread
    name) still gets its other fields compared, rather than being counted as a
    wholesale deletion plus insertion.
    """
    gk = [keyfn(x) for x in gt_items]
    pk = [keyfn(x) for x in pred_items]
    pairs = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=gk, b=pk, autojunk=False).get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                pairs.append((gt_items[i], pred_items[j]))
        elif tag == "replace":
            gi, pj = list(range(i1, i2)), list(range(j1, j2))
            for k in range(max(len(gi), len(pj))):
                pairs.append((gt_items[gi[k]] if k < len(gi) else None,
                              pred_items[pj[k]] if k < len(pj) else None))
        elif tag == "delete":
            for i in range(i1, i2):
                pairs.append((gt_items[i], None))
        elif tag == "insert":
            for j in range(j1, j2):
                pairs.append((None, pred_items[j]))
    return pairs


def dag_number_code(doc):
    """The column code holding the দাগ number, read from the document's own
    headers — it is not a fixed code across documents."""
    for h in doc.get("headers") or []:
        if not isinstance(h, dict):
            continue
        lab = norm_value(h.get("label", ""))
        if "দাগ" in lab and ("নং" in lab or "নম্বর" in lab):
            return h.get("code")
    return None


def _rows(doc, key):
    v = doc.get(key)
    return [r for r in v if isinstance(r, dict)] if isinstance(v, list) else []


# --------------------------------------------------------------------------
# Leaf extraction (pairwise, because list sections must be aligned first)
# --------------------------------------------------------------------------

def paired_leaves(gt, pred, fold_digits=False):
    """Flatten both documents into {path: value} dicts over NON-EMPTY values,
    with list sections aligned so paths refer to the same logical row."""
    nv = lambda v: norm_value(v, fold_digits)
    nk = lambda v: norm_key(v, fold_digits)
    g_out, p_out = {}, {}

    def put(d, path, val):
        if val:  # blanks are excluded — see module docstring
            d[path] = val

    # --- scalars -----------------------------------------------------------
    for k in ("page", "table"):
        put(g_out, ("scalar", k), nv(gt.get(k)))
        put(p_out, ("scalar", k), nv(pred.get(k)))

    # --- metadata: dict keyed by printed Bangla label ----------------------
    for src, out in ((gt, g_out), (pred, p_out)):
        md = src.get("metadata")
        if isinstance(md, dict):
            for k, v in md.items():
                put(out, ("metadata", nk(k)), nv(v))

    # --- headers: matched on `code`, which is unique per column -------------
    for src, out in ((gt, g_out), (pred, p_out)):
        for h in _rows(src, "headers"):
            code = nv(h.get("code"))
            if not code:
                continue
            put(out, ("headers", code, "label"), nv(h.get("label")))
            put(out, ("headers", code, "sub_label"), nv(h.get("sub_label")))

    # --- owners: ordered; aligned on name ----------------------------------
    for slot, (g, p) in enumerate(
            align(_rows(gt, "owners"), _rows(pred, "owners"),
                  lambda o: nv(o.get("name")))):
        for f in OWNER_FIELDS:
            if g is not None:
                put(g_out, ("owners", slot, f), nv(g.get(f)))
            if p is not None:
                put(p_out, ("owners", slot, f), nv(p.get(f)))

    # --- dags: aligned on the দাগ number ----------------------------------
    code = dag_number_code(gt) or dag_number_code(pred)
    if code:
        keyfn = lambda d: nv(d.get(code))
    else:  # no identifiable দাগ column: fall back to the whole row signature
        keyfn = lambda d: "|".join(f"{nv(k)}={nv(v)}" for k, v in sorted(d.items()))
    for slot, (g, p) in enumerate(
            align(_rows(gt, "dags"), _rows(pred, "dags"), keyfn)):
        for src, out in ((g, g_out), (p, p_out)):
            if src is None:
                continue
            for k, v in src.items():
                put(out, ("dags", slot, nv(k)), nv(v))

    # --- remarks: aligned on the starting দাগ number -----------------------
    for slot, (g, p) in enumerate(
            align(_rows(gt, "remarks"), _rows(pred, "remarks"),
                  lambda r: nv(r.get("starts_at_dag_number")))):
        for src, out in ((g, g_out), (p, p_out)):
            if src is None:
                continue
            for k, v in src.items():
                put(out, ("remarks", slot, nv(k)), nv(v))

    # --- summary: fixed key set -------------------------------------------
    for src, out in ((gt, g_out), (pred, p_out)):
        sm = src.get("summary")
        if isinstance(sm, dict):
            for k in set(SUMMARY_FIELDS) | set(sm.keys()):
                put(out, ("summary", nv(k)), nv(sm.get(k)))

    return g_out, p_out


def confusion(g_leaves, p_leaves):
    """(tp, fp, fn) plus the same split per section, and the differing paths."""
    tp = {s: 0 for s in SECTIONS}
    fp = {s: 0 for s in SECTIONS}
    fn = {s: 0 for s in SECTIONS}
    diffs = []
    for path in set(g_leaves) | set(p_leaves):
        sec = path[0] if path[0] in tp else "scalar"
        g, p = g_leaves.get(path), p_leaves.get(path)
        if g is not None and p is not None and g == p:
            tp[sec] += 1
        else:
            if p is not None:
                fp[sec] += 1
            if g is not None:
                fn[sec] += 1
            diffs.append((path, g, p))
    return tp, fp, fn, diffs


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# --------------------------------------------------------------------------
# Scoring a run
# --------------------------------------------------------------------------

def load_pred(run_dir, stem):
    """Returns (parsed, status). status: ok | unparseable | missing."""
    jf = run_dir / f"{stem}.json"
    if jf.exists():
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None, "unparseable"
        if isinstance(d, list) and len(d) == 1 and isinstance(d[0], dict):
            d = d[0]  # tolerate the [ {...} ] wrapper normalize_labels.py fixes
        return (d, "ok") if isinstance(d, dict) else (None, "unparseable")
    if (run_dir / f"{stem}.raw.txt").exists():
        return None, "unparseable"
    return None, "missing"


def score_run(run_dir, gt_docs, fold_digits=False):
    tot = {k: {s: 0 for s in SECTIONS} for k in ("tp", "fp", "fn")}
    per_doc, structural, all_diffs = {}, {"ok": 0, "unparseable": 0, "missing": 0,
                                          "incomplete_keys": 0}, {}

    for stem, gt in sorted(gt_docs.items()):
        pred, status = load_pred(run_dir, stem)
        structural[status] += 1
        if pred is None:
            # A document with no usable prediction is a total miss, not an
            # excluded row — dropping it would flatter a model that crashes.
            g_leaves, p_leaves = paired_leaves(gt, {}, fold_digits)
        else:
            if not set(TOP_LEVEL_KEYS) <= set(pred.keys()):
                structural["incomplete_keys"] += 1
            g_leaves, p_leaves = paired_leaves(gt, pred, fold_digits)

        tp, fp, fn, diffs = confusion(g_leaves, p_leaves)
        for sec in SECTIONS:
            tot["tp"][sec] += tp[sec]
            tot["fp"][sec] += fp[sec]
            tot["fn"][sec] += fn[sec]
        dtp, dfp, dfn = sum(tp.values()), sum(fp.values()), sum(fn.values())
        per_doc[stem] = {
            "f1": prf(dtp, dfp, dfn)[2],
            "exact": bool(dtp and not dfp and not dfn),
            "status": status,
            "n_gt_leaves": len(g_leaves),
        }
        all_diffs[stem] = diffs

    micro = {sec: prf(tot["tp"][sec], tot["fp"][sec], tot["fn"][sec])
             for sec in SECTIONS}
    overall = prf(sum(tot["tp"].values()), sum(tot["fp"].values()),
                  sum(tot["fn"].values()))
    meta_path = run_dir / "_meta.json"
    return {
        "run": run_dir.name,
        "dir": str(run_dir),
        "meta": json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.exists() else None,
        "overall": {"precision": overall[0], "recall": overall[1], "f1": overall[2]},
        "sections": {s: {"precision": v[0], "recall": v[1], "f1": v[2],
                         "tp": tot["tp"][s], "fp": tot["fp"][s], "fn": tot["fn"][s]}
                     for s, v in micro.items()},
        "exact_doc_match": sum(d["exact"] for d in per_doc.values()),
        "n_docs": len(per_doc),
        "structural": structural,
        "per_doc": per_doc,
        "_diffs": all_diffs,
    }


# --------------------------------------------------------------------------
# Is the difference real?
# --------------------------------------------------------------------------

def paired_bootstrap(a_scores, b_scores, n=10000, seed=3407):
    """95% CI on mean(b - a) by resampling DOCUMENTS. Paired, so per-document
    difficulty cancels — much tighter than comparing two independent means."""
    deltas = [b - a for a, b in zip(a_scores, b_scores)]
    k = len(deltas)
    if k == 0:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        means.append(sum(deltas[rng.randrange(k)] for _ in range(k)) / k)
    means.sort()
    lo = means[int(0.025 * n)]
    hi = means[min(int(0.975 * n), n - 1)]
    # Fraction of resamples on the wrong side of zero — a two-sided bootstrap p.
    worse = sum(1 for m in means if (m <= 0 if sum(deltas) > 0 else m >= 0))
    return {"mean_delta": sum(deltas) / k, "ci95": [lo, hi],
            "p_bootstrap": min(1.0, 2 * worse / n)}


def mcnemar(a_exact, b_exact):
    """Exact binomial test on the discordant pairs of a binary outcome."""
    b_only = sum(1 for a, b in zip(a_exact, b_exact) if b and not a)
    a_only = sum(1 for a, b in zip(a_exact, b_exact) if a and not b)
    n = a_only + b_only
    if n == 0:
        return {"b_only": 0, "a_only": 0, "p": 1.0}
    k = min(a_only, b_only)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"b_only": b_only, "a_only": a_only, "p": p}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def fmt_pct(x):
    return f"{100 * x:5.1f}"


def print_report(results, gt_n):
    w = max(len(r["run"]) for r in results)
    print(f"\n{'=' * 78}")
    print(f"LEAF-LEVEL MICRO-F1 over non-empty values  ({gt_n} documents)")
    print(f"{'=' * 78}")
    print(f"{'run':<{w}}  {'P':>5} {'R':>5} {'F1':>5}   {'exact':>7}  "
          f"{'parse-fail':>10}  {'missing':>7}")
    for r in results:
        o = r["overall"]
        s = r["structural"]
        print(f"{r['run']:<{w}}  {fmt_pct(o['precision'])} {fmt_pct(o['recall'])} "
              f"{fmt_pct(o['f1'])}   {r['exact_doc_match']:>3}/{r['n_docs']:<3}  "
              f"{s['unparseable']:>10}  {s['missing']:>7}")

    print(f"\n{'-' * 78}\nPER-SECTION F1\n{'-' * 78}")
    secs = [s for s in SECTIONS if any(
        r["sections"][s]["tp"] + r["sections"][s]["fn"] for r in results)]
    print(f"{'run':<{w}}  " + "".join(f"{s[:9]:>10}" for s in secs))
    for r in results:
        print(f"{r['run']:<{w}}  " + "".join(
            f"{fmt_pct(r['sections'][s]['f1']):>10}" for s in secs))
    print(f"{'(gt values)':<{w}}  " + "".join(
        f"{results[0]['sections'][s]['tp'] + results[0]['sections'][s]['fn']:>10}"
        for s in secs))


def print_comparisons(results, n_boot):
    if len(results) < 2:
        return
    base = results[0]
    stems = sorted(base["per_doc"])
    print(f"\n{'-' * 78}\nIS THE DIFFERENCE REAL?  (paired on the same documents, "
          f"vs {base['run']})\n{'-' * 78}")
    for r in results[1:]:
        common = [s for s in stems if s in r["per_doc"]]
        a = [base["per_doc"][s]["f1"] for s in common]
        b = [r["per_doc"][s]["f1"] for s in common]
        bs = paired_bootstrap(a, b, n=n_boot)
        mc = mcnemar([base["per_doc"][s]["exact"] for s in common],
                     [r["per_doc"][s]["exact"] for s in common])
        d = 100 * bs["mean_delta"]
        lo, hi = 100 * bs["ci95"][0], 100 * bs["ci95"][1]
        verdict = ("SIGNIFICANT" if (lo > 0 or hi < 0) else "NOT significant")
        print(f"\n  {r['run']} vs {base['run']}")
        print(f"    mean per-doc F1 delta : {d:+.2f} pts   95% CI [{lo:+.2f}, {hi:+.2f}]"
              f"   -> {verdict} at n={len(common)}")
        print(f"    bootstrap p           : {bs['p_bootstrap']:.4f}")
        print(f"    exact-match McNemar   : {r['run']} won {mc['b_only']} docs, "
              f"{base['run']} won {mc['a_only']}, p={mc['p']:.4f}")


def dump_diffs(results, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        lines = []
        for stem, diffs in sorted(r["_diffs"].items()):
            if not diffs:
                continue
            lines.append(f"\n{'=' * 70}\n{stem}  ({len(diffs)} differing leaves)"
                         f"\n{'=' * 70}")
            for path, g, p in sorted(diffs, key=lambda d: str(d[0])):
                loc = ".".join(str(x) for x in path)
                lines.append(f"  {loc}\n      gt   : {g!r}\n      pred : {p!r}")
        f = out_dir / f"{r['run']}.diff.txt"
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  wrote {f}")


def main():
    ap = argparse.ArgumentParser(
        description="Score predicted JSON against ground truth, and test whether "
                    "run differences are real.")
    ap.add_argument("runs", nargs="+", help="Prediction dirs. The FIRST is the "
                                            "baseline every other run is compared against.")
    ap.add_argument("--gt", default="dataset/holdout_labels",
                    help="Ground-truth label dir (default: dataset/holdout_labels)")
    ap.add_argument("--fold-digits", action="store_true",
                    help="Treat Bangla and ASCII digits as equal. OFF by default: the "
                         "prompt demands numerals exactly as printed, so folding would "
                         "score a real transcription error as correct.")
    ap.add_argument("--bootstrap", type=int, default=10000,
                    help="Bootstrap resamples (default 10000)")
    ap.add_argument("--dump-diffs", default=None,
                    help="Write a per-document leaf-level diff report per run")
    ap.add_argument("--json", default=None, help="Write all metrics to this JSON file")
    args = ap.parse_args()

    gt_dir = Path(args.gt)
    if not gt_dir.exists():
        raise SystemExit(f"Ground-truth dir not found: {gt_dir}")
    gt_docs = {}
    bad_gt = []
    for f in sorted(gt_dir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            bad_gt.append((f.name, str(e)))
            continue
        if isinstance(d, list) and len(d) == 1:
            d = d[0]
        gt_docs[f.stem] = d
    if bad_gt:
        print(f"WARNING: {len(bad_gt)} ground-truth file(s) do not parse and were "
              f"skipped — run scripts/validate_labels.py:")
        for n, e in bad_gt:
            print(f"  {n}: {e}")
    if not gt_docs:
        raise SystemExit(f"No parseable ground truth in {gt_dir}")

    results = []
    for rd in args.runs:
        p = Path(rd)
        if not p.exists():
            print(f"SKIP (not found): {rd}")
            continue
        results.append(score_run(p, gt_docs, args.fold_digits))
    if not results:
        raise SystemExit("No run directories to score.")

    print_report(results, len(gt_docs))
    print_comparisons(results, args.bootstrap)

    # Provenance: a number you cannot attribute to a model is not a result.
    print(f"\n{'-' * 78}\nPROVENANCE\n{'-' * 78}")
    for r in results:
        m = r["meta"]
        if m:
            print(f"  {r['run']}: {m.get('model_path')} | 4bit={m.get('load_in_4bit')} "
                  f"| resize={m.get('image_resize')} | git={m.get('git_sha')} "
                  f"| prompt={str(m.get('prompt_sha256'))[:12]}")
        else:
            print(f"  {r['run']}: NO _meta.json — model unattributable, rerun with "
                  f"the current quick_eval.py")

    if args.dump_diffs:
        print(f"\nDiffs:")
        dump_diffs(results, args.dump_diffs)

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = []
        for r in results:
            r = dict(r)
            r.pop("_diffs")
            payload.append(r)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        print(f"\nMetrics -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
