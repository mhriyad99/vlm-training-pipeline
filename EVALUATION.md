# How this project measures accuracy

**Audience:** someone new to the repo who needs to read an eval report and trust it.
Nothing here assumes you know the codebase. It does assume you know what precision
and recall are; if you don't, §4 explains them in terms of this task.

Everything below is implemented in `scripts/score.py`. Where a number appears, it was
computed from the real 40-document holdout, not made up for the example.

---

## 1. What we are scoring

The model reads a photographed page of a **khatian** — a Bangladeshi land-record
form — and returns structured JSON. A record looks like this (abridged from
`dataset/holdout_labels/khatian_0004.json`):

```json
{
  "page": 1,
  "table": 1,
  "metadata": { "খতিয়ান নং": "১১৮৯", "জেলা": "ঢাকা", "মৌজা": "চারিগাঁও" },
  "headers": [ { "code": "৪", "label": "দাগ নং", "sub_label": "" } ],
  "owners":  [ { "serial": "", "name": "দং হানিফ আলী", "father_name": "",
                 "address": "", "share": "০.৩৩৪" } ],
  "dags":    [ { "৪": "২৩৬১", "৫(ক)": "ডোবা", "৭": "১.০০০" } ],
  "remarks": [],
  "summary": { "total_land_acre": "০", "total_land_percentage": "০৭৩৮" }
}
```

Three properties of this output shape drive every decision in the metric:

1. **It is a tree, not a string.** Values live at paths like `owners[1].father_name`.
2. **It contains lists whose length the model must also get right.** `owners` and
   `dags` have a variable number of rows.
3. **It is mostly empty.** 52% of the owner/dag/summary cells in the ground truth are
   blank, because a given form only fills the columns that apply to it.

Also relevant: `dags` rows are keyed by the *document's own* Bangla column codes, and
the corpus contains **two different printed form layouts** that share no dag codes.

---

## 2. Why the obvious metrics don't work here

Before the current metric existed, the repo had two signals. Neither measures
extraction accuracy.

**Training loss / `eval_loss`** is averaged over every generated token. In a khatian
response most tokens are braces, quotes, and the dozen Bangla header labels that repeat
in every single document. A model can reproduce all of that perfectly and still misread
the one digit that matters. Loss is useful for picking a checkpoint; it cannot tell you
whether the extraction is right.

**"Did it return parseable JSON"** is a liveness check, not an accuracy check. All
three of our scored runs parse 39–40 of 40 documents. It cannot distinguish them.

**Exact-document match** — every field correct — is too brittle at this dataset size.
One wrong cell destroys a whole document, so the metric moves in steps of 2.5
percentage points on a 40-document holdout and is nearly always 0. We do report it
(the best run scores 2/40), but as a secondary number.

**Plain per-document accuracy** (fraction of fields correct, averaged over documents)
weights a document with 3 filled cells the same as one with 80. Documents are not the
unit of work; extracted values are.

---

## 3. The metric: leaf-level micro-F1

We flatten each document into a set of `(path, value)` pairs — **leaves** — and compare
the model's set against the ground truth's.

For the tiny document below, these are the 14 ground-truth leaves:

```
scalar.page                    = '1'
scalar.table                   = '1'
metadata.খতিয়াননং             = '১১৮৯'
metadata.জেলা                  = 'ঢাকা'
metadata.জেএলনং                = '৫৮'
headers.৪.label                = 'দাগ নং'
owners.0.name                  = 'হানিফ আলী'
owners.0.share                 = '০.৫০০'
owners.1.name                  = 'আলী আকবর'
owners.1.father_name           = 'সেদু'
owners.1.share                 = '০.৫০০'
dags.0.৪                       = '২৩৬১'
dags.0.৭                       = '১.০০০'
summary.total_land_acre        = '০'
```

Then, for every path appearing in either set:

| situation | counts as |
|---|---|
| both have it, values equal | true positive |
| both have it, values differ | false positive **and** false negative |
| only the model has it | false positive |
| only the ground truth has it | false negative |

A mismatch counting as both is the standard convention, and it makes the two headline
numbers mean something concrete:

- **Precision** — of the values the model produced, how many were right.
- **Recall** — of the values that were actually on the page, how many it found.
- **F1** — their harmonic mean; the single number reports use.

"Micro" means the counts are pooled across all 40 documents before computing the
ratio, rather than averaging each document's F1. This weights every extracted value
equally, which is the thing we care about.

### Worked example

Ground truth as above. The model gets one dag digit wrong (`২৩৬১` → `২৩৬২`), misses a
father's name, and spells one metadata key with periods instead of commas:

```
tp = 12   fp = 1   fn = 2
precision = 12/13 = 92.31
recall    = 12/14 = 85.71
F1        = 88.89
```

The two differing paths are reported by name, so you can see exactly what went wrong:

```
dags.0.৪                   gt='২৩৬১'   pred='২৩৬২'
owners.1.father_name       gt='সেদু'   pred=None
```

Note `pred=None` rather than `pred=''`. The model *did* emit `father_name`, but as an
empty string — and empty values are dropped before comparison. Which brings us to the
design decisions.

---

## 4. Design decisions, and why each one is load-bearing

### 4.1 Blank values are excluded

Only non-empty ground-truth values are scored. A blank in the ground truth that the
model also left blank is not counted as a success.

This is the single biggest decision in the metric. Since 52% of cells are blank, a
model could score respectably by outputting almost nothing. Counting blank agreement as
a true positive does this to the real numbers:

| run | F1 as measured | F1 if blank agreement counted |
|---|---|---|
| base model (no fine-tuning) | 31.88 | **40.33** |
| 409-image adapter | 91.68 | **94.08** |

It inflates everything, but it inflates the *broken* model most — the gap between a
model that barely works and a good one compresses from 59.8 points to 53.8. A metric
whose job is to separate runs should not spend its range on agreeing about emptiness.

So the metric answers: **of the values that exist, how many did you get right.**

### 4.2 Values are normalized; keys are normalized harder

Bangla text has several valid Unicode encodings for the same visible string, so raw
comparison reports differences that aren't there. Every value goes through NFC
normalization and whitespace collapsing before comparison.

**Keys get more than that**, and this needs justifying because it looks like cheating.

A metadata key is a *field identifier*, not transcribed content. The ground truth
spells the same field six different ways across the corpus — `জে, এল, নং` /
`জে,এল,নং` / `জে. এল. নং` / `জে. এল:` — because annotators copied whatever separator
the printed form happened to use. There are 54 distinct metadata keys in the training
labels for far fewer actual fields.

Charging the model for that measures the annotator. Worse, it charges twice: an
identifier mismatch registers as a false negative *and* a false positive, so a model
that read the field correctly gets penalized on both sides. In the worked example
above, with strict key comparison:

```
STRICT      tp=11 fp=2 fn=3   F1=81.48
              metadata.জে,এল,নং      gt='৫৮'    pred=None     <- phantom miss
              metadata.জে. এল. নং    gt=None    pred='৫৮'     <- phantom hallucination
NORMALIZED  tp=12 fp=1 fn=2   F1=88.89
```

So `norm_key()` drops all key punctuation and maps four remaining families through an
alias table. On the real holdout this is worth **+0.7 overall F1 and +4.2 metadata F1**,
applied equally to every run — it corrects absolute numbers without moving any
comparison between runs.

Two safeguards:

- `--strict-keys` restores the old behaviour, so eval files written before 2026-08-30
  stay reproducible.
- Folding is only safe if it never merges two *live* fields of one document. The
  scorer checks this on every run and warns instead of assuming. There are currently
  zero collisions across all 449 labels.

### 4.3 Digit folding is OFF by default

`--fold-digits` treats Bangla `০১২৩` and ASCII `0123` as equal. It exists, but it is
off, because the extraction prompt explicitly demands numerals *exactly as printed*.
Folding them would score a genuine transcription error as correct.

### 4.4 List rows are aligned before comparison

`owners`, `dags` and `remarks` are lists. If the model drops one row, a naive
positional comparison shifts every subsequent row and destroys the score for content
it actually read correctly.

So rows are paired with a sequence matcher (`difflib`) keyed on whatever identifies a
row — owner **name**, the **dag number** column, a remark's **starting dag**. Insertions
and deletions are tolerated. Within a block of changed rows, pairing falls back to
position, so a row whose *key* is wrong (a misread name) still gets its other fields
compared instead of counting as a wholesale deletion plus insertion.

Three ground-truth owners, model drops the middle one:

```
WITH ALIGNMENT      tp=4 fp=0 fn=2   P=100.0  R=66.7  F1=80.0
                      only owners.1.name and owners.1.share are lost
WITHOUT (positional) tp=2 fp=2 fn=4   P=50.0   R=33.3  F1=40.0
                      row C shifts into row B's slot and mismatches everything
```

One dropped row costs 20 points instead of 60. The alignment is measuring the model,
not punishing it for an off-by-one.

The dag-number column is *not* a fixed code across documents, so it is read from each
document's own `headers` — see `dag_number_code()`.

---

## 5. The breakdowns, and what each is for

The headline F1 is one number. These exist because one number cannot direct work.

### Per-section (always printed)

F1 for each of `metadata`, `headers`, `owners`, `dags`, `remarks`, `summary`, and
`scalar` (the `page`/`table` integers). Tells you which part of the schema is weak.

### Per-field — `--per-field`

Section F1 hides the actionable part: a section at 82 can be one field at 99 and
another at 40. This expands `metadata`, `owners` and `dags` into their constituent
fields with support counts. It is computed in the same pass as the section totals, so
the two tables cannot disagree.

Real example — the `owners` section scores 82.0 overall, but:

```
owners.share         99.4      already solved
owners.name          78.9
owners.father_name   75.8
owners.serial        71.4      unchanged by 4.7x more training data
owners.address       46.7      worst field in the schema
```

`dags` is additionally split **by form variant**, because the two printed layouts share
no column codes and pooling them makes every column look half-supported.

### Per-stratum — `--strata`

Mean per-document F1 grouped by document attribute: form variant, owner count, dag
count, whether remarks are present, whether rare metadata fields appear.

This is the breakdown that separates **"collect more documents"** from **"collect
different documents"**. If error concentrates in one thin stratum, volume won't fix it —
coverage will. Currently form variant B trails variant A by 4.3 points and is only 22%
of the training set.

### Row-count accuracy (always printed)

What fraction of documents got the right *number* of owner and dag rows, and whether
errors are over- or under-prediction. F1 dilutes this away, but it is a different
failure mode: "found the right rows, misread the contents" is a very different problem
from "invented a row". Currently owners are exactly right on 38/40 documents (2
over-predicted) and dags on 40/40 — the model finds the rows, it misreads what is in
them.

### Structural checks (always printed)

Per run: how many predictions parsed, how many were missing, how many were missing
required top-level keys. **A document with no usable prediction is scored as a total
miss, not skipped** — dropping it would flatter a model that crashes.

---

## 6. "Is the difference real?"

At n=40, a three-document difference is several points and easily noise. Whenever you
pass two or more run directories, the scorer runs two tests against the first one
(the baseline).

**Paired bootstrap.** Resamples the 40 *documents* 10,000 times and reports a 95%
confidence interval on the mean per-document F1 difference. Paired matters: both runs
saw the same documents, so per-document difficulty cancels, making the interval far
tighter than comparing two independent means. The difference is called significant only
when the interval excludes zero.

**McNemar's exact test** does the same job for the binary exact-match outcome, using
only the documents where the two runs disagree.

Real output for our two adapters:

```
409img_4bit vs 87img_4bit
  mean per-doc F1 delta : +3.23 pts   95% CI [+1.27, +5.49]   -> SIGNIFICANT at n=40
  bootstrap p           : 0.0010
```

Read the interval, not just the point estimate. "+3.23" is the centre of a range that
runs from +1.27 to +5.49 — the gain is real, and its size is not well pinned down.

---

## 7. Provenance

Every report prints which model produced each number, read from the `_meta.json` that
`quick_eval.py` writes beside its predictions: model path, quantization, image
resolution, prompt SHA-256, and git SHA. A run directory without one is flagged
**"model unattributable"**.

This is not bureaucracy. Two runs are only comparable if they used the same prompt and
the same image resolution, and a silently edited prompt is the easiest way to produce a
number that means nothing. The prompt hash is in the report so you can check.

---

## 8. Running it

```bash
# score one run
uv run python scripts/score.py tmp/eval/409img_4bit

# compare runs; the FIRST directory is the baseline the others are tested against
uv run python scripts/score.py tmp/eval/base_4bit tmp/eval/87img_4bit tmp/eval/409img_4bit

# the full picture
uv run python scripts/score.py tmp/eval/*_4bit --per-field --strata \
    --dump-diffs tmp/eval/diffs --json outputs/evals/2026-08-30.json
```

Useful flags: `--gt` (ground-truth dir, defaults to `dataset/holdout_labels`),
`--strict-keys`, `--fold-digits`, `--min-support N` (hide fields with too few values to
be meaningful, default 5), `--bootstrap N`, `--dump-diffs DIR` (a per-document,
per-leaf diff report — the fastest way to see *what* the model got wrong).

To produce a prediction directory in the first place, use `scripts/quick_eval.py`
(local adapter) or `scripts/vllm_client.py` (deployed endpoint).

The `--json` payload is `{settings, n_docs, runs: [...], comparisons: [...]}`. Files
written before 2026-08-30 are a bare list equivalent to `runs`; readers should accept
both.

---

## 9. What this metric does *not* tell you

Be honest about these when quoting a number.

- **It is not a business metric.** 91.68 F1 does not mean 91.68% of documents are
  usable without correction. Per-field accuracy and row-count accuracy are closer to
  that question.
- **All values are weighted equally.** Getting `খতিয়ান নং` wrong probably matters more
  than getting one address wrong, but the metric does not know that. If some fields are
  business-critical, read them off the `--per-field` table individually.
- **Matching is exact after normalization.** A name off by one character scores the
  same as a name that is entirely wrong. There is no partial credit, no edit distance.
- **40 documents is thin.** Every interval on every report is limited by it. Differences
  smaller than roughly 2 points will not separate reliably.
- **The ground truth is not perfect.** Key spelling was inconsistent enough to cost
  ~0.7 F1 before it was normalized; other inconsistencies may remain. `--dump-diffs`
  output is worth reading before believing a field is "hard".
- **It says nothing about latency or cost.** See the deployment docs for those.

---

## 10. Where things live

| Path | What it is |
|---|---|
| `scripts/score.py` | The metric. Everything in this document is implemented here. |
| `scripts/quick_eval.py` | Runs an adapter over held-out images → prediction dir + `_meta.json`. Computes no accuracy. |
| `scripts/vllm_client.py` | Same, against a deployed vLLM endpoint. |
| `scripts/validate_labels.py` | Preflight: does every label parse. Gate this before training. |
| `scripts/normalize_labels.py` | Unwraps `[ {...} ]` label files to `{...}`. |
| `scripts/make_subsets.py` | Nested training subsets for a data-scaling curve. |
| `scripts/learning_curve.py` | Fits F1 vs training-set size; projects the return on more data. |
| `dataset/holdout_labels/` | The 40-document ground truth. Disjoint from training, asserted at train time. |
| `outputs/evals/` | Saved eval JSON, one file per scoring session. |
| `tmp/eval/<run>/` | Prediction dirs. Regenerable; not version-controlled. |

### Glossary

| Term | Meaning |
|---|---|
| **khatian** (খতিয়ান) | A land-record document; also its record number. |
| **dag** (দাগ) | A numbered plot of land. One khatian lists several. |
| **mouza** (মৌজা) | The revenue village a plot sits in. |
| **JL no.** (জে.এল. নং) | Jurisdiction List number — identifies the mouza. |
| **share** (অংশ) | An owner's fractional ownership, e.g. `০.৩৩৪`. |
| **leaf** | One `(path, value)` pair, the unit this metric counts. |
| **support** | How many non-empty ground-truth values a field has. Low support = a noisy F1. |
| **form variant** | Which of the two printed khatian layouts a document uses. They share no dag column codes. |
