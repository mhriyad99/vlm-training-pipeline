# Merging the trained adapter into a standalone model for vLLM

Turns the LoRA adapter in `outputs/adapters/run1/` plus the `unsloth/Qwen3.5-4B` base into
one self-contained model directory that vLLM can serve directly.

This is the current test fine-tune — the run that finished 2026-08-10 (final adapter,
identical to `checkpoint-66`).

---

## Why merge instead of serving base + `--enable-lora`

Not a convenience choice. Two independent blockers, both verified against this adapter:

1. **The adapter modifies the vision tower.** Of its 688 LoRA tensors, **192 sit on
   `model.visual.blocks.*`** (`finetune_vision_layers: true`). vLLM's LoRA support for
   vision-language models targets the *language* model; vision-tower LoRA is generally not
   applied. You would silently serve 72% of your fine-tune — a working endpoint, quietly
   worse than your local results, with no error explaining why.
2. **`target_modules` is a regex string, not a list.** Unsloth wrote a single
   `(?:.*?(?:vision|image|visual|patch|language|text).*?…)` pattern. PEFT resolves it;
   vLLM's LoRA config parsing expects a list of module names.

Merging sidesteps both, and you only serve one fine-tune anyway.

---

## Prerequisites

| Requirement | Your machine | Status |
|---|---|---|
| Adapter | `outputs/adapters/run1/adapter_model.safetensors`, 148 MB | present |
| Base model | `~/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B`, 8.8 GB | present |
| Free disk | ~9 GB needed | 564 GB free |
| Free RAM | ~10–18 GB (holds a dequantized bf16 copy while sharding to disk) | 18 GB of 31 available |
| GPU | Only needed to load in 4-bit; 7.6 GB is enough | fine |

**Free some RAM first.** 11 GB of your 31 is already in use (browser, IDEs). The merge is
RAM-bound, not GPU-bound — close what you can before starting.

---

## Step 0 — stop git from tracking 9 GB

`outputs/` is **not** in `.gitignore`, so the merged model would show up in `git status` and
could be committed by accident.

```bash
cd /home/mhriyad99/workstation/vlm-training-pipeline
echo "outputs/merged/" >> .gitignore
```

---

## Step 1 — merge

```bash
uv run python - <<'EOF'
from unsloth import FastVisionModel

# Load exactly as inference does. 4-bit is the only option on a 7.6 GB card,
# and it is also the right choice here — see "A note on fidelity" below.
model, processor = FastVisionModel.from_pretrained(
    "outputs/adapters/run1",
    load_in_4bit=True,
    max_seq_length=8096 + 2048,
)

# merged_16bit dequantizes the base to bf16 and folds in ALL LoRA deltas,
# including the 192 vision-tower tensors vLLM's LoRA path would drop.
model.save_pretrained_merged(
    "outputs/merged/khatian-qwen3_5-4b",
    processor,                       # 2nd positional arg = tokenizer/processor
    save_method="merged_16bit",
)
print("merged -> outputs/merged/khatian-qwen3_5-4b")
EOF
```

Takes several minutes and writes ~9 GB.

To merge a different epoch instead of the final one, point at a checkpoint —
`outputs/adapters/run1/checkpoint-44` is end of epoch 2, `checkpoint-22` end of epoch 1.
Each contains its own `adapter_config.json` and tokenizer files, so any of them merges
standalone.

---

## Step 2 — validate the artifact

```bash
cd outputs/merged/khatian-qwen3_5-4b
ls; du -sh .
test ! -e adapter_config.json && echo "OK: merged"        || echo "FAIL: still a LoRA dir"
test   -e chat_template.jinja && echo "OK: chat template" || echo "MISSING chat template"
cd -
```

Expect **~8–9 GB**, plus `config.json`, sharded `*.safetensors` with an index, and tokenizer
files.

**Treat `adapter_config.json` being present as a hard failure.** It means the merge silently
fell back to saving LoRA, and you would deploy the base model with no fine-tune at all.

Then backfill any processor files the save omitted (`-n` won't overwrite):

```bash
M=outputs/merged/khatian-qwen3_5-4b
B=/home/mhriyad99/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B

cp -n outputs/adapters/run1/chat_template.jinja $M/ 2>/dev/null
for f in preprocessor_config.json video_preprocessor_config.json \
         special_tokens_map.json added_tokens.json vocab.json merges.txt; do
  cp -n $B/$f $M/ 2>/dev/null
done
ls $M
```

vLLM builds the image processor from these. A missing `preprocessor_config.json` is a common
cause of load failures, and a missing `chat_template.jinja` breaks
`/v1/chat/completions` outright.

---

## Step 3 — prove the merge kept the fine-tune

The step that actually catches a bad merge. Load the merged model in 4-bit and run the
existing eval script against it:

```bash
uv run python scripts/quick_eval.py \
  --adapter outputs/merged/khatian-qwen3_5-4b \
  --out /home/mhriyad99/workstation/vlm-training-pipeline/tmp/merge_check --limit 2
```

**Pass:** `2/2 produced parseable JSON`, in your schema.

**Fail:** verbose markdown analysis instead of JSON. That is base-model behaviour, and means
the fine-tune did not survive the merge.

Compare against the pre-merge predictions:

```bash
diff <(python -m json.tool /tmp/merge_check/khatian_0127.json) \
     <(python -m json.tool dataset/holdout_labels/khatian_0127.json) | head -20
```

Small value differences are expected — 4-bit loading of a bf16 merge is not bit-identical to
the original 4-bit adapter run. What you are checking is that the structure and the bulk of
the extracted values match.

---

## Step 4 — get it to a GPU that can serve it

**You cannot serve this locally.** 8.8 GB of bf16 weights will not fit in 7.6 GB, and vLLM
does not quantize by default. 4-bit QLoRA is what made *training* fit; serving has no
equivalent trick. You need ≥16 GB VRAM.

```bash
uv run huggingface-cli upload <your-user>/khatian-qwen3_5-4b \
  outputs/merged/khatian-qwen3_5-4b --private
```

Then follow **`DEPLOY_VLLM.md` §3 onward** — architecture support check, launch flags, and
the two settings that decide whether output is usable at all:

- `chat_template_kwargs: {"enable_thinking": false}` on every request
- `--mm-processor-kwargs '{"max_pixels": 2359296}'` to pin the training image size

---

## A note on fidelity

Merging from a 4-bit load bakes the **dequantized** base into the merged weights rather than
the pristine bf16 base. That sounds like a downside, but it is the more faithful choice here:

- The adapter was **trained** against the 4-bit base.
- `scripts/quick_eval.py` **validated** it against the 4-bit base — that is where the 6/6
  parseable-JSON result came from.

Merging this way preserves that same relationship. Merging into the pristine bf16 base would
hand the adapter a base it was never tuned to correct. Either is defensible and the practical
difference is small; Step 3 is what tells you the result is sound.

If you ever do want the pristine-bf16 variant, it needs a CPU-side merge with plain
`transformers` + `peft` (`merge_and_unload`) because the bf16 base won't fit on this GPU —
and you should re-run Step 3 on it before trusting it.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `adapter_config.json` present in the merged dir | Merge fell back to saving LoRA. Re-run Step 1; check for an exception in the output. |
| Merged dir is ~150 MB, not ~9 GB | Same as above — that's the adapter alone. |
| OOM / killed during merge | RAM, not VRAM. Close browser/IDEs; 11 GB was already in use. |
| Step 3 emits markdown prose, not JSON | Either the merge failed, or a new script forgot `enable_thinking=False`. `quick_eval.py` already sets it. |
| Step 3 output is valid JSON but values look invented | Image resolution mismatch — `quick_eval.py` reads `image_resize` from the config; confirm it is still 2048. |
| vLLM: `400` chat template error | `chat_template.jinja` missing from the merged dir (Step 2 backfill). |
| vLLM: processor/image-processor load error | `preprocessor_config.json` missing (Step 2 backfill). |
| vLLM: architecture not supported | vLLM too old for `Qwen3_5ForConditionalGeneration`; see `DEPLOY_VLLM.md` §3. |

---

## What this does and does not establish

A successful merge plus Step 3 proves the fine-tune survived and the artifact is
deployable. It says nothing about whether the extracted Bangla **values** are correct —
that was never measured. The 6 holdout predictions in `dataset/holdout_labels/` have no
verified ground truth, and training loss started at ~0.10 because the base model already
emitted well-formed JSON.

Before real documents depend on this, hand-verify a few of those predictions against their
images and turn them into a field-level accuracy check (flattened key-path/value
precision/recall/F1), run against both the base and merged models.
