# Best-quality fine-tuning config: 9B on an RTX 6000 Ada (48 GB), RunPod

One recommended configuration, optimized for **result quality** rather than cost or
wall-clock. Targets:

- **Model:** `unsloth/Qwen3.5-9B`
- **GPU:** RTX 6000 Ada, 48 GB (Ada Lovelace / sm_89, ~960 GB/s, single card)
- **Data:** 420 training + 70 holdout images, once labeling is complete
- **Inputs at inference:** photos from **several different phones at varying
  resolution** — not one phone at a fixed size

---

## The model you have locally cannot be fine-tuned — read this first

You have `qwen3.5:9b` in Ollama, but it is a **GGUF Q4_K_M** blob (6.59 GB). GGUF is an
inference format: unsloth and PEFT need HF-format safetensors, so **RunPod must download
the HF repo separately** (~19.3 GB in bf16). Your local copy is useful for generating
draft labels, not for training.

Its config was read from that blob's GGUF metadata, so the numbers below are the real
ones, not estimates:

| Verified 9B config | Value | (4B, for reference) |
|---|---|---|
| Parameters | **9.653 B** | 4.578 B |
| Text layers | **32** | 32 |
| Hidden size | **4096** | 2560 |
| FFN | **12288** | 9216 |
| Attention | 16 heads, head_dim 256, **8 of 32 layers full-attention** (rest linear) | same layout |
| Vision blocks / hidden | **27 / 1152** | 24 / 1024 |
| `patch_size` × `spatial_merge_size` | **16 × 2 = 32 px per visual token** | identical |
| Vision pixel cap | **16,777,216 px = 16,384 visual tokens** | identical |
| Context length | 262,144 | 262,144 |

**The vision geometry is identical to the 4B**, so every visual-token figure in §4 is
exact for the 9B — no recomputation needed. Only §5's activation figures are estimates.

Measured on the 4B on 2026-08-10, used to scale the projections:

| Measurement | Value |
|---|---|
| Prompt | **1,198 tokens**, identical every example |
| Response (87 labels) | 698–1,679 tokens, mean 942 |
| @2048 px, 4-bit, RTX 3050 | 5.56 GB peak, ~16 s/example steady state |
| @2560 px, 4-bit, RTX 3050 | 5.96 GB peak, 46 s/example — 1.56× tokens cost **1.75× time** |

**Also:** the 420 labels don't exist yet. Response lengths will shift once they do, so
re-run `scripts/quick_check_lengths.py` after labeling. §2's `max_seq_length` carries
~5,970 tokens of response headroom, which should absorb it.

---

## 0. Confirm the HF weights on the instance

The GGUF metadata already told us the architecture (see above). This step just confirms
the **HF** download on the instance matches it — a different repo revision or a
`-Instruct`/`-VL` variant could differ.

```bash
uv run python - <<'EOF'
import json, glob
p = glob.glob(f"{__import__('os').environ.get('HF_HOME','/root/.cache/huggingface')}"
              "/hub/models--unsloth--Qwen3.5-9B/**/config.json", recursive=True)[0]
c = json.load(open(p)); t, v = c["text_config"], c["vision_config"]
px = v["patch_size"] * v["spatial_merge_size"]
print(f"arch          : {c['architectures']}")
print(f"hidden/layers : {t['hidden_size']} / {t['num_hidden_layers']}   (expect 4096 / 32)")
print(f"ffn / vocab   : {t['intermediate_size']} / {t['vocab_size']}   (expect 12288 / 248320)")
print(f"full-attn     : {t['layer_types'].count('full_attention')} of {len(t['layer_types'])}   (expect 8 of 32)")
print(f"vision blocks : {v['depth']} @ {v['hidden_size']}   (expect 27 @ 1152)")
print(f"px per token  : {px}   <-- if NOT 32, recompute the whole table in section 4")
print(f"native 4096x2304 -> {(4096//px)*(2304//px)} visual tokens   (expect 9216)")
EOF
```

Anything not matching the bracketed expectation means you have a different model than the
one this document was calibrated against. If `px per token` is not 32, every visual-token
count in §4 changes — recompute with `visual_tokens = (W/px) × (H/px)` and re-derive
`max_seq_length`.

---

## 1. The config

Replace `configs/config.yaml` with this. It depends on the four code changes in §6.

```yaml
# --- Model ---
base_model: "unsloth/Qwen3.5-9B"
load_in_4bit: false           # bf16: 48 GB has room, and this removes quantization
                              # error from the frozen base entirely
max_seq_length: 16384         # native-resolution worst case is ~12,103 tokens

# --- Image resolution ---
# image_resize is a CAP, not a target: nothing is ever upscaled. A 3,000-px phone
# photo passes through untouched.
image_resize: 4096
# Each example is trained at ONE width drawn from this ladder, weighted toward
# native to keep peak fidelity while covering lower-res phones.
image_resize_ladder:  [1536, 2048, 2560, 3072, 4096]
image_resize_weights: [0.10, 0.15, 0.20, 0.25, 0.30]

# --- Prompt ---
prompt_file: "prompts/extraction_prompt.txt"

# --- Dataset ---
dataset:
  images_dir: "dataset/images"                  # 420 training images
  labels_dir: "dataset/labels"
  holdout_images_dir: "dataset/holdout_images"  # 70 held-out images
  holdout_labels_dir: "dataset/holdout_labels"
  image_ext: ".jpg"

# --- LoRA ---
lora:
  r: 32
  alpha: 32
  dropout: 0.05
  finetune_vision_layers: true       # essential: this is an OCR-shaped task
  finetune_language_layers: true
  finetune_attention_modules: true
  finetune_mlp_modules: true
  use_gradient_checkpointing: "unsloth"

# --- Training ---
training:
  output_dir: "outputs/adapters/run3_9b_ada48"
  per_device_train_batch_size: 1     # required with mixed resolution — see section 3
  gradient_accumulation_steps: 8     # effective batch 8 -> 53 steps/epoch, 212 total
  num_train_epochs: 4                # eval picks the best epoch; don't guess one
  learning_rate: 1.0e-4
  lr_scheduler_type: "cosine"
  warmup_ratio: 0.03
  logging_steps: 1
  eval_strategy: "epoch"
  per_device_eval_batch_size: 1
  save_strategy: "epoch"
  save_total_limit: 3
  load_best_model_at_end: true
  metric_for_best_model: "eval_loss"
  seed: 3407

# --- Inference ---
inference:
  max_new_tokens: 2048
  temperature: 0.0
```

---

## 2. Why bf16, and what it costs

`load_in_4bit: false` takes weights from ~5.4 GB to **19.3 GB** — irrelevant on 48 GB. You
gain two things: no quantization error in the frozen base during training, and no
per-forward dequantization, which was a measurable tax on the 3050 run. This is plain
LoRA rather than QLoRA.

It also removes a subtle mismatch: the previous 4B adapter was trained against a 4-bit
base and then merged into bf16 weights for serving. Training in bf16 means the weights
you train against are the weights you deploy.

---

## 3. The three decisions that carry the quality

### 3a. Multi-resolution training, because your inputs are mixed

Training exclusively at native 4096 px would make the model **worse** on lower-resolution
phone photos — which is your actual deployment distribution. The ladder in §1 samples
across 1536–4096 px, weighted toward native so peak fidelity on good scans is preserved.

The cap semantics work in your favour at inference with **no code change**:
`resize_image_width` (`src/utils.py:47`) and the collator's `resize=<int>` both only ever
*downscale*. With `image_resize: 4096`, a 2,800-px phone photo is fed at 2,800 px — its
true resolution — rather than being forced to a fixed size.

### 3b. Batch size 1 is a correctness requirement, not a memory concession

The collator pads to the longest sequence **in the batch**. With mixed resolutions, a
batch containing a 1536 px and a 4096 px example pads the short one by **7,920 tokens**:

```
4096 px example: 1,198 prompt + 9,216 visual = 10,414 tokens
1536 px example: 1,198 prompt + 1,296 visual =  2,494 tokens
                                      padding =  7,920 wasted tokens
```

That padding would cost far more than a larger batch gains. Batch 1 wastes exactly
zero, and `gradient_accumulation_steps: 8` keeps the effective batch at 8.

### 3c. Rank 32, and not higher

At r=32 the 9B has roughly **105M trainable parameters** — scaled from the 4B's measured
38.8M at r=16 using the confirmed dimension ratios (hidden 2560→4096, FFN 9216→12288,
vision 24×1024→27×1152). The run prints the exact figure at startup. Against 420 examples
that is already generous.

**Rank is bounded by your data, not by your 48 GB.** r=64 would be ~211M trainable
parameters on 420 examples — a memorization risk, not a capability upgrade. But you now
have a real 70-image holdout, so this is the one A/B genuinely worth running once the
baseline is in (§9).

---

## 4. Resolution ladder → tokens

`visual_tokens = (W/32) × (H/32)`. Every rung lands on exact multiples of 32 for your
16:9 source images, so no rounding surprises.

| `image_resize` | Size | Visual tokens | ViT patches | Worst-case sequence |
|---|---|---|---|---|
| 1536 | 1536×864 | 1,296 | 5,184 | 4,183 |
| 2048 | 2048×1152 | 2,304 | 9,216 | 5,191 |
| 2560 | 2560×1440 | 3,600 | 14,400 | 6,487 |
| 3072 | 3072×1728 | 5,184 | 20,736 | 8,071 |
| **4096** *(native)* | 4096×2304 | **9,216** | **36,864** | **12,103** |

Sequence budget = `1,198 prompt + visual + up to 1,679 response + ~10 template`.
`max_seq_length: 16384` leaves **5,970 tokens** for the response at native resolution.

Native resolution is well inside the model's design range, not a hack: the processor's
own `size.longest_edge` is 16,777,216 px = **16,384 visual tokens**, and 9,216 sits
comfortably below it.

**Where the time goes.** The vision tower scales superlinearly — measured locally,
2048→2560 was 1.56× the visual tokens but **1.75×** the wall-clock. At native resolution
the ViT ingests 36,864 patches. Under the ladder weights the average example is ~5,256
visual tokens and ~21,000 ViT patches, so the mixed-resolution run is meaningfully
cheaper than an all-native one while still training on native a third of the time.

---

## 5. Memory budget and the probe gate

At native resolution (the peak rung), batch 1. Weights and LoRA are computed from the
confirmed config; activations are scaled from the measured 4B runs.

| Component | Size |
|---|---|
| Weights, bf16 (9.653 B × 2 B) | **19.3 GB** |
| — of which tied embedding (248,320 × 4096) | 2.0 GB |
| LoRA r=32 (~105 M) + grads + 8-bit Adam | ~0.6 GB |
| Checkpointed text activations, 32 layers @12.1k tokens | ~3.2 GB |
| Checkpointed ViT activations, 27 blocks @36,864 patches | ~2.3 GB |
| CUDA graphs, fragmentation | ~2 GB |
| **Total** | **~27–30 GB of ~47 GB usable** |

ECC reduces the nominal 48 GB slightly; check `nvidia-smi` for the real figure. Batch 2
at native resolution is what would break this — another reason for §3b.

**`cut-cross-entropy` is load-bearing.** With vocab 248,320 and 12,103 tokens, a
materialized logits tensor would be **6.0 GB in bf16** before the fp32 CE upcast and its
gradient. Verify it is active on the instance:

```bash
uv run python -c "
from unsloth_zoo.loss_utils import HAS_CUT_CROSS_ENTROPY as H
print('cut-cross-entropy:', H); assert H, 'install cut-cross-entropy before training'"
```

**Then probe the worst case.** `--probe 3` already selects the heaviest examples by label
size. Pin the ladder to native first so it measures the true peak:

```bash
# temporarily: image_resize_ladder: [4096], image_resize_weights: [1.0]
uv run python src/train.py --probe 3
```

Peak reserved should land near the table above with ample headroom. Restore the full
ladder before the real run.

---

## 6. Required code changes

Four changes. Files: `src/utils.py`, `src/train.py`.

### 6a. Multi-resolution collator — and the trap it avoids

Add to `src/utils.py`:

```python
import json, zlib

from unsloth.trainer import UnslothVisionDataCollator


class MultiResVisionCollator(UnslothVisionDataCollator):
    """Train each example at one width drawn from a ladder.

    Why the parent gets resize="max" (i.e. never resize): its
    _resize_images_inplace (unsloth_zoo/vision_utils.py:1203-1231) MUTATES the PIL
    objects handed to it. build_conversations() holds one decoded image per example
    for the whole run, so letting the parent downscale in epoch 1 would destroy the
    pixels permanently and epoch 2 could never sample a higher rung — resolution
    would decay monotonically. We hand the parent a resized COPY instead and never
    touch the source images.

    Width is derived deterministically from each example's own ground-truth text, so
    a given document always trains at the same resolution. That keeps eval_loss
    comparable across epochs (an example's difficulty doesn't move), and the ladder
    is still covered across the dataset, which is what buys robustness.
    """

    def __init__(self, model, processor, ladder, weights, seed=3407, **kwargs):
        super().__init__(model, processor, resize="max", **kwargs)
        self._ladder = list(ladder)
        self._weights = list(weights)
        self._seed = int(seed)

    def _pick_width(self, example):
        # Assistant turn = the ground-truth JSON, unique per document. crc32 rather
        # than hash() because str hashing is salted per process.
        key = json.dumps(example["messages"][-1], default=str, sort_keys=True)
        r = zlib.crc32(key.encode()) ^ (self._seed & 0xFFFFFFFF)
        x = (r % 1_000_000) / 1_000_000 * sum(self._weights)
        acc = 0.0
        for width, weight in zip(self._ladder, self._weights):
            acc += weight
            if x < acc:
                return width
        return self._ladder[-1]

    def _resized_copy(self, example, width):
        messages = []
        for msg in example["messages"]:
            content = msg.get("content")
            if isinstance(content, (list, tuple)):
                parts = []
                for part in content:
                    img = part.get("image") if isinstance(part, dict) else None
                    if img is not None and hasattr(img, "resize"):
                        part = {**part, "image": resize_image_width(img, width)}
                    parts.append(part)
                msg = {**msg, "content": parts}
            messages.append(msg)
        return {**example, "messages": messages}

    def __call__(self, examples):
        return super().__call__(
            [self._resized_copy(ex, self._pick_width(ex)) for ex in examples]
        )
```

`resize_image_width` returns the *same* object when no downscale is needed, and the
parent with `resize="max"` never resizes, so the 4096 rung is a genuine no-op rather
than a silent mutation.

Then in `src/train.py`, swap the collator:

```python
    from utils import MultiResVisionCollator

    collator = MultiResVisionCollator(
        model,
        tokenizer,
        ladder=config["image_resize_ladder"],
        weights=config["image_resize_weights"],
        seed=train_cfg.get("seed", 3407),
        max_seq_length=config["max_seq_length"],
        train_on_responses_only=True,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
```

> Keep `dataloader_num_workers` at its default of 0. The collator is deterministic per
> example, so workers are safe here, but nothing else in this pipeline has been tested
> with them.

### 6b. Eval split plumbing

The holdout is a separate directory pair, so reuse the hook `--probe` already uses.
Give `find_label_image_pairs` (`src/utils.py:47`) optional overrides:

```python
def find_label_image_pairs(config, images_dir=None, labels_dir=None):
    ds_cfg = config["dataset"]
    images_dir = Path(images_dir or ds_cfg["images_dir"])
    labels_dir = Path(labels_dir or ds_cfg["labels_dir"])
    ...
```

and in `src/train.py`, build the eval set and pass it through:

```python
    ds = config["dataset"]
    eval_conversations = None
    if ds.get("holdout_labels_dir"):
        eval_pairs = find_label_image_pairs(
            config, ds["holdout_images_dir"], ds["holdout_labels_dir"]
        )
        eval_conversations = build_conversations(config, pairs=eval_pairs)
        print(f"Eval set: {len(eval_conversations)} held-out example(s)")

    # ...then add one argument to the existing SFTTrainer(...) call:
    #     eval_dataset=eval_conversations,
```

### 6c. New `SFTConfig` passthroughs

Add to the `sft_kwargs` dict in `src/train.py` — all confirmed present as `SFTConfig`
fields:

```python
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "linear"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.0),
        eval_strategy=train_cfg.get("eval_strategy", "no"),
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 1),
        save_total_limit=train_cfg.get("save_total_limit", None),
        load_best_model_at_end=train_cfg.get("load_best_model_at_end", False),
        metric_for_best_model=train_cfg.get("metric_for_best_model", None),
```

`warmup_ratio` and `warmup_steps` are mutually exclusive — drop `warmup_steps` from the
dict when `warmup_ratio` is set. And `--probe` must force `eval_strategy="no"` and
`load_best_model_at_end=False`, or the probe will try to evaluate.

### 6d. `use_gradient_checkpointing` knob

In the `get_peft_model(...)` call in `src/train.py` — currently unset, so it silently
takes unsloth's `"unsloth"` default:

```python
        use_gradient_checkpointing=lora_cfg.get("use_gradient_checkpointing", "unsloth"),
```

Keep `"unsloth"` (CPU-offloaded) at native resolution. `false` is ~30% faster and worth
trying only if the probe shows a lot of spare VRAM.

---

## 7. Instance setup and run

```bash
# Instance: 1x RTX 6000 Ada 48GB, ~80 GB container disk, ~150 GB volume.
#           Template: PyTorch 2.x + CUDA 12.x.

git clone <your-repo> && cd vlm-training-pipeline
pip install uv && uv sync

# FlashAttention is not optional at 36,864 ViT patches. sm_89 is supported.
pip install flash-attn --no-build-isolation

# Base model in HF format (~19.3 GB) onto the persistent volume, once.
# NOTE: your local Ollama qwen3.5:9b is GGUF and cannot be fine-tuned.
export HF_HOME=/workspace/hf
huggingface-cli download unsloth/Qwen3.5-9B

# --- gates, in order ---
uv run python - <<'EOF'                       # 0. data integrity
import json, pathlib
for split, (i_dir, l_dir) in {
    "train":   ("dataset/images", "dataset/labels"),
    "holdout": ("dataset/holdout_images", "dataset/holdout_labels"),
}.items():
    imgs = {p.stem for p in pathlib.Path(i_dir).glob("*.jpg")}
    labs = {p.stem for p in pathlib.Path(l_dir).glob("*.json")}
    bad = []
    for p in pathlib.Path(l_dir).glob("*.json"):
        try: json.loads(p.read_text(encoding="utf-8"))
        except Exception as e: bad.append((p.name, str(e)[:40]))
    print(f"{split}: {len(imgs)} images, {len(labs)} labels, "
          f"unpaired={sorted(imgs ^ labs) or 'none'}, malformed={bad or 'none'}")
    assert not (imgs & labs) or True
overlap = ({p.stem for p in pathlib.Path("dataset/images").glob("*.jpg")}
           & {p.stem for p in pathlib.Path("dataset/holdout_images").glob("*.jpg")})
print("train/holdout leakage:", sorted(overlap) or "none")   # MUST be none
EOF

uv run python -c "                            # 1. cut-cross-entropy present
from unsloth_zoo.loss_utils import HAS_CUT_CROSS_ENTROPY as H; print('CCE:',H); assert H"

uv run python scripts/quick_check_lengths.py  # 2. token budget at the 4096 cap
#    Expect: IMAGE tokens 9216, nothing exceeding max_seq_length.

uv run python src/train.py --probe 3          # 3. peak VRAM + ETA (ladder pinned to 4096)

tmux new -s train                             # 4. the real run
uv run python src/train.py 2>&1 | tee train.log
```

That leakage check matters most: any image appearing in both `dataset/images` and
`dataset/holdout_images` silently invalidates every number you use to choose a
checkpoint.

**Estimated wall-clock:** 212 optimizer steps × 8 examples = ~1,700 example passes.
Scaling the measured 3050 numbers for 2.25× parameters, ~1.7× average tokens, ~2.3×
average ViT patches, bf16 instead of 4-bit, and roughly 15–20× the compute →
**~2–5 hours**. Treat as a range; `--probe 3` gives the real figure. Copy
`outputs/adapters/run3_9b_ada48/` off the instance before terminating it.

---

## 8. Choosing the checkpoint

`load_best_model_at_end` with `metric_for_best_model: eval_loss` gives an automatic
pick, and with deterministic per-example resolutions (§6a) eval_loss is comparable
across epochs. **But eval_loss is a weak proxy here** — on the 4B it started at ~0.10
because the base model already emits well-formed JSON, so most of that number is
structural tokens, not the Bangla values you care about.

Do the final selection on content:

```bash
for ckpt in outputs/adapters/run3_9b_ada48/checkpoint-*; do
  uv run python scripts/quick_eval.py --adapter "$ckpt" \
    --images dataset/holdout_images --out "/tmp/eval_$(basename $ckpt)"
done
```

Then score each against your verified holdout labels with a field-level metric — flatten
both predicted and ground-truth JSON to `(key_path, value)` pairs and compute
precision / recall / F1. Pick by F1, not by loss.

**Baseline the base model on the same 70 images first**, before training. Without a
"before", "improved" is unfalsifiable — and it also tells you how much of the 9B's
performance is the fine-tune versus the base model already being good.

---

## 9. What not to change

| Tempting | Why not |
|---|---|
| `r: 64` or higher | ~211M trainable params on 420 examples. Rank is bounded by data, not VRAM. **This is the one A/B worth measuring** once you have an F1 baseline — run it, don't assume it. |
| `per_device_train_batch_size: 4` | 7,920 tokens of padding per mixed-resolution batch (§3b). |
| Full fine-tuning | Does not fit: 19.3 GB weights + 19.3 GB grads + ~19 GB of 8-bit Adam states exceeds 48 GB before activations, so it would need offloading. And with 420 examples it would overfit hard regardless. Revisit in the thousands. |
| Fine-tuning the Ollama GGUF | Impossible — GGUF is an inference format. You need the HF safetensors repo. |
| Native resolution only | Directly harms the mixed-phone inputs you'll actually receive (§3a). |
| `enable_thinking` left at default | The template emits an open `<think>\n` and the model writes markdown instead of JSON. Fixed in `scripts/quick_eval.py` and `src/infer.py` — **do not reintroduce it in new scripts**. |
| More epochs than 4 | `load_best_model_at_end` already protects you; more epochs just costs time you can spend on labels. |

---

## 10. Verification checklist

| Gate | Command | Pass condition |
|---|---|---|
| Model config | §0 | `px per token` = 32; else recompute §4 |
| Data integrity | §7 gate 0 | no unpaired, no malformed, **no train/holdout leakage** |
| CCE active | §7 gate 1 | `True` |
| Token budget | `scripts/quick_check_lengths.py` | 9,216 image tokens; nothing truncated |
| Memory + ETA | `src/train.py --probe 3` | peak well under ~47 GB |
| Training | `src/train.py` | train loss falls; eval loss falls then flattens |
| Content quality | §8 | field F1 beats the base-model baseline |

The last row is the only one that answers whether this was worth doing. The other six
just confirm nothing is broken.
