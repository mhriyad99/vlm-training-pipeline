# Production deployment: Khatian extractor on vLLM (24 GB GPU)

Serving the LoRA fine-tune of `unsloth/Qwen3.5-4B` from this repo as a production
JSON-extraction endpoint on a single **24 GB** GPU (L4 / A10G / L40S / RTX 4090 / A5000).

Built from the artifacts of the run that finished 2026-08-10:
`outputs/adapters/run1/` (final adapter, identical to `checkpoint-66`).

**Contents**
1. [Two non-negotiables](#1-two-non-negotiables)
2. [Build the serving artifact](#2-build-the-serving-artifact)
3. [Capacity planning for 24 GB](#3-capacity-planning-for-24-gb)
4. [Launch configuration](#4-launch-configuration)
5. [Guaranteeing parseable JSON](#5-guaranteeing-parseable-json)
6. [The client contract](#6-the-client-contract)
7. [Run it as a service](#7-run-it-as-a-service)
8. [Observability and health](#8-observability-and-health)
9. [Benchmark and tune](#9-benchmark-and-tune)
10. [Upgrades and rollback](#10-upgrades-and-rollback)
11. [Troubleshooting](#11-troubleshooting)
12. [Reference numbers](#12-reference-numbers)
13. [Before you call this production-ready](#13-before-you-call-this-production-ready)

---

## 1. Two non-negotiables

Both are specific to how this model was trained. Break either and you get a healthy
endpoint returning confidently wrong output — no error, no crash.

### 1a. Serve a *merged* model, never `--enable-lora`

Not a convenience choice. Two independent blockers:

- **The adapter modifies the vision tower.** Of its 688 LoRA tensors, **192 sit on
  `model.visual.blocks.*`** (`finetune_vision_layers: true` in `configs/config.yaml`).
  vLLM's LoRA support for vision-language models targets the *language* model; vision-tower
  LoRA is generally not applied. You would silently serve **72% of your fine-tune**.
- **`target_modules` is a regex string, not a list.** Unsloth wrote one
  `(?:.*?(?:vision|image|visual|patch|language|text).*?…)` pattern. PEFT resolves it; vLLM's
  LoRA config parsing expects a list of module names.

You serve exactly one fine-tune, so hot-swappable adapters buy you nothing here.

### 1b. `enable_thinking: false` on every single request

Qwen3.5's chat template emits an **open `<think>\n`** after the assistant header when
`add_generation_prompt=True`. Training rendered that turn as
`<|im_start|>assistant\n<think>\n\n</think>\n\n{json}` — an *empty, closed* block. Leave
thinking enabled and the model writes paragraphs of markdown analysis and never reaches the
JSON.

Enforce it in **two** places so a buggy client cannot bypass it:

- Per request: `"chat_template_kwargs": {"enable_thinking": false}`
- Server-side default: ship a chat template with thinking pre-disabled (§4).

---

## 2. Build the serving artifact

### 2a. Merge

Run from the repo root on the training box. CPU/RAM-bound, not GPU-bound: unsloth
dequantizes the 4-bit base, folds in all LoRA deltas, and shards to disk. Needs
**~10–18 GB free RAM and ~9 GB disk**; takes several minutes.

```bash
uv run python - <<'EOF'
from unsloth import FastVisionModel

model, processor = FastVisionModel.from_pretrained(
    "outputs/adapters/run1",
    load_in_4bit=True,
    max_seq_length=8096 + 2048,
)

# merged_16bit dequantizes the base to bf16 and folds in ALL LoRA deltas,
# vision tower included — the entire reason for merging.
model.save_pretrained_merged(
    "outputs/merged/khatian-qwen3_5-4b",
    processor,
    save_method="merged_16bit",
)
EOF
```

### 2b. Validate the artifact before it goes anywhere

```bash
ls outputs/merged/khatian-qwen3_5-4b/
du -sh outputs/merged/khatian-qwen3_5-4b/          # expect ~8-9 GB
test ! -e outputs/merged/khatian-qwen3_5-4b/adapter_config.json \
  && echo "OK: merged, not a LoRA dir" || echo "FAIL: merge fell back to LoRA"
```

Required: `config.json`, sharded `*.safetensors` + index, `preprocessor_config.json` (or
`processor_config.json`), tokenizer files, and **`chat_template.jinja`**. Without the chat
template, `/v1/chat/completions` cannot format requests:

```bash
cp outputs/adapters/run1/chat_template.jinja outputs/merged/khatian-qwen3_5-4b/
```

The presence of `adapter_config.json` means the merge silently fell back to saving LoRA —
you would be serving the **base model**. Treat that check as a build gate.

### 2c. Functional gate: prove the merge kept the fine-tune

The merged model is bf16 and won't fit an 8 GB training box, but you can load it in 4-bit
purely to confirm behaviour survived. A failed merge reverts to markdown reasoning — an
unmistakable tell.

```bash
uv run python scripts/quick_eval.py \
  --adapter outputs/merged/khatian-qwen3_5-4b \
  --out /tmp/merge_check --limit 1
```

Expect `1/1 produced parseable JSON`, closely matching
`dataset/holdout_labels/khatian_0127.json` (4-bit loading makes it not byte-identical).

### 2d. Ship it

**Bake the weights into the image or mount a pre-warmed volume.** Do not have production
pods download 9 GB from Hugging Face at boot — it turns every restart into a multi-minute
outage dependent on a third party.

```bash
uv run huggingface-cli upload <org>/khatian-qwen3_5-4b \
  outputs/merged/khatian-qwen3_5-4b --private
# then, once, on the host:
huggingface-cli download <org>/khatian-qwen3_5-4b --local-dir /srv/models/khatian
```

---

## 3. Capacity planning for 24 GB

This architecture is unusually cheap to serve at long context: **only 8 of 32 text layers
use full attention** (the other 24 are linear attention with a fixed-size recurrent state),
so the KV cache grows at a fraction of a normal 4B transformer's rate.

Derived from `config.json`:

| Component | Size |
|---|---|
| Weights (bf16) | 8.8 GB |
| KV cache — 8 full-attn layers × 4 KV heads × 256 head_dim × 2 × 2 B | **32 KB / token** |
| Recurrent state — 24 linear layers, fp32 (`mamba_ssm_dtype`) | **53 MB / sequence**, length-independent |
| Activations + CUDA graphs + fragmentation | ~2 GB |

Budget at `--gpu-memory-utilization 0.90` (≈21.6 GB usable): 8.8 weights + ~2 overhead
leaves **~11–13 GB for cache**.

| Per-sequence cost | Concurrency at ~13 GB |
|---|---|
| Typical request (3,516 in + ~950 out ≈ 4,500 tok) → **201 MB** | **~65 concurrent** |
| Worst case (full 8,192 tok) → **322 MB** | **~40 concurrent** |

Note the per-sequence 53 MB recurrent state is a **fixed floor** — at short contexts it
dominates, so raising `--max-num-seqs` past ~64 buys little.

vLLM prints its own figure at startup (`GPU KV cache size: N tokens`). Trust that over this
table and size `--max-num-seqs` from it.

### The prefix-caching win

Your prompt is **1,198 tokens and byte-identical on every request** — 34% of each 3,516-token
input. Because `src/utils.py:build_conversations` puts **text before image**, that prompt is a
common *prefix* across all requests and is therefore cacheable. (Had the image come first,
the prefix would diverge at token ~10 and cache nothing.) Prefix caching is on by default in
vLLM's V1 engine; make sure nothing disables it.

---

## 4. Launch configuration

```bash
vllm serve /srv/models/khatian \
  --served-model-name khatian \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --limit-mm-per-prompt '{"image": 1}' \
  --mm-processor-kwargs '{"max_pixels": 2359296}' \
  --gpu-memory-utilization 0.90 \
  --dtype bfloat16 \
  --api-key "$VLLM_API_KEY" \
  --host 0.0.0.0 --port 8000
```

| Flag | Why this value |
|---|---|
| `--max-model-len 8192` | Measured worst case 3,516 in + 1,679 out ≈ 5,200. Matches training's `max_seq_length`, leaves headroom. |
| `--max-num-seqs 64` | Near the ~65-concurrent ceiling from §3. Higher just queues and inflates p99. |
| `--mm-processor-kwargs '{"max_pixels": 2359296}'` | **Pins the training image size server-side.** 2359296 = 2048×1152. A 4096×2304 scan scales by √(2359296/9437184) = 0.5 → exactly 2048×1152 → 2,304 visual tokens, matching `image_resize: 2048`. Verified against the model's patch geometry (patch 16 × merge 2 = 32 px/token). |
| `--limit-mm-per-prompt '{"image": 1}'` | One document per request; bounds worst-case sequence length. |
| `--api-key` | Never expose an unauthenticated inference endpoint. Terminate TLS at a reverse proxy in front. |

**Pin the vLLM version** (`pip install vllm==X.Y.Z`, or a tagged image). Multimodal flag
syntax — `--limit-mm-per-prompt`, `--mm-processor-kwargs` — has changed shape across
releases; verify with `vllm serve --help` for your exact version and re-verify on upgrade.

### Architecture support is version-dependent — check first

`config.json` declares **`Qwen3_5ForConditionalGeneration`**, a recent architecture with the
hybrid attention layout above. Confirm before debugging anything else:

```bash
python - <<'EOF'
from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
print("supported:", "Qwen3_5ForConditionalGeneration" in archs)
EOF
```

`False` means upgrade vLLM. No flag works around a missing architecture.

### Pre-disable thinking server-side

Belt and braces for §1b — copy the template and hard-code the closed think block so a client
that forgets `chat_template_kwargs` still gets JSON:

```bash
sed 's/{%- if enable_thinking is defined and enable_thinking is false %}/{%- if true %}/' \
  /srv/models/khatian/chat_template.jinja > /srv/models/khatian/chat_template_nothink.jinja
# then add: --chat-template /srv/models/khatian/chat_template_nothink.jinja
```

Verify the rendered tail ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n` — that is
the exact training prefix.

---

## 5. Guaranteeing parseable JSON

vLLM's structured output constrains decoding to a grammar, which **eliminates the
parse-failure class entirely** rather than catching it downstream. For a JSON-extraction
service this is the highest-value production feature available.

Minimum — syntactic JSON guaranteed:

```json
"response_format": {"type": "json_object"}
```

Better — also require your eight top-level keys, while leaving the variable interiors free
(`metadata` keys are arbitrary Bangla labels; `headers`/`dags` counts vary per document, so
do **not** over-constrain them):

```json
"response_format": {
  "type": "json_schema",
  "json_schema": {
    "name": "khatian",
    "schema": {
      "type": "object",
      "properties": {
        "page":     {"type": "integer"},
        "table":    {"type": "integer"},
        "metadata": {"type": "object"},
        "headers":  {"type": "array", "items": {"type": "object"}},
        "owners":   {"type": "array", "items": {"type": "object"}},
        "dags":     {"type": "array", "items": {"type": "object"}},
        "remarks":  {"type": "array"},
        "summary":  {"type": "object"}
      },
      "required": ["page","table","metadata","headers","owners","dags","remarks","summary"],
      "additionalProperties": true
    }
  }
}
```

Requiring all eight keys matches the training distribution — every one of the 87 labels had
them, and all 6 holdout predictions produced them unprompted.

> Constrained decoding reshapes token probabilities. Run your holdout set with and without it
> and diff the outputs before enabling it globally. It should be a no-op on content here; confirm
> rather than assume.

---

## 6. The client contract

Three requirements carried over from training. Encode them in a shared client library, not in
each caller.

1. **`enable_thinking: false`** — §1b.
2. **Text before image** in the content array — matches `build_conversations`.
3. **Resize to 2048 px wide before upload** — §4 pins this server-side too, but resizing client-side
   cuts the payload ~4× (a 4096-wide JPEG is ~2.4 MB).

```python
"""Production client for the Khatian extraction endpoint."""
import base64, io, json, os
import requests
from PIL import Image

ENDPOINT = os.environ.get("KHATIAN_ENDPOINT", "http://localhost:8000/v1/chat/completions")
API_KEY  = os.environ["VLLM_API_KEY"]
MODEL    = "khatian"
PROMPT   = open("prompts/extraction_prompt.txt", encoding="utf-8").read().strip()
IMAGE_WIDTH = 2048          # MUST equal image_resize in configs/config.yaml

REQUIRED_KEYS = {"page","table","metadata","headers","owners","dags","remarks","summary"}


def encode(path, width=IMAGE_WIDTH):
    im = Image.open(path).convert("RGB")
    if im.width > width:                              # only ever downscale
        h = max(1, (im.height * width + im.width // 2) // im.width)
        im = im.resize((width, h), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def extract(image_path, timeout=120):
    payload = {
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},          # text FIRST
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{encode(image_path)}"}},
            ],
        }],
        "max_tokens": 2048,        # longest response measured: 1679
        "temperature": 0,          # extraction, not creative writing
        "seed": 3407,              # reproducible outputs
        "chat_template_kwargs": {"enable_thinking": False},   # NON-NEGOTIABLE
        "response_format": {"type": "json_object"},
    }
    r = requests.post(
        ENDPOINT, json=payload, timeout=timeout,
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    r.raise_for_status()
    body = r.json()
    text = body["choices"][0]["message"]["content"].strip()

    finish = body["choices"][0].get("finish_reason")
    if finish == "length":
        raise RuntimeError("hit max_tokens — JSON is truncated; raise max_tokens")

    if text.startswith("```"):                        # strip a fence if one appears
        text = "\n".join(text.splitlines()[1:])
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]

    data = json.loads(text)

    # Catch thinking-leakage and schema drift at the boundary, not in the warehouse.
    missing = REQUIRED_KEYS - set(data)
    if missing:
        raise ValueError(f"missing top-level keys {sorted(missing)} — check enable_thinking")
    return data
```

Smoke test:

```bash
curl -s -H "Authorization: Bearer $VLLM_API_KEY" \
  http://localhost:8000/v1/models | python -m json.tool
python -c "import client; print(client.extract('dataset/holdout_images/khatian_0127.jpg'))"
```

---

## 7. Run it as a service

Docker is the least surprising option — the official image pins CUDA and kernels to match
vLLM.

```yaml
# docker-compose.yml
services:
  khatian:
    image: vllm/vllm-openai:v0.11.0          # PIN this; do not use :latest
    runtime: nvidia
    ipc: host                                 # required: shared memory for the engine
    restart: unless-stopped
    ports: ["8000:8000"]
    volumes:
      - /srv/models/khatian:/model:ro
    environment:
      VLLM_API_KEY: ${VLLM_API_KEY}
    command: >
      --model /model
      --served-model-name khatian
      --max-model-len 8192
      --max-num-seqs 64
      --limit-mm-per-prompt {"image":1}
      --mm-processor-kwargs {"max_pixels":2359296}
      --gpu-memory-utilization 0.90
      --dtype bfloat16
      --api-key ${VLLM_API_KEY}
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 300s        # model load takes minutes; do not flap during warmup
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]
```

`start_period` matters: an 8.8 GB load plus CUDA graph capture takes minutes, and too-eager
health checks will restart-loop a server that is merely still booting.

Put a reverse proxy in front for TLS, request-size limits (base64 images are large — allow
~10 MB bodies), and rate limiting.

---

## 8. Observability and health

- `GET /health` — liveness, for the orchestrator.
- `GET /metrics` — Prometheus. Watch `vllm:num_requests_running`,
  `vllm:num_requests_waiting`, `vllm:time_to_first_token_seconds`,
  `vllm:e2e_request_latency_seconds`, and the prefix-cache hit rate.

**Alert on these three, which are specific to this workload:**

| Signal | Meaning |
|---|---|
| `finish_reason == "length"` rate rising | Outputs truncating mid-JSON — raise `max_tokens`, or the model is degenerating into repetition. |
| Missing-top-level-key rate > 0 | Thinking leaked back on, or a client bypassed `chat_template_kwargs`. |
| `num_requests_waiting` persistently > 0 | Past the ~65-concurrent ceiling; add a replica. |

Log the model artifact digest with every response so an output can always be traced to the
exact weights that produced it.

---

## 9. Benchmark and tune

Measure on your actual GPU; don't extrapolate from the RTX 3050 training numbers.

```bash
vllm bench serve \
  --backend openai-chat --model khatian \
  --endpoint /v1/chat/completions \
  --dataset-name random-mm \
  --num-prompts 200 --max-concurrency 32
```

Then tune in this order:

1. **`--max-num-seqs`** — raise until `time_to_first_token` degrades; §3 puts the useful
   ceiling near 64.
2. **`--max-num-batched-tokens`** — prefill is 3,516 tokens per request, so this governs how
   many prefills batch together and directly shapes TTFT.
3. **FP8 weights** (`--quantization fp8`, Ada/Hopper only) — roughly halves weight memory and
   can raise throughput materially. **Re-run your accuracy check before adopting**; this is a
   document-OCR task where small numeric errors matter.

For bulk backfills, skip HTTP entirely and use the offline `LLM` class with `llm.chat()` — it
batches far more aggressively than request-at-a-time serving.

---

## 10. Upgrades and rollback

Version the artifact directory, never mutate in place:

```
/srv/models/khatian-20260810-run1/     <- current
/srv/models/khatian-20260815-run2/     <- candidate
```

Deploy a new fine-tune by starting a second container on another port, running your holdout
comparison against it, and switching the proxy upstream only after it passes. Keep
`--served-model-name khatian` constant so clients never change. Rollback is a proxy switch
back to the previous directory.

Re-run §2b–2c gates on every new artifact. The merge fallback failure is silent and would
otherwise ship the base model to production.

---

## 11. Troubleshooting

| Symptom | Cause |
|---|---|
| Long markdown analysis, bullet lists, no JSON | `enable_thinking: false` missing. **By far the most likely failure.** |
| Valid JSON, Bangla values look invented | Image resolution mismatch — confirm `max_pixels: 2359296` and 2048-wide client-side. At full 4096 width the model sees 9,216 visual tokens vs the 2,304 it trained on. |
| Quality worse than local `quick_eval.py` | Serving base + `--enable-lora` instead of the merged model → vision-tower LoRA dropped (§1a). |
| Output truncated mid-JSON | `finish_reason == "length"`; raise `max_tokens`. |
| `ValueError: Model architectures [...] are not supported` | vLLM too old (§4). |
| `KeyError` / crash loading LoRA | Expected — `target_modules` is a regex. Merge instead. |
| OOM at startup | Lower `--gpu-memory-utilization` or `--max-model-len`; confirm nothing else shares the GPU. |
| Throughput far below §3 estimates | Prefix caching disabled, or a client sends the prompt *after* the image, destroying the shared prefix. |
| Health check restart-loops | `start_period` too short for an 8.8 GB load. |
| `400` chat-template errors | `chat_template.jinja` missing from the artifact (§2b). |

---

## 12. Reference numbers

| Quantity | Value |
|---|---|
| Base | `unsloth/Qwen3.5-4B` (`Qwen3_5ForConditionalGeneration`), bf16, 8.8 GB |
| Layers | 32 text = 8 full-attention + 24 linear-attention; 24-layer ViT |
| Adapter | LoRA r=16, α=16, 38,756,352 trainable (0.85%) |
| Vision-tower LoRA tensors | 192 of 688 — why merging is mandatory |
| Prompt | 1,198 tokens, identical every request (34% cacheable prefix) |
| Image | 2,304 visual tokens at 2048×1152 (32 px/token) |
| Total input | 3,516 tokens |
| Response | 698–1,679 tokens (mean 942) |
| KV cache | 32 KB/token + 53 MB/sequence fixed recurrent state |
| Concurrency @ 24 GB | ~65 typical, ~40 worst-case |
| Training | 87 examples, 3 epochs, 66 steps, ~2 h on an RTX 3050 |
| Holdout result | 6/6 parseable JSON, correct schema — **values unverified** |

---

## 13. Before you call this production-ready

Everything above makes the endpoint *reliable*. None of it makes it *correct*.

Accuracy was never measured. The holdout set has no verified ground truth; all 87 examples went
into training, so there is no held-out loss; and training loss started at ~0.10 because the base
model already emitted well-formed JSON — meaning the curve says almost nothing about whether
field values improved.

Do this before real documents depend on it:

1. Hand-verify the 6 predictions in `dataset/holdout_labels/` against their images. That gives
   you ground truth as a by-product.
2. Build a field-level metric — flattened key-path/value precision/recall/F1 — and run it
   against **both** the base and the fine-tuned model, so you know what the fine-tune bought.
3. Gate every future artifact on that metric, not on JSON parse rate.

Also note `dataset/labels/` is not uniformly shaped: at least one label is a JSON **list**
rather than an object. Harmless for training; any scoring script must normalize it.
