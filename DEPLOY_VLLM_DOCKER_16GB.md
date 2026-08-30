server ssh: ssh root@192.168.2.35

model path: /srv/models/khatian

**Live deployment as of 2026-08-13 — Tesla T4 (sm_75), running:**

| | |
|---|---|
| Container | `khatian`, `vllm/vllm-openai:v0.19.1`, `--restart unless-stopped` |
| Local endpoint | `http://127.0.0.1:8001` (host port 8000 is taken by an unrelated gunicorn service) |
| Public endpoint | `http://43.229.15.12/khatian/` via the `embed_gateway` nginx container — see §10a |
| vLLM API key | `/root/khatian_restore/api_key.txt` (internal only; never leaves the host) |
| Gateway API key | `/root/khatian_restore/gateway_key.txt` (this is what clients send) |
| Rollback artifacts | `/root/khatian_restore/` — original `daemon.json`, `config.toml`, `nginx.conf`, stopped-container inspects |
| Measured throughput | **~23 tok/s decode, ~35–38 s per document** (884 output tokens) |

# Soft deployment: Khatian extractor on vLLM via Docker (16 GB GPU)

A follow-this-top-to-bottom guide for putting the merged model from `MERGE_ADAPTER.md`
behind an HTTP endpoint on a **single 16 GB GPU**, and calling it with a document image.

**Soft deployment** means: one container, one GPU, no TLS, no replicas, no autoscaling —
enough to send real documents through and judge the results. For the production concerns
(TLS, metrics, alerting, rollback, capacity at 24 GB) see `DEPLOY_VLLM.md`.

Artifact this was written against — `outputs/merged/khatian-qwen3_5-4b`, merged 2026-08-12:

| | |
|---|---|
| Size on disk | **9.32 GB**, 2 safetensors shards |
| Tensors | 738 total — 297 vision tower, 15 MTP head |
| Architecture | `Qwen3_5ForConditionalGeneration`, bf16 |
| Text layers | 32 = 8 full-attention + 24 linear-attention (gated delta) |

**Contents**
1. [Check your GPU first](#1-check-your-gpu-first) — includes the measured T4 verdict
2. [Prepare the server](#2-prepare-the-server) — **2e covers the 32.4 GB disk trap**
3. [Get the weights onto the server](#3-get-the-weights-onto-the-server)
4. [Pull vLLM and probe support](#4-pull-vllm-and-probe-support)
5. [Disable thinking server-side](#5-disable-thinking-server-side)
6. [Launch](#6-launch) — 6a sm_86+, **6b Tesla T4 (what is running)**
7. [Confirm it booted correctly](#7-confirm-it-booted-correctly)
8. [Talk to it](#8-talk-to-it)
9. [The soft-launch acceptance gate](#9-the-soft-launch-acceptance-gate)
10. [Day-2 basics](#10-day-2-basics)
10a. [Public access through the nginx gateway](#10a-public-access-through-the-nginx-gateway) — **API keys live here**
11. [Optional: speed and memory knobs](#11-optional-speed-and-memory-knobs)
12. [Troubleshooting](#12-troubleshooting)
13. [What this does not establish](#13-what-this-does-not-establish)

---

## 1. Check your GPU first

The model needs **compute capability 8.0 or newer** (Ampere and up). Check on the server:

```bash
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
```

| Compute cap | Verdict |
|---|---|
| **8.0+** (A4000, A5000, A10, L4, RTX 30xx/40xx/50xx, RTX 6000 Ada) | Good — proceed with §6a |
| **7.5** (T4) | **Works, with three mandatory flags** — see §6b. Measured on this box |
| **7.0** (V100) | Untested here. No bf16, and no vision-tower path verified |

### Turing (T4, sm_75) — measured, not theoretical

An earlier revision of this document said T4 was unusable. **That was wrong on the second
point, and the correction matters**, so here is what was actually measured on
`192.168.2.35` with `vllm/vllm-openai:v0.19.1`:

- **No bf16 — real, unavoidable, and still the open risk.** vLLM logs
  `Casting torch.bfloat16 to torch.float16` and serves fp16. fp16 has far narrower dynamic
  range than the bf16 the model was trained in, and **you still have no accuracy metric that
  would detect the resulting degradation** (§13). This is the reason to prefer sm_86 if you
  have the choice — not the vision tower.
- **The vision tower is fixable.** vLLM's Qwen3-VL-family vision tower accepts `FLASH_ATTN`,
  `TORCH_SDPA`, or `ROCM_AITER_FA`. FlashAttention requires sm_80+, so auto-selection fails
  on sm_75 — but `TORCH_SDPA` runs fine on Turing and vLLM 0.19.1 exposes
  **`--mm-encoder-attn-backend TORCH_SDPA`** to force it. With that flag the tower loads and
  serves. Logged confirmation:
  `Using backend AttentionBackendEnum.TORCH_SDPA for vit attention`.
- **The language model falls back on its own.** You will see a red-herring line,
  `ERROR ... Cannot use FA version 2 ... compute capability >= 8`. It is not fatal: vLLM
  then logs `Using FLASHINFER attention backend out of potential backends:
  ['FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION']` and continues.
- **The gated-delta (linear-attention) layers work.** The Triton `fla` kernels run on sm_75.
  They emit a benign `UserWarning: Input tensor shape suggests potential format mismatch`
  during the profiling run, which is a shape heuristic firing on dummy input, not an error.
- **`--enforce-eager` is mandatory**, but the "roughly 10 tok/s" figure quoted from
  [vllm#29743](https://github.com/vllm-project/vllm/issues/29743) did not hold.
  **Measured: 23.3 tok/s decode, 884 output tokens in 38 s** end to end including prefill of
  a 2.17 MP image. Budget ~35–60 s per document.

If you can get 24 GB (L4 / A10G), use `DEPLOY_VLLM.md` instead — more headroom, higher
concurrency, and no fp16 cast.

---

## 2. Prepare the server

Assumes Ubuntu with root. **If this is a RunPod pod**, you are already inside a container
and cannot nest Docker — skip to the note at the end of this section.

**2a. Confirm the driver.** Needs to be recent enough for CUDA 12.8+.

```bash
nvidia-smi
```

**2b. Install Docker.**

```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker "$USER"      # then log out and back in to drop the sudo
```

**2c. Install the NVIDIA Container Toolkit.** This is what makes `--gpus all` work.

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**2d. Verify the GPU is visible from inside a container.** This one line is the whole gate —
if it prints your GPU, vLLM will work.

```bash
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

**2e. Check disk where Docker actually stores images — this bit us.** The vLLM image is
**32.4 GB extracted**. `df -h /` is not the number that matters:

```bash
docker info | grep -i "docker root dir"      # e.g. /var/lib/docker
df -h /var/lib/docker /var/lib/containerd     # both must have 40 GB+
```

On Docker 28+/29 with the **containerd image store**, layers live in `/var/lib/containerd`,
*not* `/var/lib/docker` — on this box `/var/lib/docker` was only 69 MB while
`/var/lib/containerd` held 11 GB. If `/var` is its own LVM volume (Ubuntu's default
server layout), the pull dies partway through with:

```
failed to extract layer ... : write /var/lib/.../libnccl_static.a: no space left on device
```

If the volume group has no free extents (`vgs` → `VFree 0`) you cannot grow `/var`, and ext4
cannot shrink online. Relocate both storage roots to a filesystem that has room:

```bash
systemctl stop docker.socket docker containerd
mkdir -p /srv/containerd /srv/docker
rsync -aHAX --numeric-ids /var/lib/containerd/ /srv/containerd/     # the big one
rsync -aHAX --numeric-ids /var/lib/docker/     /srv/docker/

sed -i 's|#root = "/var/lib/containerd"|root = "/srv/containerd"|' /etc/containerd/config.toml
# MERGE into daemon.json - do not overwrite it, nvidia-ctk put the runtime block there
python3 - <<'EOF'
import json; p="/etc/docker/daemon.json"; d=json.load(open(p))
d["data-root"]="/srv/docker"; json.dump(d, open(p,"w"), indent=4)
EOF

systemctl start containerd docker
docker info | grep -i "docker root dir"       # -> /srv/docker
docker images                                  # all images must still be listed
docker run --rm --gpus all --entrypoint nvidia-smi <any-existing-image>   # GPU still works
```

Keep the old `/var/lib/{docker,containerd}` until the server is proven, then delete them.
Restarting the daemon **restarts every container with a restart policy**, including ones
that were deliberately stopped weeks ago — check `docker ps` afterwards.

> **On a RunPod pod instead:** skip 2b–2d and install vLLM directly into the pod
> (`pip install vllm==0.19.1`), then replace every `docker run ...` below with the
> equivalent `vllm serve` command — the flags are identical. RunPod's own vLLM template
> also works; point it at your private HF repo from §3 and set the same flags.

---

## 3. Get the weights onto the server

9.32 GB has to cross the network once. Do it to a **host path**, not into the container, and
never make the container download at boot — that turns every restart into a multi-minute
outage that depends on a third party being up.

Two ways. **Which one depends on how many times you will do this, not on speed:**

| | Use when |
|---|---|
| **A. Direct over SSH** | One server, or a box you keep. Fastest wall-clock: your uplink is the bottleneck either way, and this uses it once instead of twice |
| **B. Via Hugging Face** | Ephemeral servers (RunPod pods you destroy and recreate). Costs one upload, after which any new box pulls it in minutes at datacenter speed |

Your uplink sets the floor for both: 9.32 GB is ~25 min at 50 Mbps, ~2 h at 10 Mbps.

### Option A — rsync straight from this machine

```bash
sudo mkdir -p /srv/models/khatian && sudo chown "$USER" /srv/models   # on the server

# from the repo root, locally. Note the trailing slashes on BOTH paths.
rsync -avP outputs/merged/khatian-qwen3_5-4b/ user@server:/srv/models/khatian/
```

- `-P` is `--partial --progress`: shows a progress bar and **resumes** if the link drops. Re-run
  the identical command to continue — do not start over.
- **Skip `-z`.** safetensors are dense binary; compression burns CPU for nothing.
- Custom SSH port or key (RunPod, most VPS providers):
  `-e 'ssh -p 12345 -i ~/.ssh/id_ed25519'`
- Need your connection for other things meanwhile: `--bwlimit=5000` (KB/s).

`scp -r` also works but has no resume, which makes it a poor choice for 9 GB. If the server has
no SSH at all, RunPod's `runpodctl send outputs/merged/khatian-qwen3_5-4b` gives a one-time
code you redeem with `runpodctl receive <code>` in the pod's web terminal.

### Option B — via Hugging Face

Note it is `hf`, not `huggingface-cli` — huggingface-hub v1 renamed the CLI.

```bash
# locally
uv run hf upload <your-user>/khatian-qwen3_5-4b \
  outputs/merged/khatian-qwen3_5-4b --private

# on the server, once
pip install -U huggingface_hub
hf auth login                        # private repo needs a token
sudo mkdir -p /srv/models && sudo chown "$USER" /srv/models
hf download <your-user>/khatian-qwen3_5-4b --local-dir /srv/models/khatian
```

Both `hf upload` and `hf download` resume, so an interrupted transfer is not a restart.

### Verify what landed — do this either way

These are build gates, not formalities. A present `adapter_config.json` means the merge
silently fell back to saving LoRA and you would be serving the **base model** with no
fine-tune at all. A short `du -sh` means a truncated transfer.

```bash
cd /srv/models/khatian
du -sh .                                                     # expect ~8.7 GiB / 9.3 GB
test ! -e adapter_config.json && echo "OK: merged"           || echo "FAIL: this is a LoRA dir"
test   -e chat_template.jinja && echo "OK: chat template"    || echo "FAIL: /v1/chat/completions will 400"
test   -e preprocessor_config.json && echo "OK: image proc"  || echo "FAIL: processor won't load"
python3 -c "import json;print(json.load(open('config.json'))['architectures'])"
```

Expect `['Qwen3_5ForConditionalGeneration']`.

---

## 4. Pull vLLM and probe support

Qwen3.5 needs **vLLM ≥ 0.17.0**. Latest at time of writing is **0.19.1** (2026-04-18).
Pin an exact tag — never `:latest`. Multimodal flag syntax has changed shape across releases.

```bash
docker pull vllm/vllm-openai:v0.19.1
```

Confirm the architecture is registered before spending time on anything else. No flag works
around a missing architecture:

```bash
docker run --rm --gpus all --entrypoint python3 vllm/vllm-openai:v0.19.1 -c \
  "from vllm.model_executor.models.registry import ModelRegistry as R; \
   print('Qwen3_5ForConditionalGeneration' in R.get_supported_archs())"
```

`False` → use a newer tag. On this box it printed `True`.

**Reading the flag list.** Two traps. First, `--help` builds its parser from a live device,
so **without `--gpus all` it crashes** with `RuntimeError: Failed to infer device type`.
Second, plain `--help` in 0.19.1 is a 79-line summary, not the flag list — you need
`--help=all` (1483 lines):

```bash
docker run --rm --gpus all --entrypoint vllm vllm/vllm-openai:v0.19.1 \
  serve --help=all > vllm_help.txt
grep -nE '^\s*--(mm-encoder-attn-backend|attention-backend|mamba-ssm-cache-dtype)' vllm_help.txt
```

`--help=<section>` and `--help=<flag>` also work. Confirm a backend name is valid for your
build before passing it — the accepted set is an enum, and a wrong name fails at startup:

```bash
docker run --rm --gpus all --entrypoint python3 vllm/vllm-openai:v0.19.1 -c \
  "from vllm.v1.attention.backends.registry import AttentionBackendEnum as E; \
   print(sorted(m.name for m in E))"
```

Verified present in 0.19.1: `TORCH_SDPA`, `FLASHINFER`, `TRITON_ATTN`, `FLEX_ATTENTION`.

---

## 5. Disable thinking server-side

The single most likely way this deployment goes wrong. `chat_template.jinja` line 152 emits an
**open `<think>\n`** after the assistant header unless told otherwise:

```jinja
{%- if enable_thinking is defined and enable_thinking is false %}
    {{- '<think>\n\n</think>\n\n' }}
{%- else %}
    {{- '<think>\n' }}
{%- endif %}
```

Training rendered every assistant turn as
`<|im_start|>assistant\n<think>\n\n</think>\n\n{json}` — an **empty, closed** block. Leave
thinking enabled and the model writes paragraphs of markdown analysis and never reaches the
JSON. No error, no crash, just unusable output.

Clients must send `chat_template_kwargs: {"enable_thinking": false}` on every request (§8).
Do it on the server too, so one forgetful client cannot break extraction:

```bash
sed 's/{%- if enable_thinking is defined and enable_thinking is false %}/{%- if true %}/' \
  /srv/models/khatian/chat_template.jinja \
  > /srv/models/khatian/chat_template_nothink.jinja

diff /srv/models/khatian/chat_template.jinja \
     /srv/models/khatian/chat_template_nothink.jinja    # expect exactly 1 changed line
```

---

## 6. Launch

### Memory budget for 16 GB

Why the flags are what they are. The 24 GB doc's `--max-num-seqs 64` is wrong here.

| | |
|---|---|
| Weights (bf16, incl. MTP head) | 9.3 GB |
| Non-torch overhead + activations + CUDA graphs | ~1.8 GB |
| **Left for cache at `--gpu-memory-utilization 0.92`** (≈14.7 GB usable) | **~3.5 GB** |

Per-sequence cost is unusual for a 4B model, because only 8 of 32 text layers use full
attention — the other 24 keep a fixed-size recurrent state instead of a growing KV cache:

| | |
|---|---|
| KV cache — 8 layers × 4 KV heads × 256 head_dim × 2 × 2 B | **32 KB / token** |
| Gated-delta state, fp32 (`mamba_ssm_dtype`) | **~53 MB / sequence**, length-independent |
| Typical request (3,516 in + ~950 out ≈ 4,500 tok) | 144 + 53 = **~197 MB** → ~18 concurrent |
| Worst case (full 8,192 tok) | 262 + 53 = **~315 MB** → ~11 concurrent |

`--max-num-seqs 8` for the soft launch: comfortably inside the worst case, and the 53 MB
fixed floor per sequence means raising it buys much less than it would on a normal 4B.

**Measured on the T4 (15360 MiB, `--gpu-memory-utilization 0.90`, `--enforce-eager`):**

| | |
|---|---|
| Weights, fp16 | **8.61 GiB** (vLLM's own `Model loading took` figure) |
| Available KV cache | **3.62 GiB** = 29,568 tokens |
| Reported max concurrency @ 8,192 tok | **11.79x** |
| Total VRAM held while serving | **~13.9 GiB of 15.0 GiB** |

The T4 has 15360 MiB, ~1 GiB *less* than a 16376 MiB A4000, but `--enforce-eager` hands back
roughly the same amount by skipping CUDA graph capture — so the cache lands at 3.62 GiB,
essentially the same as the sm_86 estimate above. Turing costs you speed and bf16, not cache.

> **This leaves ~920 MiB free — not enough to co-host anything.** On this box the
> `prod_embed` (2082 MiB) and `prod_image_embed` (1330 MiB) containers had to be stopped
> before launch and **cannot be restarted while khatian runs at 0.90**. To co-host, drop to
> `--gpu-memory-utilization 0.68`, which leaves roughly 1 GiB of cache (~3 concurrent
> requests) — and re-run §9 afterwards, since a smaller cache changes scheduling, not
> numerics. `docker start prod_embed prod_image_embed` restores them.

### 6a. The command — sm_86+ (A4000 and friends)

```bash
export VLLM_API_KEY="$(openssl rand -hex 24)"     # save this; clients need it
echo "$VLLM_API_KEY"

docker run -d --name khatian \
  --gpus all --ipc=host --restart unless-stopped \
  -p 8000:8000 \
  -v /srv/models/khatian:/model:ro \
  vllm/vllm-openai:v0.19.1 \
  --model /model \
  --served-model-name khatian \
  --chat-template /model/chat_template_nothink.jinja \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --limit-mm-per-prompt '{"image":1}' \
  --mm-processor-kwargs '{"max_pixels":2359296}' \
  --gpu-memory-utilization 0.92 \
  --dtype bfloat16 \
  --api-key "$VLLM_API_KEY" \
  --host 0.0.0.0 --port 8000
```

### 6b. The command — Tesla T4 (sm_75). This is what is running

Four differences from 6a, each forced by Turing. **Check the host port is free first** —
on this box `8000` was already held by an unrelated `gunicorn`, which fails the run with
`failed to bind host port 127.0.0.1:8000/tcp: address already in use`:

```bash
ss -tlnp | grep -E ':8000\b'                    # -> pick another host port if occupied
```

```bash
VLLM_API_KEY="$(openssl rand -hex 24)"
mkdir -p /root/khatian_restore
echo "$VLLM_API_KEY" > /root/khatian_restore/api_key.txt
chmod 600 /root/khatian_restore/api_key.txt

docker run -d --name khatian \
  --gpus all --ipc=host --restart unless-stopped \
  -p 127.0.0.1:8001:8000 \
  -v /srv/models/khatian:/model:ro \
  vllm/vllm-openai:v0.19.1 \
  --model /model \
  --served-model-name khatian \
  --chat-template /model/chat_template_nothink.jinja \
  --dtype float16 \
  --mm-encoder-attn-backend TORCH_SDPA \
  --enforce-eager \
  --mamba-ssm-cache-dtype float32 \
  --max-model-len 8192 \
  --max-num-seqs 4 \
  --limit-mm-per-prompt '{"image":1}' \
  --mm-processor-kwargs '{"max_pixels":2359296}' \
  --gpu-memory-utilization 0.90 \
  --api-key "$VLLM_API_KEY" \
  --host 0.0.0.0 --port 8000
```

| T4-only flag | Why |
|---|---|
| `--dtype float16` | sm_75 has no bf16. Omit it and vLLM casts anyway, but be explicit so the fp16 risk is visible in the command. |
| `--mm-encoder-attn-backend TORCH_SDPA` | **The flag that makes Qwen3-VL work on Turing.** Without it, auto-selection picks a backend the vision tower rejects. |
| `--enforce-eager` | No CUDA graphs on this path. Also frees ~1 GiB, which the KV cache gets instead. |
| `--mamba-ssm-cache-dtype float32` | The flag only accepts `{auto,float16,float32}` in 0.19.1 — **no bfloat16 option**, so §11's suggested optimisation does not exist here. `auto` inherits from `mamba_cache_dtype`, which under `--dtype float16` can hand you an fp16 recurrent state; the gated-delta accumulator is exactly where fp16 range loss bites hardest. Pin fp32. |
| `--max-num-seqs 4` | Conservative first boot. Measured headroom supports 11 — raise it after §9 passes. |
| `-p 127.0.0.1:8001:8000` | Host 8000 was taken, and binding to loopback keeps the raw engine off the network. Public access goes through nginx (§10a), not this port. |

**Measured T4 boot, for comparison against yours:**

```
Casting torch.bfloat16 to torch.float16
Using max model len 8192
Using backend AttentionBackendEnum.TORCH_SDPA for vit attention
Using FLASHINFER attention backend out of potential backends: ['FLASHINFER','TRITON_ATTN','FLEX_ATTENTION']
Model loading took 8.61 GiB memory and 6.71 seconds
Available KV cache memory: 3.62 GiB
GPU KV cache size: 29,568 tokens
Maximum concurrency for 8,192 tokens per request: 11.79x
init engine (profile, create kv cache, warmup model) took 377.52 seconds
```

**Budget ~7 minutes for first boot.** Almost all of it is that 377 s profile/warmup step,
not weight loading (which took 7 s). A healthcheck `start_period` under 400 s will
restart-loop a server that is merely still booting.

| Flag | Why |
|---|---|
| `--ipc=host` | The engine needs host shared memory. Without it you get cryptic worker crashes. |
| `--max-model-len 8192` | Measured worst case is 3,516 in + 1,679 out ≈ 5,200. Matches training's `max_seq_length`, leaves headroom. |
| `--mm-processor-kwargs '{"max_pixels":2359296}'` | **Pins the training image size server-side.** 2359296 = 2048×1152. Your 4096×2304 scans scale by √(2359296/9437184) = 0.5 → exactly 2048×1152 → 2,304 visual tokens, matching `image_resize: 2048`. Get this wrong and you get valid JSON full of invented values. |
| `--limit-mm-per-prompt '{"image":1}'` | One document per request; bounds worst-case sequence length. |
| `--api-key` | Even for a soft launch — an open inference endpoint on a public IP gets found. |
| `-v ...:ro` | Read-only mount. The server never needs to write to the weights. |

Prefix caching is on by default in the V1 engine and is worth a lot here: your prompt is
**1,198 tokens, byte-identical on every request** — 34% of each input — and because
`src/utils.py:build_conversations` puts text *before* image, it is a genuine shared prefix.
Don't disable it, and don't let a client reorder the content array.

`--restart unless-stopped` will also bring the container back after a server reboot.

### docker compose alternative

Same thing, if you prefer a file. Note the **list form** for `command` — folded-string form
mangles the JSON flags. **This is the 6a (sm_86+) variant**; on a T4 swap in 6b's flags —
`--dtype=float16`, `--mm-encoder-attn-backend=TORCH_SDPA`, `--enforce-eager`,
`--mamba-ssm-cache-dtype=float32` — and change the port mapping to `["127.0.0.1:8001:8000"]`.
The running deployment uses `docker run`, not compose.

```yaml
# docker-compose.yml
services:
  khatian:
    image: vllm/vllm-openai:v0.19.1
    container_name: khatian
    ipc: host
    restart: unless-stopped
    ports: ["8000:8000"]
    volumes:
      - /srv/models/khatian:/model:ro
    command:
      - --model=/model
      - --served-model-name=khatian
      - --chat-template=/model/chat_template_nothink.jinja
      - --max-model-len=8192
      - --max-num-seqs=8
      - --limit-mm-per-prompt={"image":1}
      - --mm-processor-kwargs={"max_pixels":2359296}
      - --gpu-memory-utilization=0.92
      - --dtype=bfloat16
      - --api-key=${VLLM_API_KEY}
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 480s          # MEASURED: engine init alone took 377 s on the T4
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]
```

```bash
VLLM_API_KEY=... docker compose up -d
```

`start_period` matters. Too-eager health checks restart-loop a server that is merely
still booting — and on the T4 the engine needed 377 s before it served anything.

---

## 7. Confirm it booted correctly

First boot takes **~7 minutes on the T4** — 7 s of weight loading and 377 s of
profile/KV-cache/warmup. Watch it:

```bash
docker logs -f khatian
```

Three lines to look for:

1. `Using max model len 8192`
2. **`GPU KV cache size: N tokens`** — trust this over §6's table. Divide by 8,192 for your
   real worst-case concurrency; if it is below ~8, lower `--max-num-seqs`.
3. `Application startup complete` / `Uvicorn running on http://0.0.0.0:8000`

Rather than watching, you can block until one of them appears — and **include the failure
signatures**, or a crash looks identical to a slow boot:

```bash
docker logs -f khatian 2>&1 | grep -E --line-buffered \
  'GPU KV cache size|Application startup complete|Traceback|RuntimeError|does not support|out of memory|EngineDeadError'
```

Then (port 8001 on this box — see §6b):

```bash
VLLM_API_KEY=$(cat /root/khatian_restore/api_key.txt)
curl -s http://127.0.0.1:8001/health && echo " <- healthy"
curl -s -H "Authorization: Bearer $VLLM_API_KEY" \
  http://127.0.0.1:8001/v1/models | python3 -m json.tool
```

`/v1/models` should report `"id": "khatian"`. A 401 means your key is wrong; an empty reply
means it is still loading.

Sanity-check that the thinking suppression from §5 actually took effect. The cheapest
reliable version is a text-only generation — if thinking leaked back on you get paragraphs
instead of one word:

```bash
curl -s -H "Authorization: Bearer $VLLM_API_KEY" -H "Content-Type: application/json" \
  http://127.0.0.1:8001/v1/chat/completions \
  -d '{"model":"khatian","messages":[{"role":"user","content":"Reply with the single word: ready"}],
       "max_tokens":64,"temperature":0}' \
| python3 -c "import json,sys; b=json.load(sys.stdin); m=b['choices'][0]['message']; \
print('content:', repr(m['content'])); print('reasoning:', m.get('reasoning_content')); print(b['usage'])"
```

Measured pass on this deployment:

```
content: 'ready'
reasoning: None
{'prompt_tokens': 19, 'total_tokens': 21, 'completion_tokens': 2}
```

`completion_tokens: 2` and `reasoning_content: None` is the signal. Anything in the hundreds
means §5 did not take.

The definitive check is §8 — real JSON out means the whole chain is right.

---

## 8. Talk to it

Three requirements carry over from training. All three are silent failures, not errors:

1. **`chat_template_kwargs: {"enable_thinking": false}`** on every request (§5).
2. **Text before image** in the `content` array — matches `build_conversations`.
3. **Image downscaled to 2048 px wide** — §6 pins it server-side too, but sending 2048 cuts
   the payload ~4× (your 4096-wide scans are ~2.4 MB each).

### 8a. The one-liner smoke test

Send a real holdout page. Run from the repo root on the machine that has the images:

```bash
export VLLM_API_KEY=...
export SERVER=http://localhost:8000        # or http://<server-ip>:8000

python3 - <<'EOF' > /tmp/req.json
import base64, io, json, os
from PIL import Image
im = Image.open("dataset/holdout_images/khatian_0127.jpg").convert("RGB")
im = im.resize((2048, round(im.height * 2048 / im.width)), Image.LANCZOS)
buf = io.BytesIO(); im.save(buf, format="JPEG", quality=95)
b64 = base64.b64encode(buf.getvalue()).decode()
print(json.dumps({
    "model": "khatian",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": open("prompts/extraction_prompt.txt", encoding="utf-8").read().strip()},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}],
    "max_tokens": 2048,
    "temperature": 0,
    "seed": 3407,
    "chat_template_kwargs": {"enable_thinking": False},
    "response_format": {"type": "json_object"},
}))
EOF

curl -s -X POST "$SERVER/v1/chat/completions" \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/req.json \
| python3 -c "import json,sys; b=json.load(sys.stdin); c=b['choices'][0]; \
print('finish:', c['finish_reason'], '| usage:', b['usage']); \
print(c['message']['content'][:800])"
```

What you should see: `finish: stop`, `prompt_tokens` around **3,516**, `completion_tokens`
between **698 and 1,679**, and content starting with `{"page":` — bare JSON, no ```` ``` ````
fence, no prose.

If you get markdown analysis instead, `enable_thinking` did not take effect. That is the
failure to check first, always.

**Where to run it from.** The engine is bound to `127.0.0.1:8001`, so it is not reachable
off-box directly. Either run the request on the server, or go through the public gateway
(§10a). If you tunnel instead — `ssh -N -L 8001:127.0.0.1:8001 root@192.168.2.35` — check
the **local** port is free first:

```bash
ss -tlnp | grep -E ':8001\b'
```

A busy local port makes `ssh -L` fail with `bind [127.0.0.1]:8001: Address already in use`
while some *other* local service answers your `curl` — including, in one case here, a
cheerful `OK` on `/health`. That is a genuinely misleading failure: the health check passes
and only the real request fails.

**Measured T4 result** (synthetic 1240×1754 page, 2.17 MP, short ad-hoc prompt — *not* the
training prompt, so token counts are lower than the 3,516 above):

```
finish: stop
usage: {'prompt_tokens': 2209, 'completion_tokens': 884, 'total_tokens': 3093}
reasoning_content: None
elapsed: 38 s wall  ->  23.3 tok/s decode
content starts: {"page": 1, "table": [{"daga_nomber": "৬৮৭৭", ...
fenced: False    json.loads: OK
```

Bare JSON, Bangla values, no fence, no prose. Note this run used an ad-hoc prompt rather
than `prompts/extraction_prompt.txt`, and returned 7 of the 8 top-level keys (`headers`
was absent) — **expected with the wrong prompt, and exactly why §9 is the real gate.**

### 8b. The client script

`scripts/vllm_client.py` is the same request built properly. It reads the prompt and image
width from `configs/config.yaml` through the same loaders training used, so the prompt is
byte-identical and the resize is the same code path — the two things that cannot be allowed
to drift.

```bash
uv add requests                                    # already in the venv; declare it

export VLLM_API_KEY=...
export KHATIAN_ENDPOINT=http://<server-ip>:8000

# one image
uv run python scripts/vllm_client.py --limit 1

# all six holdout pages, compared against your local predictions
uv run python scripts/vllm_client.py \
  --images dataset/holdout_images \
  --labels dataset/holdout_labels \
  --out tmp/served_predictions
```

It writes one JSON per image, prints per-request latency and token counts, and raises rather
than returns on the two failure modes that matter: `finish_reason == "length"` (truncated
JSON — raise `--max-tokens`) and a response missing any of the eight top-level keys
(`page`, `table`, `metadata`, `headers`, `owners`, `dags`, `remarks`, `summary`), which is the
signature of thinking leaking back on.

### 8c. From the OpenAI SDK

vLLM speaks the OpenAI API, so any client works — the two non-standard bits are
`extra_body` for `chat_template_kwargs` and text-before-image ordering.

```python
from openai import OpenAI

client = OpenAI(base_url="http://<server-ip>:8000/v1", api_key=os.environ["VLLM_API_KEY"])

resp = client.chat.completions.create(
    model="khatian",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": prompt_text},                       # text FIRST
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}],
    max_tokens=2048,
    temperature=0,
    seed=3407,
    response_format={"type": "json_object"},
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},  # NON-NEGOTIABLE
)
data = json.loads(resp.choices[0].message.content)
```

### 8d. Guaranteeing parseable JSON

`{"type": "json_object"}` above constrains decoding to valid JSON syntax, which removes the
parse-failure class entirely. You can go further and require your eight keys while leaving the
interiors free — `scripts/vllm_client.py --schema` sends exactly that schema.

Do not over-constrain the interiors: `metadata` keys are arbitrary Bangla labels, and
`headers`/`dags` counts vary per document.

> Constrained decoding reshapes token probabilities. Run all six holdout pages with and
> without `--schema` and diff the outputs before you leave it on. It should be a no-op on
> content here — confirm that rather than assume it.

---

## 9. The soft-launch acceptance gate

Before you point anything real at this endpoint, prove the served model behaves like the
model you evaluated locally.

```bash
# 1. All six holdout pages through the endpoint, compared to the local run.
uv run python scripts/vllm_client.py \
  --images dataset/holdout_images --labels dataset/holdout_labels \
  --out tmp/served_predictions

# 2. Inspect a full diff for one page.
diff <(python3 -m json.tool dataset/holdout_labels/khatian_0127.json) \
     <(python3 -m json.tool tmp/served_predictions/khatian_0127.json)
```

Pass: **6/6 valid JSON with all eight keys**, and diffs limited to small value-level
differences. The local predictions came from a 4-bit load and the server runs bf16, so
byte-identical output is not expected — but the structure and the bulk of the extracted
values must match.

Fail, and what it tells you:

| What you see | What it means |
|---|---|
| Markdown prose, no JSON | `enable_thinking` (§5) |
| Valid JSON, values look invented | Image resolution mismatch — check `max_pixels` (§6) and that clients send 2048-wide |
| Systematically worse than the local run | Wrong artifact — verify §3’s verify step passed, especially the `adapter_config.json` check |

Then time it. Send the six pages sequentially and note the per-request seconds the client
prints — that is your real throughput number, and the only honest basis for deciding how many
documents a day this box can handle.

---

## 10. Day-2 basics

```bash
docker logs -f khatian                  # follow logs
docker logs --tail 200 khatian          # recent only
docker stats khatian                    # CPU/RAM
nvidia-smi                              # VRAM in use; T4 measured ~13.9 GiB of 15.0 held
docker restart khatian                  # ~7 min to come back on the T4 (§7)
docker stop khatian && docker rm khatian

docker start prod_embed prod_image_embed   # only after khatian is stopped — see §6b VRAM note
```

Metrics are already exposed, no setup needed:

```bash
curl -s http://127.0.0.1:8001/metrics | grep -E \
  'num_requests_running|num_requests_waiting|prefix_cache|time_to_first_token'
```

Three signals specific to this workload:

| Signal | Meaning |
|---|---|
| `finish_reason == "length"` appearing | Output truncating mid-JSON — raise `max_tokens` |
| Responses missing top-level keys | Thinking leaked back on, or a client skipped `chat_template_kwargs` |
| `num_requests_waiting` persistently > 0 | Past the concurrency ceiling — you need a bigger GPU or a second box |

The safe default is **not** to expose the engine. Bind it to localhost
(`-p 127.0.0.1:8001:8000`, as §6b does) and reach it over an SSH tunnel:

```bash
ssh -N -L 8001:127.0.0.1:8001 root@192.168.2.35     # then use http://localhost:8001
```

That gets you encryption and access control for free, without a reverse proxy. If you need
real public access anyway, §10a is how it was actually done here.

---

## 10a. Public access through the nginx gateway

**This deployment is internet-facing.** The `embed_gateway` nginx container already fronts
port 80, which is the only port the edge router forwards from `43.229.15.12`. Khatian was
added as a third route beside the two embedding services.

```
http://43.229.15.12/khatian/v1/chat/completions      -> khatian:8000/v1/chat/completions
http://43.229.15.12/khatian/v1/models                -> khatian:8000/v1/models
http://43.229.15.12/khatian/health                   -> khatian:8000/health
```

> **Read this before pointing anything real at it.** There is **no TLS**. Port 80 is plain
> HTTP, so the bearer token and every document image cross the public internet in cleartext,
> readable by anything on the path. Land records are personal data. Put TLS in front of this
> (Caddy or nginx + Let's Encrypt on 443) before it carries anything you would not publish.
> `DEPLOY_VLLM.md` covers the production version.

**Wiring.** The engine stays bound to `127.0.0.1:8001` on the host; nginx reaches it over the
Docker network instead, so the raw engine is never itself exposed:

```bash
docker network connect embed_net khatian
docker inspect -f '{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}' khatian
# -> bridge embed_net
```

**Key model — two separate tokens, and they do not overlap.**

| Token | Lives in | Who sees it |
|---|---|---|
| Gateway token `kht_k_...` | `/root/khatian_restore/gateway_key.txt` | **Clients send this** |
| vLLM `--api-key` | `/root/khatian_restore/api_key.txt` | Never leaves the host |

nginx swaps one for the other with `proxy_set_header Authorization`, so rotating the
client-facing token never touches the engine. The route block in
`/root/embed-gateway/nginx.conf`:

```nginx
map $http_authorization $khatian_key_ok {
    default 0;
    "Bearer kht_k_<64 hex>"  1;
}
# Server-level gate accepts any known key; per-location checks decide the backend.
map "$embed_key_ok$khatian_key_ok" $any_key_ok { default 1; "00" 0; }

location ^~ /khatian/ {
    if ($khatian_key_ok = 0) {
        return 403 "{\"error\":\"forbidden: this token is not valid for /khatian/\"}\n";
    }
    rewrite ^/khatian/(.*)$ /$1 break;
    proxy_set_header Authorization "Bearer <vllm api key>";
    proxy_pass http://$khatian_vlm:8000;
}
```

Tokens are **scoped**: the embedding key cannot reach `/khatian/`, and the khatian key cannot
reach the embedding routes. That required adding matching `if ($embed_key_ok = 0)` guards to
the two existing locations — without them, any valid token reaches every backend.

The server-level `proxy_read_timeout 600s` already covers T4 decode times. Do not lower it:
a 60 s default would cut off every document.

**Apply and verify — always `nginx -t` before reload; a bad config takes the embeddings down
with it:**

```bash
docker exec embed_gateway nginx -t && docker exec embed_gateway nginx -s reload
```

**Auth test matrix.** All four were verified after the reload:

```bash
GK=$(cat /root/khatian_restore/gateway_key.txt)
EK=emb_k_...        # the embedding key

curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1/khatian/v1/models                        # 401 no token
curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $EK" http://127.0.0.1/khatian/v1/models  # 403 wrong scope
curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $GK" http://127.0.0.1/khatian/v1/models  # 200
curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $GK" http://127.0.0.1/info               # 403 wrong scope
```

| Request | Expected | Measured |
|---|---|---|
| No token → `/khatian/v1/models` | 401 | **401** |
| Embedding token → `/khatian/v1/models` | 403 | **403** |
| Khatian token → `/khatian/v1/models` | 200 | **200**, `"id":"khatian"` |
| Khatian token → `/info` (embedding route) | 403 | **403** |
| Embedding token → `/info`, backend stopped | 502 | **502** (auth passed, backend down) |

That last row matters: a 502 rather than 403 proves the existing embedding auth still works
after the rewrite, independent of whether the backend happens to be running.

**End-to-end through the gateway**, same payload as §8a:

```bash
curl -s -X POST http://127.0.0.1/khatian/v1/chat/completions \
  -H "Authorization: Bearer $GK" -H "Content-Type: application/json" \
  --data-binary @/root/req.json
```

Measured **35 s**, `finish: stop`, 884 completion tokens — byte-identical output to the
direct call, as it should be at `temperature 0` with a fixed `seed`.

**From a client**, the only change is the base URL:

```python
client = OpenAI(base_url="http://43.229.15.12/khatian/v1",
                api_key=os.environ["KHATIAN_GATEWAY_KEY"])
```

**Rotating the client token:** edit the `map` block in `/root/embed-gateway/nginx.conf`, then
`docker exec embed_gateway nginx -t && docker exec embed_gateway nginx -s reload`. Multiple
`"Bearer ..." 1;` lines can coexist, so add the new key, migrate clients, then remove the old
line — no downtime and no engine restart.

---

## 11. Optional: speed and memory knobs

Only after §9 passes. Change one thing at a time and re-run §9 after each.

**MTP speculative decoding.** Your merged artifact includes the multi-token-prediction head
(15 `mtp.*` tensors — unsloth preserved it), and vLLM's Qwen3.5 recipe supports using it as a
draft model. On a memory-bandwidth-bound GPU this is the largest decode speedup available to
you, and your output is highly structured JSON, which drafts well:

```bash
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

It costs a little memory, so watch the `GPU KV cache size` line afterwards and check
`vllm:spec_decode_num_accepted_tokens` in `/metrics` to confirm it is actually helping.

**On the T4 this is the first thing to try and the most likely to disappoint.** Eager mode
makes decode the dominant cost (23 tok/s), which is exactly what MTP attacks — but the draft
head needs memory the T4 does not have spare (~920 MiB free at 0.90). Pair it with
`--gpu-memory-utilization 0.86` and `--max-num-seqs 2`, and treat a shrinking
`GPU KV cache size` as the cost side of the trade. Measure before keeping it.

**More KV cache.** In rough order of preference:

1. Lower `--max-model-len` to 6144. Measured worst case is ~5,200 tokens, so this is nearly
   free, and it directly shrinks the worst-case per-sequence cost.
2. ~~`--mamba-ssm-cache-dtype bfloat16`~~ — **not available.** In 0.19.1 the flag accepts
   only `{auto,float16,float32}`. On sm_75 there is no bf16 at all, and `float16` for the
   gated-delta state is exactly the wrong economy: that recurrent accumulator is the most
   range-sensitive tensor in the model. §6b pins `float32` deliberately. Leave it.
3. Raise `--gpu-memory-utilization` to 0.94. Small win, and it narrows your OOM margin.

**Don't bother with FP8 on 16 GB Ampere** — native FP8 compute needs sm_89+ (Ada). On sm_86
you would get weight-only FP8 at best, and for a document-OCR task where numeric values
matter, it is not worth the accuracy re-verification.

**For bulk backfills, skip HTTP.** vLLM's offline `LLM` class with `llm.chat()` batches far
more aggressively than request-at-a-time serving. Worth it above a few hundred documents.

---

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Long markdown analysis, bullet lists, no JSON | `enable_thinking` not disabled. **By far the most likely failure** — §5 |
| Valid JSON, Bangla values look invented | Resolution mismatch. Confirm `--mm-processor-kwargs '{"max_pixels":2359296}'` and 2048-wide client-side. At full 4096 width the model sees 9,216 visual tokens vs the 2,304 it trained on |
| `RuntimeError: Qwen3-VL does not support ... backend` | Turing auto-selected a backend the vision tower rejects. **Fixable:** add `--mm-encoder-attn-backend TORCH_SDPA` — §1, §6b |
| `ValueError: Bfloat16 is only supported on GPUs with compute capability of at least 8.0` | Turing. Pass `--dtype float16` — §6b. Accuracy caveat in §1 |
| `ERROR [fa_utils.py] Cannot use FA version 2 ... compute capability >= 8` | **Benign on sm_75.** Logged as ERROR, but vLLM falls back to FLASHINFER and boots. Not the cause of whatever else is wrong |
| `UserWarning: Input tensor shape suggests potential format mismatch` from `fla/ops/utils.py` | Benign. Shape heuristic firing on dummy input during the profiling run |
| `failed to bind host port ...: address already in use` | Another service holds the port. `ss -tlnp \| grep :8000` — on this box gunicorn owns 8000, so khatian uses 8001 — §6b |
| `failed to extract layer ...: no space left on device` | Docker storage volume too small for the 32.4 GB image. Note images live in `/var/lib/containerd` on Docker 28+ — §2e |
| `ssh -L` says `bind [127.0.0.1]:PORT: Address already in use`, yet `curl` still answers | A *different local* service is answering. Health checks can pass against the wrong process entirely — §8a |
| `403 forbidden: this token is not valid for /khatian/` | Sent the embedding key. Tokens are scoped — §10a |
| `502` from `/khatian/` via the gateway | Engine container is down or still booting (7 min), or `docker network connect embed_net khatian` was never run — §10a |
| `Model architectures ['Qwen3_5ForConditionalGeneration'] are not supported` | vLLM older than 0.17.0 — §4 |
| `docker: Error response ... could not select device driver` | NVIDIA Container Toolkit not installed or Docker not restarted — §2c |
| OOM at startup | Lower `--gpu-memory-utilization` to 0.88, then `--max-model-len` to 6144. Check `nvidia-smi` for another process holding VRAM |
| Worker crashes with shared-memory errors | Missing `--ipc=host` |
| `400` with a chat-template error | `chat_template.jinja` missing from `/srv/models/khatian` — §3’s verify step |
| Processor / image-processor load error | `preprocessor_config.json` missing — §3’s verify step |
| Output truncated mid-JSON | `finish_reason == "length"`; raise `max_tokens` |
| Container restart-loops during boot | Health check `start_period` too short for a 9.3 GB load |
| Quality clearly worse than `quick_eval.py` locally | Serving the wrong artifact — re-run §3's verify gates. A base model with no fine-tune is the classic cause |
| Slower than expected under load | A client sent the image *before* the text, destroying the 1,198-token shared prefix |

---

## 13. What this does not establish

Everything above makes the endpoint work. **None of it makes it correct.**

Accuracy was never measured. The holdout set has no verified ground truth; all 87 examples
went into training, so there is no held-out loss; and training loss started at ~0.10 because
the base model already emitted well-formed JSON — the curve says almost nothing about whether
field *values* improved.

**On the T4 there is now a second unmeasured variable.** The model is served in **fp16**, not
the bf16 it was trained in (§1). Nothing in §7, §8, or §10a would detect a values-level
degradation from that cast — they only prove the plumbing carries well-formed JSON. Whatever
field-level metric you build below, run it **on this box in fp16**, not only on an sm_86
machine, or you will be measuring a model you are not serving.

Also note: the §8a run recorded here used an **ad-hoc prompt**, not
`prompts/extraction_prompt.txt`, because that repo was not present on the deploying machine.
It returned 7 of 8 keys. That is evidence the endpoint works — it is **not** evidence about
extraction quality, and it is not a substitute for §9.

§9 proves the deployment faithfully serves the model you trained. It does not prove the model
is good. Before real documents depend on this:

1. Hand-verify the 6 predictions in `dataset/holdout_labels/` against their images. That gives
   you ground truth as a by-product.
2. Build a field-level metric — flattened key-path/value precision/recall/F1 — and run it
   against **both** the base and the fine-tuned model, so you know what the fine-tune bought.
3. Gate every future artifact on that metric, not on JSON parse rate.

Note also that `dataset/labels/` is not uniformly shaped: at least one label is a JSON **list**
rather than an object. Harmless for training; any scoring script must normalize it.
