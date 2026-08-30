"""
vllm_client.py

Client for the Khatian extraction endpoint served by vLLM (see
DEPLOY_VLLM_DOCKER_16GB.md). Sends an image + the extraction prompt to
/v1/chat/completions and writes the returned JSON to disk.

Everything that must match training — prompt text, image width, message order,
and enable_thinking=False — is read from the same config the training run used,
exactly as scripts/quick_eval.py does. That is deliberate: a served model with a
drifted prompt or image size fails silently, producing confident nonsense rather
than an error.

Usage (run from the repo root):
    export VLLM_API_KEY=...
    uv run python scripts/vllm_client.py --endpoint http://SERVER:8000
    uv run python scripts/vllm_client.py --images dataset/holdout_images --limit 1
    uv run python scripts/vllm_client.py --labels dataset/holdout_labels   # compare vs local run
    uv run python scripts/vllm_client.py --schema                          # constrained decoding
"""

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import requests  # noqa: E402
from PIL import Image  # noqa: E402

from src.utils import load_config, load_prompt, resize_image_width  # noqa: E402

# Every one of the 87 training labels had these eight top-level keys, and all 6
# holdout predictions produced them unprompted. A response missing any of them is
# the signature of thinking leaking back on — catch it here, not downstream.
REQUIRED_KEYS = {"page", "table", "metadata", "headers", "owners", "dags", "remarks", "summary"}

# Requires the eight keys while leaving the interiors free: `metadata` keys are
# arbitrary Bangla labels and headers/dags counts vary per document, so
# over-constraining them would fight the training distribution.
JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "khatian",
        "schema": {
            "type": "object",
            "properties": {
                "page": {"type": "integer"},
                "table": {"type": "integer"},
                "metadata": {"type": "object"},
                "headers": {"type": "array", "items": {"type": "object"}},
                "owners": {"type": "array", "items": {"type": "object"}},
                "dags": {"type": "array", "items": {"type": "object"}},
                "remarks": {"type": "array"},
                "summary": {"type": "object"},
            },
            "required": sorted(REQUIRED_KEYS),
            "additionalProperties": True,
        },
    },
}


def encode_image(path: Path, width: int) -> str:
    """Downscale to the training width and return base64 JPEG.

    The server also caps resolution via --mm-processor-kwargs max_pixels, so this
    is belt-and-braces — but it cuts the upload ~4x (a 4096-wide scan is ~2.4 MB)
    and uses the same resize helper training did, so the scaling is identical.
    """
    image = Image.open(path).convert("RGB")
    image = resize_image_width(image, width)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def build_payload(prompt_text, b64_image, model, max_tokens, use_schema):
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                # Text BEFORE image — matches build_conversations() in src/utils.py.
                # Swapping them is a silent train/serve mismatch, and it also
                # destroys the shared prefix that makes prefix caching work.
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 3407,
        # NON-NEGOTIABLE. The chat template emits an open "<think>\n" after the
        # assistant header by default; training rendered an empty closed block.
        # Leave thinking on and the model writes markdown analysis, never JSON.
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": JSON_SCHEMA if use_schema else {"type": "json_object"},
    }


def strip_code_fences(text: str) -> str:
    """Remove a ```json ... ``` wrapper if the model added one."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def extract(session, url, headers, payload, timeout):
    """POST one request. Returns (parsed_json, stats). Raises on a bad response."""
    t0 = time.perf_counter()
    response = session.post(url, json=payload, headers=headers, timeout=timeout)
    elapsed = time.perf_counter() - t0

    if response.status_code != 200:
        # vLLM puts the real reason in the body; raise_for_status() alone hides it.
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")

    body = response.json()
    choice = body["choices"][0]
    usage = body.get("usage", {})
    stats = {
        "seconds": round(elapsed, 1),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
    }

    if stats["finish_reason"] == "length":
        raise RuntimeError("finish_reason=length — JSON is truncated; raise --max-tokens")

    text = strip_code_fences(choice["message"]["content"])
    data = json.loads(text)

    missing = REQUIRED_KEYS - set(data) if isinstance(data, dict) else REQUIRED_KEYS
    if missing:
        raise ValueError(
            f"missing top-level keys {sorted(missing)} — check enable_thinking is off"
        )
    return data, stats


def main():
    parser = argparse.ArgumentParser(description="Query the deployed Khatian vLLM endpoint.")
    parser.add_argument("--endpoint", default=os.environ.get("KHATIAN_ENDPOINT",
                                                             "http://localhost:8000"),
                        help="Server base URL (not the full path). Env: KHATIAN_ENDPOINT")
    parser.add_argument("--model", default="khatian",
                        help="Must match --served-model-name on the server")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Config used for training — supplies prompt and image_resize")
    parser.add_argument("--images", default="dataset/holdout_images",
                        help="Image file, or a folder of images")
    parser.add_argument("--out", default="tmp/served_predictions",
                        help="Folder to write predicted JSON into")
    parser.add_argument("--labels", default=None,
                        help="Folder of predictions from the local run, to compare against")
    parser.add_argument("--limit", type=int, default=None, help="Only send the first N images")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Default: inference.max_new_tokens from config")
    parser.add_argument("--schema", action="store_true",
                        help="Constrain decoding to the 8-key schema instead of plain json_object")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Per-request timeout in seconds")
    args = parser.parse_args()

    config = load_config(args.config)
    prompt_text = load_prompt(config)          # byte-identical to training
    image_width = config["image_resize"]
    max_tokens = args.max_tokens or config.get("inference", {}).get("max_new_tokens", 2048)

    api_key = os.environ.get("VLLM_API_KEY")
    if not api_key:
        print("WARNING: VLLM_API_KEY is not set — sending unauthenticated requests")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    image_path = Path(args.images)
    if image_path.is_dir():
        image_paths = sorted(
            p for p in image_path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
    elif image_path.is_file():
        image_paths = [image_path]
    else:
        raise FileNotFoundError(f"No such image or directory: {image_path}")
    if not image_paths:
        raise ValueError(f"No .jpg/.jpeg/.png images found in {image_path}")
    if args.limit is not None:
        image_paths = image_paths[: args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = Path(args.labels) if args.labels else None

    url = args.endpoint.rstrip("/") + "/v1/chat/completions"
    print(f"{len(image_paths)} image(s) -> {url} | model={args.model} | "
          f"width={image_width} | max_tokens={max_tokens} | "
          f"schema={'strict' if args.schema else 'json_object'}")

    session = requests.Session()
    ok, failed, identical = [], [], 0

    for img_path in image_paths:
        print(f"\n{'=' * 70}\n{img_path.name}\n{'=' * 70}")
        payload = build_payload(
            prompt_text, encode_image(img_path, image_width),
            args.model, max_tokens, args.schema,
        )
        try:
            data, stats = extract(session, url, headers, payload, args.timeout)
        except Exception as e:                     # noqa: BLE001 — report and continue
            print(f"FAILED: {type(e).__name__}: {e}")
            failed.append((img_path.stem, str(e)[:200]))
            continue

        out_path = out_dir / f"{img_path.stem}.json"
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        ok.append(img_path.stem)
        print(f"OK in {stats['seconds']}s "
              f"({stats['prompt_tokens']} in -> {stats['completion_tokens']} out) -> {out_path}")

        if labels_dir:
            ref_path = labels_dir / f"{img_path.stem}.json"
            if ref_path.exists():
                ref = json.loads(ref_path.read_text(encoding="utf-8"))
                if ref == data:
                    identical += 1
                    print("MATCHES the local prediction exactly")
                else:
                    differing = [k for k in sorted(REQUIRED_KEYS)
                                 if isinstance(ref, dict) and ref.get(k) != data.get(k)]
                    print(f"DIFFERS from the local prediction in: {differing or ['(nesting only)']}")
                    print(f"  diff:  diff <(python -m json.tool {ref_path}) "
                          f"<(python -m json.tool {out_path})")
            else:
                print(f"(no local prediction at {ref_path})")

    print(f"\n{'=' * 70}")
    print(f"SUMMARY: {len(ok)}/{len(image_paths)} returned valid, complete JSON -> {out_dir}/")
    if labels_dir:
        print(f"         {identical}/{len(ok)} byte-identical to the local run")
    if failed:
        print("Failed:")
        for stem, note in failed:
            print(f"  {stem}: {note}")
    print("Note: this checks the endpoint returns well-formed JSON in your schema. "
          "It does NOT check that the extracted values are correct.")


if __name__ == "__main__":
    main()
