"""
Batch-extract JSON from a directory of Khatian screenshots with a trained adapter.

Same single-image path as src/infer.py (identical prompt, resize, chat template
and greedy decoding) — just loads the model once and loops, so 14 images cost
one model load instead of fourteen.

Usage:
    uv run python scripts/extract_screenshots.py \
        --adapter outputs/adapters/run1 \
        --images-dir dataset/screenshots \
        --out-dir outputs/screenshot_predictions \
        --load-in-4bit
"""

import unsloth  # noqa: F401  # must precede transformers/peft for the patches to apply

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from PIL import Image

from utils import load_config, load_prompt, resize_image_width

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def slugify(stem: str) -> str:
    """WhatsApp filenames carry spaces and parens; keep them shell- and
    URL-safe while staying recognisably the same file."""
    s = re.sub(r"[^\w.-]+", "_", stem.strip())
    return re.sub(r"_+", "_", s).strip("_")


def strip_fence(text: str) -> str:
    """Drop a ```json fence if the model emitted one, so the payload can be
    parsed instead of being written off as invalid JSON."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs/config.yaml"))
    parser.add_argument("--adapter", default=str(REPO_ROOT / "outputs/adapters/run1"))
    parser.add_argument("--images-dir", default=str(REPO_ROOT / "dataset/screenshots"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs/screenshot_predictions"))
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override config load_in_4bit. run1 was trained with 4-bit, and "
             "bf16 4B does not fit this 8GB GPU, so pass --load-in-4bit for it.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override inference.max_new_tokens. These records overrun the "
             "config's 2048 mid-remarks, so 4096 is the practical floor here.",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Escape hatch for degenerate loops (the model emitting one dag "
             "object hundreds of times). Off by default: it deviates from the "
             "greedy decoding used in training, so only reach for it on an "
             "image that loops, and re-check the result by hand.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N images")
    parser.add_argument("--overwrite", action="store_true", help="Redo images that already have output")
    args = parser.parse_args()

    config = load_config(args.config)
    inf_cfg = config.get("inference", {})
    max_new_tokens = args.max_new_tokens or inf_cfg.get("max_new_tokens", 2048)
    load_in_4bit = args.load_in_4bit if args.load_in_4bit is not None else config.get("load_in_4bit", True)

    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images found in {images_dir}")
    if args.limit:
        images = images[: args.limit]

    print(f"Adapter:     {args.adapter}")
    print(f"Base model:  {config['base_model']}  (load_in_4bit={load_in_4bit})")
    print(f"Images:      {len(images)} from {images_dir}")
    print(f"Output:      {out_dir}\n")

    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        args.adapter,  # Unsloth resolves base model + adapter from adapter_config.json
        load_in_4bit=load_in_4bit,
        max_seq_length=config.get("max_seq_length", 2048) + max_new_tokens,
    )
    FastVisionModel.for_inference(model)

    prompt_text = load_prompt(config)
    # Prompt and template are fixed across images, so build the text turn once.
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}, {"type": "image"}]}]
    input_text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False
    )

    temperature = inf_cfg.get("temperature", 0.0)
    sampling = {"do_sample": False} if temperature <= 0 else {"do_sample": True, "temperature": temperature}
    if args.repetition_penalty:
        sampling["repetition_penalty"] = args.repetition_penalty
        print(f"NOTE: repetition_penalty={args.repetition_penalty} — output is NOT "
              f"training-parity greedy decoding; verify it against the image.\n")

    ok, bad, skipped = [], [], []
    for i, img_path in enumerate(images, 1):
        stem = slugify(img_path.stem)
        json_out, raw_out = out_dir / f"{stem}.json", out_dir / f"{stem}.raw.txt"
        if not args.overwrite and json_out.exists():
            print(f"[{i}/{len(images)}] {img_path.name} -> exists, skipping")
            skipped.append(stem)
            continue

        print(f"[{i}/{len(images)}] {img_path.name}", flush=True)
        t0 = time.time()
        image = resize_image_width(Image.open(img_path).convert("RGB"), config["image_resize"])
        inputs = tokenizer(image, input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, **sampling)
        result = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        dt = time.time() - t0

        cleaned = strip_fence(result)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as e:
            # Keep the raw text: a truncated or malformed answer is still the
            # only record of what the model actually produced.
            raw_out.write_text(result, encoding="utf-8")
            n_new = output_ids.shape[-1] - inputs["input_ids"].shape[-1]
            hit_cap = " (hit max_new_tokens — raise --max-new-tokens)" if n_new >= max_new_tokens else ""
            print(f"    invalid JSON ({e}){hit_cap} -> {raw_out.name}  [{dt:.0f}s]")
            bad.append(stem)
            continue

        json_out.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
        raw_out.unlink(missing_ok=True)  # clear a stale failure from an earlier run
        n_own = len(parsed.get("owners", []) or [])
        n_dag = len(parsed.get("dags", []) or [])
        print(f"    ok -> {json_out.name}  ({n_own} owners, {n_dag} dags)  [{dt:.0f}s]")
        ok.append(stem)

    print(f"\n=== {len(ok)} ok, {len(bad)} invalid JSON, {len(skipped)} skipped ===")
    if bad:
        print("Invalid: " + ", ".join(bad))


if __name__ == "__main__":
    main()
