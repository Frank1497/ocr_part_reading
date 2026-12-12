"""Run baidu/Unlimited-OCR on one image on this PC.

This machine is a Windows laptop (WSL2), not the Jetson Orin Nano.
GPU: RTX 3080 Laptop, 8 GB. RAM: 19 GB. The published checkpoint is 6.2 GB
of BF16, which does not leave room on this GPU for the vision encoder.
Language-model experts are loaded in 8-bit. The SAM and CLIP vision towers
stay in BF16.
"""

import argparse
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "Unlimited-OCR")
WEIGHTS = os.path.join(MODEL_DIR, "model-00001-of-000001.safetensors")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OCR one image with Unlimited-OCR")
    parser.add_argument("image", help="Path to a page image (jpg, png, ...)")
    parser.add_argument(
        "--mode",
        choices=("base", "gundam"),
        default="base",
        help="base is one 1024 view. gundam adds 640 crops and uses more VRAM.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Tokens to generate. The checkpoint default is 32768, which is too long here.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
        help="Directory infer() creates. Text is also printed.",
    )
    parser.add_argument(
        "--prompt",
        default="<image>document parsing.",
        help="Prompt passed to the model. Keep the <image> token.",
    )
    return parser.parse_args()


def load_model():
    if not os.path.isfile(WEIGHTS):
        sys.exit(f"weights missing: {WEIGHTS}")

    free, total = torch.cuda.mem_get_info()
    print(
        f"gpu {torch.cuda.get_device_name(0)}  "
        f"free {free / 1024**3:.2f} GiB / {total / 1024**3:.2f} GiB",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    quant = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_skip_modules=["sam_model", "vision_model", "projector"],
    )
    started = time.time()
    model = AutoModel.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        quantization_config=quant,
        device_map={"": 0},
    )
    model.eval()
    # The checkpoint's generation_config sets max_new_tokens to 32768, and
    # transformers prefers that over max_length. Cap it from the CLI instead.
    model.generation_config.max_new_tokens = None
    used = torch.cuda.memory_allocated() / 1024**3
    print(f"loaded in {time.time() - started:.1f}s  allocated {used:.2f} GiB", flush=True)
    return tokenizer, model


def main() -> None:
    args = parse_args()
    image = os.path.abspath(args.image)
    if not os.path.isfile(image):
        sys.exit(f"image not found: {image}")
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available in this environment")

    os.makedirs(args.output, exist_ok=True)
    tokenizer, model = load_model()

    if args.mode == "gundam":
        infer_kwargs = dict(base_size=1024, image_size=640, crop_mode=True)
    else:
        infer_kwargs = dict(base_size=1024, image_size=1024, crop_mode=False)

    started = time.time()
    text = model.infer(
        tokenizer,
        prompt=args.prompt,
        image_file=image,
        output_path=args.output,
        max_length=args.max_new_tokens,
        no_repeat_ngram_size=35,
        ngram_window=128,
        save_results=False,
        eval_mode=True,
        **infer_kwargs,
    )
    elapsed = time.time() - started
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"\ninference {elapsed:.1f}s  peak {peak:.2f} GiB", flush=True)
    print(text, flush=True)

    out_file = os.path.join(args.output, "result.txt")
    with open(out_file, "w", encoding="utf-8") as handle:
        handle.write(text if isinstance(text, str) else str(text))
    print(f"wrote {out_file}", flush=True)


if __name__ == "__main__":
    main()
