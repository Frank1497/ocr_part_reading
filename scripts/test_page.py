"""Run Unlimited-OCR (v1) on one page and report peak GPU memory.

Usage: python scripts/test_page.py <image_path> [--mode gundam|base]
"""
import argparse
import time

import torch
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = "models/Unlimited-OCR"

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("--mode", default="gundam", choices=["gundam", "base"])
parser.add_argument("--out", default="test_io/output")
args = parser.parse_args()

# Settings from the v1 README (Transformers section).
if args.mode == "gundam":
    cfg = dict(base_size=1024, image_size=640, crop_mode=True)
else:
    cfg = dict(base_size=1024, image_size=1024, crop_mode=False)

print(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)

t0 = time.time()
model = (
    AutoModel.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    )
    .eval()
    .cuda()
)
torch.cuda.synchronize()
print(f"loaded in {time.time() - t0:.1f}s")
print(f"VRAM after load: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

torch.cuda.reset_peak_memory_stats()
t1 = time.time()
with torch.no_grad():
    model.infer(
        tokenizer,
        prompt="<image>document parsing.",
        image_file=args.image,
        output_path=args.out,
        max_length=32768,
        no_repeat_ngram_size=35,
        ngram_window=128,
        save_results=True,
        **cfg,
    )
torch.cuda.synchronize()
print(f"inference took {time.time() - t1:.1f}s")
print(f"peak VRAM allocated during inference: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
print(f"peak VRAM reserved: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
print(f"results written to {args.out}")
