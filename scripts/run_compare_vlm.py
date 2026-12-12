"""Run Qwen2.5-VL-3B-Instruct or GOT-OCR 2.0 on test_images/ and save outputs.

Usage: python scripts/run_compare_vlm.py qwen|got
"""
import glob
import os
import sys
import time

import torch
from PIL import Image

which = sys.argv[1]
IMAGES = sorted(glob.glob("test_images/*.jpeg"))
OUT = f"test_io/compare/{which}"
os.makedirs(OUT, exist_ok=True)

if which == "qwen":
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    path = "models/Qwen2.5-VL-3B-Instruct"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    processor = AutoProcessor.from_pretrained(path)
    PROMPT = "Read all the text visible in this image, including small or engraved text. Output only the text."

    def run(img):
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": PROMPT}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        out = out[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(out, skip_special_tokens=True)[0]

elif which == "got":
    from transformers import AutoProcessor, GotOcr2ForConditionalGeneration
    path = "models/GOT-OCR-2.0-hf"
    model = GotOcr2ForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    processor = AutoProcessor.from_pretrained(path)

    def run(img):
        inputs = processor(img, return_tensors="pt", format=True).to("cuda", torch.bfloat16)
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=False, tokenizer=processor.tokenizer,
                                 stop_strings="<|im_end|>", max_new_tokens=1024)
        return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

else:
    raise SystemExit("choose qwen or got")

print(f"{which}: loaded, VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
summary = []
for p in IMAGES:
    name = os.path.splitext(os.path.basename(p))[0]
    img = Image.open(p).convert("RGB")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    text = run(img)
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    with open(os.path.join(OUT, f"{name}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    summary.append((name, dt, peak))
    print(f"[{name}] {dt:.1f}s, peak VRAM {peak:.2f} GiB, {len(text)} chars", flush=True)
    print(text[:600], flush=True)
    print("-----", flush=True)

with open(os.path.join(OUT, "summary.txt"), "w") as f:
    for name, dt, peak in summary:
        f.write(f"{name}\t{dt:.1f}\t{peak:.2f}\n")
