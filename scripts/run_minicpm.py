"""Run MiniCPM-OCR 1.0 on the part photos in test_images/."""
import os
import time

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = "/home/franklyn/VISION/Projects/RnD/ocr"
MODEL = "openbmb/MiniCPM-OCR-1.0"
IMAGE_DIR = os.path.join(ROOT, "test_images")
OUT_DIR = os.path.join(ROOT, "test_io", "minicpm")
PROMPT = "Text Recognition:"


def load_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    free, total = torch.cuda.mem_get_info()
    print(f"gpu free {free / 2**30:.2f} / {total / 2**30:.2f} GiB", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL)
    started = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    print(f"loaded in {time.time() - started:.1f}s", flush=True)

    names = sorted(
        name for name in os.listdir(IMAGE_DIR) if name.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    for name in names:
        path = os.path.join(IMAGE_DIR, name)
        image = load_image(path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            processor_kwargs={"downsample_mode": "4x"},
        )
        inputs = inputs.to(model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                downsample_mode="4x",
            )
        torch.cuda.synchronize()
        elapsed = time.time() - started
        prompt_len = inputs["input_ids"].shape[1]
        text = processor.decode(output[0, prompt_len:], skip_special_tokens=True).strip()
        peak = torch.cuda.max_memory_allocated() / 2**30
        out_path = os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".txt")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
        print(f"[{name}] {elapsed:.1f}s peak {peak:.2f} GiB", flush=True)
        print(text, flush=True)
        print("-----", flush=True)


if __name__ == "__main__":
    main()
