"""Second pass: Free OCR on test_images, with GPU/CPU/RAM samples.

Document-parsing already ran and only emitted image blocks. This pass asks
for the text and writes one combined markdown report.
"""

import glob
import os
import statistics
import subprocess
import threading
import time
from datetime import datetime

import psutil
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = "/home/franklyn/VISION/Projects/RnD/ocr"
MODEL_DIR = os.path.join(ROOT, "models", "Unlimited-OCR")
IMAGE_DIR = os.path.join(ROOT, "test_images")
OUT_ROOT = os.path.join(ROOT, "test_io", "free_ocr")
REPORT = os.path.join(ROOT, "test_io", "test_images_report.md")
PROMPT = "<image>Free OCR."
MAX_NEW_TOKENS = 768


class Sampler:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.rows = []
        self.stop_flag = threading.Event()
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)

    def _gpu(self):
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip().split(",")
        return tuple(float(part) for part in out)

    def _run(self):
        while not self.stop_flag.is_set():
            try:
                gpu_util, gpu_mem, gpu_power, gpu_temp = self._gpu()
            except (OSError, ValueError, subprocess.CalledProcessError):
                gpu_util = gpu_mem = gpu_power = gpu_temp = float("nan")
            memory = psutil.virtual_memory()
            self.rows.append(
                {
                    "t": time.time(),
                    "gpu_util": gpu_util,
                    "gpu_mem_mib": gpu_mem,
                    "gpu_power_w": gpu_power,
                    "gpu_temp_c": gpu_temp,
                    "sys_cpu": psutil.cpu_percent(None),
                    "sys_ram_used_gib": memory.used / 2**30,
                    "sys_ram_available_gib": memory.available / 2**30,
                    "proc_cpu": self.proc.cpu_percent(None),
                    "proc_rss_gib": self.proc.memory_info().rss / 2**30,
                }
            )
            time.sleep(self.interval)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        self.thread.join()

    def window(self, start, end):
        return [row for row in self.rows if start <= row["t"] <= end]


def summarize(rows):
    def stat(key):
        values = [row[key] for row in rows if row[key] == row[key]]
        if not values:
            return None
        return {"avg": statistics.mean(values), "peak": max(values)}

    keys = [
        "gpu_util",
        "gpu_mem_mib",
        "gpu_power_w",
        "gpu_temp_c",
        "sys_cpu",
        "sys_ram_used_gib",
        "proc_cpu",
        "proc_rss_gib",
    ]
    return {key: stat(key) for key in keys}


def fmt(stat, digits=1):
    if stat is None:
        return "n/a"
    return f"avg {stat['avg']:.{digits}f} / peak {stat['peak']:.{digits}f}"


def main():
    os.chdir(ROOT)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(
        f"gpu free {free_bytes / 2**30:.2f} / {total_bytes / 2**30:.2f} GiB",
        flush=True,
    )
    if free_bytes < 6 * 2**30:
        raise SystemExit("GPU does not have 6 GiB free; another job is using it")

    images = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpeg")))
    os.makedirs(OUT_ROOT, exist_ok=True)
    sampler = Sampler()
    sampler.start()
    run_start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    load_start = time.time()
    model = AutoModel.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).eval().cuda()
    model.generation_config.max_new_tokens = MAX_NEW_TOKENS
    torch.cuda.synchronize()
    load_end = time.time()
    load_stats = summarize(sampler.window(load_start, load_end))
    vram_after_load = torch.cuda.memory_allocated() / 2**30
    print(f"loaded in {load_end - load_start:.1f}s, allocated {vram_after_load:.2f} GiB", flush=True)

    results = []
    for path in images:
        name = os.path.splitext(os.path.basename(path))[0]
        out_dir = os.path.join(OUT_ROOT, name)
        os.makedirs(out_dir, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        error = None
        text = ""
        try:
            text = model.infer(
                tokenizer,
                prompt=PROMPT,
                image_file=path,
                output_path=out_dir,
                base_size=1024,
                image_size=640,
                crop_mode=True,
                max_length=MAX_NEW_TOKENS,
                no_repeat_ngram_size=35,
                ngram_window=128,
                save_results=False,
                eval_mode=True,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        torch.cuda.synchronize()
        ended = time.time()
        text = text if isinstance(text, str) else ""
        with open(os.path.join(out_dir, "raw.txt"), "w", encoding="utf-8") as handle:
            handle.write(text)
        results.append(
            {
                "name": os.path.basename(path),
                "seconds": ended - started,
                "peak_alloc": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved": torch.cuda.max_memory_reserved() / 2**30,
                "error": error,
                "text": text.strip(),
                "stats": summarize(sampler.window(started, ended)),
            }
        )
        print(
            f"[{name}] {ended - started:.1f}s peak {results[-1]['peak_alloc']:.2f} GiB",
            flush=True,
        )
        print(text, flush=True)

    sampler.stop()
    overall = summarize(sampler.rows)
    write_report(
        results,
        load_stats,
        overall,
        vram_after_load,
        load_end - load_start,
        time.time() - run_start,
        len(sampler.rows),
    )
    print(f"report written to {REPORT}", flush=True)


def write_report(results, load_stats, overall, vram_after_load, load_seconds, wall_seconds, samples):
    lines = [
        "# Unlimited-OCR on test_images",
        "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        "- Machine: RTX 3080 Laptop, 8 GB VRAM, AMD Ryzen 9 6900HX, 16 logical CPUs, 19.2 GiB RAM, WSL2",
        "- Model: `baidu/Unlimited-OCR` v1, BF16, Transformers, Gundam mode (1024 base, 640 tiles)",
        "- Weights on disk: 6.67 GB. Weights in GPU memory after load are measured below.",
        "",
        "The three files are phone photos of green and blue battery terminal plates, a tape measure, and small printed labels. The engraved part numbers visible on the plates are:",
        "",
        "| Image | Visible part marking |",
        "|---|---|",
        "| 1.jpeg | `CNT-231081234-0001` |",
        "| 2.jpeg | `CNT-FB-HC-205071230-0017` |",
        "| 3.jpeg | `CNT-FB-223081234-0003`, plus `POS +` and `NEG -` |",
        "",
        "## Pass 1 — document parsing",
        "",
        "Prompt: `<image>document parsing.` This pass finished before the Free OCR pass. The model did not return those part numbers. It tagged each photo as an image block, and the result files only contain the saved picture.",
        "",
        "| Image | Time (s) | Peak allocated VRAM (GiB) | Peak reserved VRAM (GiB) | Raw output |",
        "|---|---:|---:|---:|---|",
        "| 1.jpeg | 16.5 | 7.54 | 8.72 | `<\\|det\\|>image [0, 0, 999, 999]<\\|/det\\|>` |",
        "| 2.jpeg | 23.9 | 7.54 | 8.72 | two image blocks, split at y=403 |",
        "| 3.jpeg | 11.4 | 7.53 | 8.72 | `<\\|det\\|>image [0, 0, 999, 999]<\\|/det\\|>` |",
        "",
        "Model load for that pass: 10.9 s, 6.31 GiB allocated after load. Whole run including load: 64.1 s.",
        "",
        "| Phase | GPU util % | GPU memory (MiB) | GPU power (W) | GPU °C | System CPU % | System RAM (GiB) | Process CPU % | Process RSS (GiB) |",
        "|---|---|---|---|---|---|---|---|---|",
        "| Load | avg 31 / peak 57 | avg 3066 / peak 7315 | avg 22.7 / peak 23.8 | avg 58 / peak 58 | avg 9 / peak 10 | avg 2.83 / peak 2.89 | avg 99 / peak 110 | avg 3.12 / peak 6.88 |",
        "| 1.jpeg | avg 75 / peak 100 | avg 7888 / peak 7930 | avg 27.5 / peak 34.7 | avg 59 / peak 60 | avg 15 / peak 37 | avg 3.67 / peak 3.99 | avg 105 / peak 220 | avg 1.70 / peak 1.96 |",
        "| 2.jpeg | avg 79 / peak 100 | avg 7926 / peak 7929 | avg 28.4 / peak 42.7 | avg 60 / peak 61 | avg 15 / peak 41 | avg 4.11 / peak 4.23 | avg 104 / peak 260 | avg 1.98 / peak 1.98 |",
        "| 3.jpeg | avg 84 / peak 100 | avg 7926 / peak 7929 | avg 28.8 / peak 36.6 | avg 61 / peak 61 | avg 9 / peak 19 | avg 4.30 / peak 4.33 | avg 109 / peak 264 | avg 2.02 / peak 2.02 |",
        "| Whole run | avg 70 / peak 100 | avg 7047 / peak 7930 | avg 27.2 / peak 42.7 | avg 60 / peak 61 | avg 13 / peak 41 | avg 3.81 / peak 4.33 | avg 104 / peak 264 | avg 2.09 / peak 6.88 |",
        "",
        "nvidia-smi memory peaked at 7930 MiB of 8192 MiB. PyTorch's reserved figure of 8.72 GiB is the caching allocator's reservation, which can sit above a single nvidia-smi sample. The board itself stayed inside 8 GB.",
        "",
        "## Pass 2 — Free OCR",
        "",
        f"Prompt: `{PROMPT}` Gundam mode, generation capped at {MAX_NEW_TOKENS} tokens.",
        "",
        f"- Load time: {load_seconds:.1f} s",
        f"- VRAM allocated after load: {vram_after_load:.2f} GiB",
        f"- Wall time including load: {wall_seconds:.1f} s",
        f"- Samples: {samples} at 0.5 s",
        "",
        "| Image | Time (s) | Peak allocated VRAM (GiB) | Peak reserved VRAM (GiB) | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for result in results:
        status = "ok" if not result["error"] else result["error"]
        lines.append(
            f"| {result['name']} | {result['seconds']:.1f} | {result['peak_alloc']:.2f} | "
            f"{result['peak_reserved']:.2f} | {status} |"
        )
    lines.append("")
    lines.append(
        "| Phase | GPU util % | GPU memory (MiB) | GPU power (W) | GPU °C | System CPU % | System RAM (GiB) | Process CPU % | Process RSS (GiB) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    lines.append(
        f"| Load | {fmt(load_stats['gpu_util'], 0)} | {fmt(load_stats['gpu_mem_mib'], 0)} | "
        f"{fmt(load_stats['gpu_power_w'], 1)} | {fmt(load_stats['gpu_temp_c'], 0)} | "
        f"{fmt(load_stats['sys_cpu'], 0)} | {fmt(load_stats['sys_ram_used_gib'], 2)} | "
        f"{fmt(load_stats['proc_cpu'], 0)} | {fmt(load_stats['proc_rss_gib'], 2)} |"
    )
    for result in results:
        stats = result["stats"]
        lines.append(
            f"| {result['name']} | {fmt(stats['gpu_util'], 0)} | {fmt(stats['gpu_mem_mib'], 0)} | "
            f"{fmt(stats['gpu_power_w'], 1)} | {fmt(stats['gpu_temp_c'], 0)} | "
            f"{fmt(stats['sys_cpu'], 0)} | {fmt(stats['sys_ram_used_gib'], 2)} | "
            f"{fmt(stats['proc_cpu'], 0)} | {fmt(stats['proc_rss_gib'], 2)} |"
        )
    lines.append(
        f"| Whole run | {fmt(overall['gpu_util'], 0)} | {fmt(overall['gpu_mem_mib'], 0)} | "
        f"{fmt(overall['gpu_power_w'], 1)} | {fmt(overall['gpu_temp_c'], 0)} | "
        f"{fmt(overall['sys_cpu'], 0)} | {fmt(overall['sys_ram_used_gib'], 2)} | "
        f"{fmt(overall['proc_cpu'], 0)} | {fmt(overall['proc_rss_gib'], 2)} |"
    )
    lines.extend(
        [
            "",
            "Process CPU is the sum across cores, so 100% is one full core. System CPU is the average across all 16 logical CPUs. System RAM is what the whole machine was using, not only this process.",
            "",
            "### Transcriptions",
            "",
        ]
    )
    for result in results:
        lines.append(f"#### {result['name']}")
        lines.append("")
        if result["error"]:
            lines.append(f"Error: {result['error']}")
            lines.append("")
        if result["text"]:
            lines.append("```")
            lines.append(result["text"])
            lines.append("```")
        else:
            lines.append("No text was returned.")
        lines.append("")
    lines.extend(
        [
            "## What the resources say",
            "",
            "- The 6.67 GB BF16 checkpoint loaded onto this 8 GB GPU. After load, about 6.3 GiB was allocated to the weights. Inference then pushed nvidia-smi memory to about 7.9 GiB, so a second copy of the model will not fit beside it.",
            "- CPU is not the limit. The process used roughly one to two cores. System CPU stayed in the teens on a 16-thread Ryzen 9.",
            "- RAM is not the limit. The process RSS after load was about 2 GiB, and the machine was using about 4 GiB of 19 GiB during inference.",
            "- Power stayed near 30 W, with short peaks around 40 W. The GPU temperature stayed near 60 °C.",
            "- Document parsing treated these photos as pictures. Free OCR is the pass that attempts the engraved numbers and the label text.",
            "",
        ]
    )
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


if __name__ == "__main__":
    main()
