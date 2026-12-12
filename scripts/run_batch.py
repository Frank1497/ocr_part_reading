"""Run Unlimited-OCR (v1) on every image in test_images/ and write a markdown report
with the transcriptions plus GPU, CPU and RAM usage.

Usage: python scripts/run_batch.py [--mode gundam|base] [--images test_images]
"""
import argparse
import csv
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

MODEL_DIR = "models/Unlimited-OCR"
OUT_ROOT = "test_io/batch"
REPORT = "test_io/batch/report.md"

parser = argparse.ArgumentParser()
parser.add_argument("--mode", default="gundam", choices=["gundam", "base"])
parser.add_argument("--images", default="test_images")
parser.add_argument("--interval", type=float, default=0.5)
args = parser.parse_args()

if args.mode == "gundam":
    CFG = dict(base_size=1024, image_size=640, crop_mode=True)
else:
    CFG = dict(base_size=1024, image_size=1024, crop_mode=False)


class Sampler:
    """Polls GPU (nvidia-smi), system CPU/RAM and this process's CPU/RAM in a thread."""

    def __init__(self, interval):
        self.interval = interval
        self.rows = []
        self.stop_flag = threading.Event()
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)  # prime the counter
        psutil.cpu_percent(None)

    def _gpu(self):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        ).stdout.strip().split(",")
        util, mem, power, temp = (float(x) for x in out)
        return util, mem, power, temp

    def _run(self):
        while not self.stop_flag.is_set():
            try:
                g_util, g_mem, g_pow, g_temp = self._gpu()
            except Exception:
                g_util = g_mem = g_pow = g_temp = float("nan")
            self.rows.append(dict(
                t=time.time(),
                gpu_util=g_util, gpu_mem_mib=g_mem, gpu_power_w=g_pow, gpu_temp_c=g_temp,
                sys_cpu=psutil.cpu_percent(None),
                sys_ram_used_gib=psutil.virtual_memory().used / 2**30,
                proc_cpu=self.proc.cpu_percent(None),
                proc_rss_gib=self.proc.memory_info().rss / 2**30,
            ))
            time.sleep(self.interval)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        self.thread.join()

    def window(self, t0, t1):
        return [r for r in self.rows if t0 <= r["t"] <= t1]


def summarize(rows):
    def stat(key):
        vals = [r[key] for r in rows if r[key] == r[key]]  # drop NaN
        if not vals:
            return None
        return dict(avg=statistics.mean(vals), peak=max(vals))
    keys = ["gpu_util", "gpu_mem_mib", "gpu_power_w", "gpu_temp_c", "sys_cpu",
            "sys_ram_used_gib", "proc_cpu", "proc_rss_gib"]
    return {k: stat(k) for k in keys}


def fmt(s, unit="", digits=1):
    if s is None:
        return "n/a"
    return f"avg {s['avg']:.{digits}f}{unit} / peak {s['peak']:.{digits}f}{unit}"


print(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}, mode: {args.mode}")
images = sorted(
    glob.glob(os.path.join(args.images, "*.jpg")) + glob.glob(os.path.join(args.images, "*.jpeg"))
    + glob.glob(os.path.join(args.images, "*.png")),
    key=lambda p: (len(os.path.basename(p)), os.path.basename(p)),
)
if not images:
    raise SystemExit(f"No images found in {args.images}")
print(f"{len(images)} images: {[os.path.basename(i) for i in images]}")

os.makedirs(OUT_ROOT, exist_ok=True)
sampler = Sampler(args.interval)
sampler.start()
run_start = time.time()

# --- load phase ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
load_t0 = time.time()
model = (
    AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True, use_safetensors=True,
                              torch_dtype=torch.bfloat16)
    .eval().cuda()
)
torch.cuda.synchronize()
load_t1 = time.time()
load_stats = summarize(sampler.window(load_t0, load_t1))
vram_after_load = torch.cuda.memory_allocated() / 2**30

# --- inference phase, one image at a time ---
results = []
for path in images:
    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    error = None
    try:
        with torch.no_grad():
            model.infer(
                tokenizer,
                prompt="<image>document parsing.",
                image_file=path,
                output_path=out_dir,
                max_length=32768,
                no_repeat_ngram_size=35,
                ngram_window=128,
                save_results=True,
                **CFG,
            )
    except Exception as e:  # keep going so one bad image doesn't stop the batch
        error = f"{type(e).__name__}: {e}"
    torch.cuda.synchronize()
    t1 = time.time()
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30

    text = ""
    for cand in glob.glob(os.path.join(out_dir, "*.mmd")) + glob.glob(os.path.join(out_dir, "*.md")):
        with open(cand, encoding="utf-8", errors="replace") as f:
            text = f.read()
        break

    results.append(dict(
        name=name, file=path, out_dir=out_dir, seconds=t1 - t0,
        peak_alloc=peak_alloc, peak_res=peak_res, error=error, text=text,
        stats=summarize(sampler.window(t0, t1)),
    ))
    print(f"[{name}] {t1 - t0:.1f}s, peak VRAM {peak_alloc:.2f} GiB"
          + (f", ERROR: {error}" if error else ""))

sampler.stop()
run_end = time.time()
overall = summarize(sampler.rows)

# --- report ---
lines = []
lines.append("# Unlimited-OCR test report\n")
lines.append(f"- Date: {datetime.now():%Y-%m-%d %H:%M}")
lines.append(f"- Model: `baidu/Unlimited-OCR` (v1), bf16, Transformers path")
lines.append(f"- Mode: `{args.mode}` ({CFG})")
lines.append(f"- Machine: {torch.cuda.get_device_name(0)} (8 GB VRAM), "
             f"{psutil.cpu_count(logical=True)} logical CPUs, "
             f"{psutil.virtual_memory().total / 2**30:.1f} GiB RAM")
lines.append(f"- Images: {len(images)}\n")

lines.append("## Summary\n")
lines.append("| Image | Time (s) | Peak VRAM alloc (GiB) | Peak VRAM reserved (GiB) | Status |")
lines.append("|---|---|---|---|---|")
for r in results:
    status = "ok" if not r["error"] else f"error: {r['error']}"
    lines.append(f"| {os.path.basename(r['file'])} | {r['seconds']:.1f} | "
                 f"{r['peak_alloc']:.2f} | {r['peak_res']:.2f} | {status} |")
lines.append(f"| **Total inference** | {sum(r['seconds'] for r in results):.1f} | | | |\n")

lines.append("## Resource usage\n")
lines.append("| Phase | GPU util % | GPU memory (MiB) | GPU power (W) | GPU temp (C) | System CPU % | "
             "System RAM used (GiB) | Process CPU % | Process RAM RSS (GiB) |")
lines.append("|---|---|---|---|---|---|---|---|---|")


def row(label, s):
    return (f"| {label} | {fmt(s['gpu_util'], '', 0)} | {fmt(s['gpu_mem_mib'], '', 0)} | "
            f"{fmt(s['gpu_power_w'], '', 1)} | {fmt(s['gpu_temp_c'], '', 0)} | "
            f"{fmt(s['sys_cpu'], '', 0)} | {fmt(s['sys_ram_used_gib'], '', 2)} | "
            f"{fmt(s['proc_cpu'], '', 0)} | {fmt(s['proc_rss_gib'], '', 2)} |")


lines.append(row("Model load", load_stats))
for r in results:
    lines.append(row(f"Infer: {os.path.basename(r['file'])}", r["stats"]))
lines.append(row("**Whole run**", overall))
lines.append("")
lines.append(f"- VRAM allocated after loading the model: {vram_after_load:.2f} GiB")
lines.append(f"- Model load time: {load_t1 - load_t0:.1f} s")
lines.append(f"- Total wall time (incl. load): {run_end - run_start:.1f} s")
lines.append(f"- Sampling interval: {args.interval} s, {len(sampler.rows)} samples")
lines.append("- Process CPU % is summed over cores (100% = one full core), "
             "system CPU % is across all cores.\n")

lines.append("## Transcriptions\n")
for r in results:
    lines.append(f"### {os.path.basename(r['file'])}\n")
    lines.append(f"Input: `{r['file']}`  \nOutput folder: `{r['out_dir']}`\n")
    if r["error"]:
        lines.append(f"**Error:** {r['error']}\n")
    if r["text"]:
        lines.append("```")
        lines.append(r["text"].strip())
        lines.append("```\n")
    else:
        lines.append("_No transcription file was written._\n")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"report written to {REPORT}")
