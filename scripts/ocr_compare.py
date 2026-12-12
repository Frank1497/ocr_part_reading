"""Run PaddleOCR on one image and print the reading, the time, and the callout sheet.

Usage: python scripts/ocr_compare.py <image_path>

The annotated sheet is an architectural-style markup: each detected word is
underlined, and a leader arrow runs from that underline to a filled box
containing the text PaddleOCR predicted.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if len(sys.argv) != 2:
    raise SystemExit("usage: python scripts/ocr_compare.py <image_path>")
image = os.path.abspath(sys.argv[1])
if not os.path.isfile(image):
    raise SystemExit(f"image not found: {image}")

python = os.path.join(ROOT, ".venv-paddle", "bin", "python")
worker = os.path.join(ROOT, "scripts", "ocr_worker.py")

proc = subprocess.run([python, worker, "paddleocr", image], capture_output=True, text=True)
result = None
for line in proc.stdout.splitlines():
    if line.startswith("RESULT:"):
        result = json.loads(line[len("RESULT:"):])
if result is None:
    err = proc.stderr.strip().splitlines()
    reason = err[-1] if err else f"exit code {proc.returncode}"
    raise SystemExit(f"paddleocr: ERROR ({reason})")

answer = result["answer"].strip().replace("\n", " | ") or "(no text)"
print(f"paddleocr: {answer} -> time taken: {result['infer_seconds']:.2f} s", flush=True)
print(f"annotated: {result['annotated']}", flush=True)
