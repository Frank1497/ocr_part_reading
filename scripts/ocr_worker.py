"""Run PaddleOCR on one image and draw an architectural callout sheet.

Usage: python scripts/ocr_worker.py paddleocr <image_path>

Each detected word is underlined on the photo. A leader with a filled
arrowhead runs from the middle of that underline to a filled box that
holds the predicted text. The last stdout line is "RESULT:<json>".
"""
import json
import os
import sys
import time

import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    import zxingcpp
except ImportError:
    zxingcpp = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

_OCR = None


def load_font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def as_quad(poly):
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(pts) < 4:
        return None
    if len(pts) == 4:
        return pts
    # Word polygons with more than four corners: use the min-area ends.
    rect = np.array(
        [
            [pts[:, 0].min(), pts[:, 1].min()],
            [pts[:, 0].max(), pts[:, 1].min()],
            [pts[:, 0].max(), pts[:, 1].max()],
            [pts[:, 0].min(), pts[:, 1].max()],
        ],
        dtype=float,
    )
    return rect


def unit(vector):
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        return np.array([0.0, -1.0])
    return vector / length


def draw_callouts(image, texts, polys, dest):
    """Underline each word and leader-note the prediction beside the photo."""
    photo = image.convert("RGB")
    width, height = photo.size
    font = load_font(18)
    probe = ImageDraw.Draw(photo)
    notes = []
    for text, poly in zip(texts, polys):
        cleaned = str(text).strip()
        quad = as_quad(poly)
        if not cleaned or quad is None:
            continue
        # Paddle quads are top-left, top-right, bottom-right, bottom-left.
        baseline = quad[2] - quad[3]
        outward = unit(quad[2] + quad[3] - quad[0] - quad[1])
        start = quad[3] + outward * 3
        end = quad[2] + outward * 3
        along = unit(baseline)
        start = start - along * 4
        end = end + along * 4
        left, top, right, bottom = probe.textbbox((0, 0), cleaned, font=font)
        box_w = (right - left) + 16
        box_h = (bottom - top) + 12
        notes.append(
            {
                "text": cleaned,
                "start": start,
                "end": end,
                "tip": (start + end) / 2,
                "outward": outward,
                "anchor_y": float(((start + end) / 2)[1]),
                "box_w": box_w,
                "box_h": box_h,
            }
        )

    margin = 48 + (max((note["box_w"] for note in notes), default=80))
    notes.sort(key=lambda note: note["anchor_y"])
    cursor = 16.0
    for note in notes:
        desired = note["anchor_y"] - note["box_h"] / 2
        top = max(cursor, desired)
        note["box"] = (width + 24, top, width + 24 + note["box_w"], top + note["box_h"])
        cursor = top + note["box_h"] + 10
    sheet_h = max(height, int(cursor + 16))
    sheet = Image.new("RGB", (width + margin, sheet_h), (255, 255, 255))
    sheet.paste(photo, (0, 0))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(0, 0, 0), width=1)

    for note in notes:
        tip_f = np.asarray(note["tip"], dtype=float)
        start = tuple(np.round(note["start"]).astype(int))
        end = tuple(np.round(note["end"]).astype(int))
        box = note["box"]
        # Leave the underline on its normal, so the leader is not a continuation of it.
        stub = tip_f + np.asarray(note["outward"], dtype=float) * 26
        shoulder_y = int((box[1] + box[3]) / 2)
        landing = np.array([box[0] - 18, shoulder_y], dtype=float)
        tip = tuple(np.round(tip_f).astype(int))
        stub_i = tuple(np.round(stub).astype(int))
        landing_i = tuple(np.round(landing).astype(int))

        for color, width_px in (((255, 255, 255), 5), ((0, 0, 0), 2)):
            draw.line((start, end), fill=color, width=width_px)
            draw.line((tip, stub_i), fill=color, width=width_px)
            draw.line((stub_i, landing_i), fill=color, width=width_px)
            draw.line((landing_i, (box[0], shoulder_y)), fill=color, width=width_px)

        direction = unit(tip_f - stub)
        perp = np.array([-direction[1], direction[0]])
        head = 11.0
        wing = 4.5
        back = np.array(tip, dtype=float) - direction * head
        p2 = tuple(np.round(back + perp * wing).astype(int))
        p3 = tuple(np.round(back - perp * wing).astype(int))
        draw.polygon((tip, p2, p3), fill=(0, 0, 0))

        draw.rectangle(box, fill=(255, 255, 255), outline=(0, 0, 0), width=1)
        draw.text((box[0] + 8, box[1] + 5), note["text"], fill=(0, 0, 0), font=font)

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    sheet.save(dest, quality=95)


def get_ocr():
    global _OCR
    if _OCR is None:
        # Small detector, small English recognizer, CPU only. Four threads is the
        # fast point for this pair; more threads add overhead on a small CPU.
        # The long side is capped at 640 so a whole label stays under a second
        # on this machine. A drawn region is read at its own size.
        cores = os.cpu_count() or 4
        threads = 4 if cores >= 4 else cores
        _OCR = PaddleOCR(
            device="cpu",
            enable_mkldnn=True,
            cpu_threads=threads,
            text_detection_model_name="PP-OCRv4_mobile_det",
            text_recognition_model_name="en_PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_det_limit_side_len=640,
            text_det_limit_type="max",
        )
        list(_OCR.predict(np.zeros((48, 192, 3), dtype=np.uint8)))
    return _OCR


def recognize(image):
    """Read an RGB image whose pixels are already upright."""
    ocr = get_ocr()
    rgb = np.asarray(image.convert("RGB"))
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    started = time.time()
    results = list(ocr.predict(bgr))

    texts = []
    polys = []
    for result in results:
        texts.extend(list(result.get("rec_texts", [])))
        found = result.get("rec_polys")
        if found is None:
            found = result.get("dt_polys") or []
        polys.extend(list(found))
    return texts, polys, time.time() - started


_CODE_LABELS = {
    "QRCode": "QR",
    "QR Code": "QR",
    "MicroQRCode": "QR",
    "Micro QR Code": "QR",
    "DataMatrix": "Data Matrix",
    "Data Matrix": "Data Matrix",
}


def read_codes(image):
    """Read QR and Data Matrix symbols on an upright RGB image."""
    if zxingcpp is None:
        return []
    rgb = np.asarray(image.convert("RGB"))
    try:
        found = zxingcpp.read_barcodes(rgb)
    except Exception:
        return []
    codes = []
    seen = set()
    for item in found:
        label = _CODE_LABELS.get(str(item.format))
        text = str(item.text or "").strip()
        if not label or not text or (label, text) in seen:
            continue
        seen.add((label, text))
        codes.append({"kind": label, "text": text})
    return codes


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "paddleocr":
        raise SystemExit("usage: python scripts/ocr_worker.py paddleocr <image_path>")
    image_path = os.path.abspath(sys.argv[2])

    t_load = time.time()
    get_ocr()
    load_s = time.time() - t_load

    # Editors often "rotate" a JPEG by setting the EXIF orientation flag and
    # leaving the pixels as they were. OpenCV ignores that flag, and a saved
    # sheet with no flag then looks rotated next to the preview. Bake the
    # flag into the pixels first, then run OCR on that upright image.
    upright = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    texts, polys, infer_s = recognize(upright)

    stem = os.path.splitext(os.path.basename(image_path))[0]
    annotated = os.path.join(ROOT, "test_io", "compare", "paddle", f"{stem}_annotated.jpg")
    draw_callouts(upright, texts, polys, annotated)

    answer = "\n".join(str(text) for text in texts)
    print(
        "RESULT:"
        + json.dumps(
            {
                "model": "paddleocr",
                "answer": answer,
                "infer_seconds": infer_s,
                "load_seconds": load_s,
                "annotated": annotated,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
