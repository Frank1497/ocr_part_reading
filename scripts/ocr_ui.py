"""Local workbench: rotate a photo, draw regions, then read them.

Usage: .venv-paddle/bin/python scripts/ocr_ui.py

Open http://127.0.0.1:8765
"""
import base64
import io
import json
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "camera_bench"))
os.chdir(ROOT)

from align import FeatureLock, warp_region
from camera import Camera, prepare_frame
from ocr_worker import draw_callouts, get_ocr, read_codes, recognize

PAGE = os.path.join(ROOT, "scripts", "ui", "index.html")
OUT = os.path.join(ROOT, "test_io", "ui")
HOST = "0.0.0.0"
PORT = 8765
MAX_BODY = 25_000_000
MAX_REGIONS = 12

LOCK = threading.Lock()
CAMERA = Camera()
FEATURES = FeatureLock(os.path.join(ROOT, "locks"))
READY = {"ok": False, "error": None}


def preload():
    try:
        get_ocr()
        READY["ok"] = True
    except Exception as exc:
        READY["error"] = str(exc)
        traceback.print_exc()


def read_job(payload):
    raw = payload.get("image", "")
    if "," in raw:
        raw = raw.split(",", 1)[1]
    if not raw:
        raise ValueError("Choose an image first.")
    try:
        blob = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError("The image could not be read.") from exc
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(blob))).convert("RGB")
    instruction = str(payload.get("instruction") or "").strip()
    if not instruction:
        instruction = "Read all visible text."
    name = os.path.basename(str(payload.get("filename") or "upload"))
    return image, instruction, name


def region_boxes(payload):
    """Return the drawn regions. An empty list means the whole picture."""
    raw = payload.get("rois")
    if raw is None and payload.get("roi") is not None:
        raw = [payload.get("roi")]
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("The region is not valid.")
    if len(raw) > MAX_REGIONS:
        raise ValueError("Use 12 regions or fewer.")
    boxes = []
    for roi in raw:
        if not isinstance(roi, dict):
            raise ValueError("The region is not valid.")
        points = roi.get("points")
        if isinstance(points, list) and len(points) == 4:
            try:
                parsed = [{"x": float(point["x"]), "y": float(point["y"])} for point in points]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("The region is not valid.") from exc
            boxes.append(_tagged(roi, {"points": parsed}))
            continue
        try:
            box = {key: float(roi[key]) for key in ("x", "y", "w", "h")}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("The region is not valid.") from exc
        if box["w"] >= 8 and box["h"] >= 8:
            boxes.append(_tagged(roi, box))
    return boxes


def _tagged(roi, shape):
    lock_name = str(roi.get("lock") or "").strip()
    label = str(roi.get("label") or "").strip()
    if lock_name:
        shape["lock"] = lock_name
    if label:
        shape["label"] = label
    if roi.get("extract"):
        shape["extract"] = True
    return shape


def _crop_label(shape, index):
    label = shape.get("label") or "Region %s" % index
    return label, shape.get("lock") or ""


def crop_shape(image, rotation, shape, preview_size):
    """Crop an axis-aligned region, or straighten a region that followed the part."""
    if shape.get("points"):
        return warp_region(image, rotation, shape["points"], preview_size)
    return prepare_frame(image, rotation, shape, preview_size)


def camera_crops(payload):
    """Copy the camera frame that is current when Read is clicked, once per region."""
    try:
        rotation = int(payload.get("rotation") or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("The rotation is not valid.") from exc
    if rotation not in (0, 90, 180, 270):
        raise ValueError("The rotation is not valid.")
    boxes = region_boxes(payload)
    shot = CAMERA.snapshot()
    if shot is None:
        raise LookupError("The camera has no frame yet.")
    if not boxes:
        image = prepare_frame(shot["image"], rotation, None, shot["preview"])
        return [("Whole picture", "", image)]
    crops = []
    for index, box in enumerate(boxes, start=1):
        label, lock_name = _crop_label(box, index)
        image = crop_shape(shot["image"], rotation, box, shot["preview"])
        crops.append((label, lock_name, image))
    return crops


def photo_crops(image, boxes):
    """Crop a photo that the page already rotated. Regions use that photo's pixels."""
    if not boxes:
        return [("Whole picture", "", image)]
    crops = []
    for index, box in enumerate(boxes, start=1):
        label, lock_name = _crop_label(box, index)
        crops.append((label, lock_name, crop_shape(image, 0, box, image.size)))
    return crops


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _bytes(self, status, body, content_type, cache=None):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if cache:
            self.send_header("Cache-Control", cache)
        self.end_headers()
        try:
            self.wfile.write(data)
        except BrokenPipeError:
            return

    def _json(self, status, payload):
        self._bytes(status, json.dumps(payload, ensure_ascii=False), "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            with open(PAGE, "rb") as handle:
                self._bytes(200, handle.read(), "text/html; charset=utf-8")
            return
        if path == "/api/health":
            self._json(200, {"ready": READY["ok"], "error": READY["error"]})
            return
        if path == "/api/camera":
            self._json(200, CAMERA.status())
            return
        if path == "/api/usb":
            self._json(200, CAMERA.usb_cameras())
            return
        if path == "/api/gige":
            self._json(200, CAMERA.gige_cameras())
            return
        if path == "/api/locks":
            self._json(200, FEATURES.catalog())
            return
        if path == "/api/track":
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            confidence = 70
            for part in query.split("&"):
                if part.startswith("confidence="):
                    try:
                        confidence = int(part.split("=", 1)[1])
                    except ValueError:
                        confidence = 70
            shot = CAMERA.snapshot()
            if shot is None:
                self._json(200, {"locked": False, "held": False, "error": "The camera has no frame yet."})
                return
            self._json(200, FEATURES.track(shot["image"], shot["preview"], confidence))
            return
        if path == "/api/live.jpg":
            jpeg = CAMERA.preview_jpeg()
            if not jpeg:
                self._json(404, {"error": "No frame yet."})
                return
            self._bytes(200, jpeg, "image/jpeg", "no-store")
            return
        self._json(404, {"error": "Not found."})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > MAX_BODY:
            self._json(413, {"error": "Image is too large."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except Exception:
            self._json(400, {"error": "The request could not be read."})
            return
        if path == "/api/features":
            if payload.get("unlock"):
                self._json(200, FEATURES.clear())
                return
            if payload.get("drop"):
                self._json(200, FEATURES.drop_last())
                return
            try:
                rotation = int(payload.get("rotation") or 0)
            except (TypeError, ValueError):
                self._json(400, {"error": "The rotation is not valid."})
                return
            if rotation not in (0, 90, 180, 270):
                self._json(400, {"error": "The rotation is not valid."})
                return
            try:
                rois = region_boxes(payload)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            if not rois:
                self._json(400, {"error": "Draw a region, then run the feature extractor."})
                return
            if payload.get("image"):
                image, _, _ = read_job(payload)
                self._json(200, FEATURES.grab(image, image.size, 0, rois))
                return
            shot = CAMERA.snapshot()
            if shot is None:
                self._json(409, {"error": "The camera has no frame yet."})
                return
            self._json(200, FEATURES.grab(shot["image"], shot["preview"], rotation, rois))
            return
        if path == "/api/locks":
            if payload.get("delete"):
                self._json(200, FEATURES.delete(payload.get("id")))
                return
            self._json(200, FEATURES.save(payload.get("name")))
            return
        if path == "/api/apply":
            try:
                confidence = int(payload.get("confidence") if payload.get("confidence") is not None else 70)
            except (TypeError, ValueError):
                confidence = 70
            if payload.get("image"):
                image, _, _ = read_job(payload)
            else:
                shot = CAMERA.snapshot()
                if shot is None:
                    self._json(409, {"error": "The camera has no frame yet."})
                    return
                try:
                    rotation = int(payload.get("rotation") or 0)
                except (TypeError, ValueError):
                    rotation = 0
                if rotation not in (0, 90, 180, 270):
                    rotation = 0
                image = shot["image"]
                if rotation:
                    image = image.rotate(-rotation, expand=True)
                preview = shot["preview"]
                if rotation % 180:
                    preview = (preview[1], preview[0])
                if image.size != tuple(preview):
                    image = image.resize(tuple(preview), Image.Resampling.BILINEAR)
            ids = payload.get("ids")
            if ids is not None and not isinstance(ids, list):
                ids = None
            self._json(200, FEATURES.apply(image, confidence, ids))
            return
        if path == "/api/camera":
            serial = str(payload.get("serial") or "").strip()
            model = str(payload.get("model") or "").strip()
            kind = str(payload.get("kind") or "").strip().lower()
            if kind == "gige":
                address = str(payload.get("ip") or "").strip() or serial or model
                result = CAMERA.connect(address, "gige")
                if not result.get("connected") and serial and serial != address:
                    result = CAMERA.connect(serial, "gige")
                self._json(200, result)
            elif serial or model:
                result = CAMERA.connect(serial or model, "usb")
                if (
                    not result.get("connected")
                    and model
                    and model != (serial or model)
                    and not getattr(CAMERA, "_usb_gave_up", False)
                ):
                    result = CAMERA.connect(model, "usb")
                self._json(200, result)
            else:
                self._json(200, CAMERA.connect(str(payload.get("ip") or ""), "ip"))
            return
        if path != "/api/ocr":
            self._json(404, {"error": "Not found."})
            return
        try:
            boxes = region_boxes(payload)
            if payload.get("image"):
                image, instruction, name = read_job(payload)
                crops = photo_crops(image, boxes)
            else:
                instruction = ""
                name = "camera"
                crops = camera_crops(payload)
        except LookupError as exc:
            self._json(409, {"error": str(exc)})
            return
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        except Exception:
            traceback.print_exc()
            self._json(400, {"error": "The image could not be read."})
            return
        if not READY["ok"]:
            self._json(503, {"error": READY["error"] or "OCR is still loading."})
            return

        job = uuid.uuid4().hex[:12]
        regions = []
        all_lines = []
        all_codes = []
        total = 0.0
        saved = []
        try:
            os.makedirs(OUT, exist_ok=True)
            with LOCK:
                for index, (label, lock_name, crop) in enumerate(crops, start=1):
                    source = os.path.join(OUT, "%s_%s.jpg" % (job, index))
                    annotated = os.path.join(OUT, "%s_%s_annotated.jpg" % (job, index))
                    crop.save(source, quality=95)
                    texts, polys, seconds = recognize(crop)
                    draw_callouts(crop, texts, polys, annotated)
                    code_started = time.time()
                    codes = read_codes(crop)
                    seconds += time.time() - code_started
                    lines = [str(text).strip() for text in texts if str(text).strip()]
                    with open(annotated, "rb") as handle:
                        sheet = "data:image/jpeg;base64," + base64.b64encode(handle.read()).decode("ascii")
                    regions.append({
                        "label": label,
                        "lock": lock_name,
                        "lines": lines,
                        "codes": codes,
                        "seconds": round(seconds, 2),
                        "annotated": sheet,
                    })
                    saved.append({
                        "label": label,
                        "lock": lock_name,
                        "lines": lines,
                        "codes": codes,
                        "seconds": round(seconds, 2),
                        "source": source,
                        "annotated": annotated,
                    })
                    all_lines.extend(lines)
                    all_codes.extend(codes)
                    total += seconds
        except Exception:
            traceback.print_exc()
            self._json(500, {"error": "The reader stopped on this photo. Try the whole photo, or a larger region."})
            return

        with open(os.path.join(OUT, "%s.json" % job), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "instruction": instruction,
                    "filename": name,
                    "lines": all_lines,
                    "codes": all_codes,
                    "seconds": total,
                    "regions": saved,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        self._json(
            200,
            {
                "instruction": instruction,
                "lines": all_lines,
                "codes": all_codes,
                "regions": regions,
                "answer": "\n".join(all_lines),
                "seconds": round(total, 2),
                "annotated": regions[0]["annotated"] if regions else "",
            },
        )


def main():
    threading.Thread(target=preload, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"OCR workbench: http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
