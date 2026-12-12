"""Live Baumer bench. The photo bench on port 8765 is a different program.

Usage: python camera_bench/server.py

Open http://127.0.0.1:8766
"""

import base64
import json
import os
import sys
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, "scripts"))
sys.path.insert(0, HERE)

from camera import Camera, prepare_frame
from ocr_worker import draw_callouts, get_ocr, recognize

PAGE = os.path.join(HERE, "ui", "index.html")
OUT = os.path.join(HERE, "out")
HOST = "0.0.0.0"
PORT = 8766
MAX_BODY = 1_000_000

CAMERA = Camera()
OCR_LOCK = threading.Lock()
READY = {"ok": False, "error": None}


def preload():
    try:
        get_ocr()
        READY["ok"] = True
    except Exception as exc:
        READY["error"] = str(exc)
        traceback.print_exc()


def read_request(payload):
    try:
        rotation = int(payload.get("rotation") or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("The rotation is not valid.") from exc
    if rotation not in (0, 90, 180, 270):
        raise ValueError("The rotation is not valid.")
    roi = payload.get("roi")
    if roi is None:
        return rotation, None
    if not isinstance(roi, dict):
        raise ValueError("The region is not valid.")
    try:
        box = {key: float(roi[key]) for key in ("x", "y", "w", "h")}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The region is not valid.") from exc
    if box["w"] < 8 or box["h"] < 8:
        return rotation, None
    return rotation, box


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _bytes(self, status, body, content_type, extra=None):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for key, value in extra:
                self.send_header(key, value)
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
        if path == "/api/live.jpg":
            jpeg = CAMERA.preview_jpeg()
            if not jpeg:
                self._json(404, {"error": "No frame yet."})
                return
            self._bytes(200, jpeg, "image/jpeg")
            return
        self._json(404, {"error": "Not found."})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > MAX_BODY:
            self._json(413, {"error": "The request is too large."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except Exception:
            self._json(400, {"error": "The request could not be read."})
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
                return
            if serial or model:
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
        if not READY["ok"]:
            self._json(503, {"error": READY["error"] or "OCR is still loading."})
            return
        try:
            rotation, roi = read_request(payload)
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        shot = CAMERA.snapshot()
        if shot is None:
            self._json(409, {"error": "The camera has no frame yet."})
            return
        try:
            image = prepare_frame(shot["image"], rotation, roi, shot["preview"])
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return

        job = uuid.uuid4().hex[:12]
        source = os.path.join(OUT, f"{job}.jpg")
        annotated = os.path.join(OUT, f"{job}_annotated.jpg")
        try:
            os.makedirs(OUT, exist_ok=True)
            image.save(source, quality=95)
            with OCR_LOCK:
                texts, polys, seconds = recognize(image)
                draw_callouts(image, texts, polys, annotated)
        except Exception:
            traceback.print_exc()
            self._json(500, {"error": "The reader stopped on this photo. Try the whole photo, or a larger region."})
            return

        lines = [str(text).strip() for text in texts if str(text).strip()]
        with open(annotated, "rb") as handle:
            sheet = base64.b64encode(handle.read()).decode("ascii")
        self._json(
            200,
            {
                "lines": lines,
                "answer": "\n".join(lines),
                "seconds": round(seconds, 2),
                "annotated": "data:image/jpeg;base64," + sheet,
            },
        )


def main():
    threading.Thread(target=preload, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Live bench: http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
