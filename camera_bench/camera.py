"""Baumer camera. The grab loop keeps running while a caller copies one frame."""

import io
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image

from logs import LOG_PATH, log_error, log_line


def _usb_producer_folders():
    """Camera Explorer's driver first, then the copy shipped with this app."""
    folders = []
    for root in (
        os.environ.get("ProgramFiles", ""),
        os.environ.get("ProgramFiles(x86)", ""),
        r"C:\Program Files",
        r"C:\Program Files (x86)",
    ):
        if not root:
            continue
        folders.append(os.path.join(root, "Baumer Camera Explorer"))
        folders.append(os.path.join(root, "Baumer", "Camera Explorer"))
    here = os.path.dirname(os.path.abspath(__file__))
    folders.append(os.path.join(os.path.dirname(here), "runtime", "Lib", "site-packages", "neoapi"))
    for entry in list(sys.path):
        folders.append(os.path.abspath(os.path.join(entry, "neoapi")))
    return folders


def _prefer_bundled_producer():
    """Load one USB producer. Two producers at once make the camera list come back empty."""
    seen = []
    for folder in _usb_producer_folders():
        folder = os.path.abspath(folder)
        if folder in seen:
            continue
        seen.append(folder)
        if os.path.isfile(os.path.join(folder, "bgapi2_usb.cti")):
            os.environ["GENICAM_GENTL64_PATH"] = folder
            log_line("USB producer %s" % folder)
            return
    log_line("USB producer file was not found")


_prefer_bundled_producer()

try:
    import neoapi
except ImportError:
    neoapi = None

PREVIEW_LONG_SIDE = 1280
_CONNECT_WAIT = 8
_USB_FRAME_WAIT = 10
_USB_FAIL = (
    "The USB camera did not open. Close Baumer Camera Explorer if it is open, "
    "then click Connect USB again. Details are in logs\\camera.txt."
)


def to_rgb(array, swap_rb):
    """Return a copied uint8 RGB array. Baumer BGR8 frames are swapped."""
    values = np.asarray(array)
    if values.ndim == 3 and values.shape[2] == 1:
        values = values[:, :, 0]
    if values.ndim == 2:
        rgb = np.repeat(values[:, :, None], 3, axis=2)
    elif values.ndim == 3 and values.shape[2] >= 3:
        rgb = values[:, :, :3]
        if swap_rb:
            rgb = rgb[:, :, ::-1]
    else:
        raise ValueError("This frame format is not supported.")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb).copy()


def _frame_rgb(image, swap_rb):
    """Turn one camera image into RGB. A VCXU Bayer frame is converted first."""
    try:
        pixel_format = str(image.GetPixelFormat() or "")
    except Exception:
        pixel_format = ""
    if pixel_format.startswith("Bayer"):
        for target, swap in (("BGR8", True), ("RGB8", False)):
            try:
                if image.IsPixelFormatAvailable(target):
                    image = image.Convert(target)
                    swap_rb = swap
                    break
            except Exception:
                continue
    return to_rgb(image.GetNPArray(), swap_rb)


def make_preview(rgb):
    """JPEG for the page. The long side stays within PREVIEW_LONG_SIDE."""
    image = Image.fromarray(rgb, "RGB")
    width, height = image.size
    long_side = max(width, height)
    if long_side > PREVIEW_LONG_SIDE:
        scale = PREVIEW_LONG_SIDE / float(long_side)
        image = image.resize(
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            Image.Resampling.BILINEAR,
        )
    handle = io.BytesIO()
    image.save(handle, format="JPEG", quality=75)
    return image.size, handle.getvalue()


def prepare_frame(image, rotation, roi, preview_size):
    """Rotate a full frame, then crop a region measured on the preview."""
    if rotation not in (0, 90, 180, 270):
        raise ValueError("The rotation is not valid.")
    if rotation:
        image = image.rotate(-rotation, expand=True)
    if not roi:
        return image
    preview_w, preview_h = preview_size
    if rotation % 180:
        preview_w, preview_h = preview_h, preview_w
    if preview_w <= 0 or preview_h <= 0:
        raise ValueError("The region is not valid.")
    scale_x = image.width / float(preview_w)
    scale_y = image.height / float(preview_h)
    x = int(round(float(roi["x"]) * scale_x))
    y = int(round(float(roi["y"]) * scale_y))
    w = int(round(float(roi["w"]) * scale_x))
    h = int(round(float(roi["h"]) * scale_y))
    x = max(0, min(image.width - 1, x))
    y = max(0, min(image.height - 1, y))
    w = max(1, min(image.width - x, w))
    h = max(1, min(image.height - y, h))
    return image.crop((x, y, x + w, y + h))


def _set_free_run(cam, kind="usb"):
    """Leave the camera free-running and prefer a color format the page can show."""
    try:
        cam.f.TriggerMode.SetString("Off")
    except Exception:
        pass
    if kind in ("gige", "ip"):
        try:
            cam.f.AcquisitionStop.Execute()
        except Exception:
            pass
        try:
            cam.f.GevSCPSPacketSize.Set(1500)
            log_line("GigE packet size 1500")
        except Exception:
            log_line("GigE packet size left unchanged")
    chosen = "BGR8"
    for name in ("BGR8", "RGB8", "Mono8"):
        try:
            cam.f.PixelFormat.SetString(name)
            chosen = name
            break
        except Exception:
            continue
    try:
        cam.f.AcquisitionStart.Execute()
    except Exception:
        pass
    return chosen


def _exc_text(exc):
    parts = [type(exc).__name__]
    if hasattr(exc, "GetDescription"):
        try:
            text = str(exc.GetDescription() or "").strip()
            if text:
                parts.append(text)
        except Exception:
            pass
    text = str(exc).strip()
    if text and text not in parts:
        parts.append(text)
    return " | ".join(parts)


def _info_text(device, name):
    try:
        return str(getattr(device, name)() or "").strip()
    except Exception:
        return ""


def _device_line(device):
    return "tl=%s vendor=%s model=%s serial=%s" % (
        _info_text(device, "GetTLType") or "?",
        _info_text(device, "GetVendorName") or "?",
        _info_text(device, "GetModelName") or "?",
        _info_text(device, "GetSerialNumber") or "?",
    )


def _listed_devices(listing):
    try:
        listing.Refresh()
    except Exception:
        log_error("Camera list could not be refreshed")
    try:
        return list(listing)
    except Exception:
        log_error("Camera list could not be read")
        return []


def _usb_camera(device):
    """Return a Baumer USB camera, or None when the device is GigE or another brand."""
    kind = _info_text(device, "GetTLType").upper()
    if "GIGE" in kind or kind == "GEV":
        return None
    vendor = _info_text(device, "GetVendorName").lower()
    if vendor and "baumer" not in vendor:
        return None
    guid = _info_text(device, "GetUSB3VisionGUID")
    port = _info_text(device, "GetUSBPortID")
    model = _info_text(device, "GetModelName") or "Baumer USB"
    serial = _info_text(device, "GetSerialNumber")
    usb_name = "VCX" in model.upper() or "U3V" in kind or "USB" in kind
    if not vendor and not (guid or port or usb_name):
        return None
    connect_id = serial or _info_text(device, "GetId") or model
    if not connect_id:
        return None
    return {"id": connect_id, "serial": serial, "model": model, "port": port}


def _gige_camera(device):
    """Return a Baumer GigE camera, or None when the device is USB or another brand."""
    kind = _info_text(device, "GetTLType").upper()
    if "GIGE" not in kind and kind != "GEV":
        return None
    vendor = _info_text(device, "GetVendorName").lower()
    if vendor and "baumer" not in vendor:
        return None
    model = _info_text(device, "GetModelName") or "Baumer GigE"
    serial = _info_text(device, "GetSerialNumber")
    ip = _info_text(device, "GetGevIpAddress")
    if ip == "0.0.0.0":
        ip = ""
    connect_id = ip or serial or _info_text(device, "GetId") or model
    if not connect_id:
        return None
    return {
        "id": connect_id,
        "serial": serial,
        "model": model,
        "ip": ip,
        "mac": _info_text(device, "GetGevMACAddress"),
    }


class Camera:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._cam = None
        self._generation = 0
        self._latest = None
        self._jpeg = None
        self._frames = 0
        self._connected = False
        self._error = None
        self._ip = ""
        self._swap_rb = True
        self._full_size = (0, 0)
        self._preview_size = (0, 0)
        self._proc = None
        self._usb_dir = None
        self._connect_lock = threading.Lock()

    def status(self):
        with self._lock:
            connected = bool(self._connected and self._frames > 0 and self._jpeg)
            return {
                "connected": connected,
                "ip": self._ip,
                "error": None if connected else self._error,
                "sdk": neoapi is not None,
                "width": self._full_size[0],
                "height": self._full_size[1],
                "previewWidth": self._preview_size[0],
                "previewHeight": self._preview_size[1],
            }

    def _search(self, label, accept):
        """Refresh the Baumer device list and keep the cameras accept() returns."""
        if neoapi is None:
            log_line("%s search skipped: neoAPI is not installed" % label)
            return {"cameras": [], "error": "The Baumer neoAPI package is not installed."}
        found = []
        seen = set()
        log_line("%s search started" % label)
        try:
            listing = neoapi.CamInfoList_Get()
            devices = _listed_devices(listing)
            if not devices:
                time.sleep(0.5)
                devices = _listed_devices(listing)
            log_line("%s search saw %s device(s)" % (label, len(devices)))
            for device in devices:
                log_line("%s saw %s" % (label, _device_line(device)))
                try:
                    camera = accept(device)
                except Exception:
                    log_error("%s camera could not be read" % label)
                    continue
                if camera is None or camera["id"] in seen:
                    continue
                seen.add(camera["id"])
                found.append(camera)
        except Exception:
            log_error("%s search failed" % label)
            return {"cameras": [], "error": "%s cameras could not be listed." % label}
        return found

    def usb_cameras(self):
        """List Baumer cameras on USB3 Vision. GigE cameras are left out."""
        found = self._search("USB", _usb_camera)
        if isinstance(found, dict):
            return found
        if not found:
            log_line("USB search found no Baumer camera")
            return {
                "cameras": [],
                "error": "No Baumer USB camera was found. Close Baumer Camera Explorer if it has the camera open, then search again.",
            }
        log_line(
            "USB search found "
            + ", ".join("%s serial %s" % (camera["model"], camera["serial"] or camera["id"]) for camera in found)
        )
        return {"cameras": found, "error": None}

    def gige_cameras(self):
        """List Baumer cameras on GigE Vision. USB cameras are left out."""
        found = self._search("GigE", _gige_camera)
        if isinstance(found, dict):
            return found
        if not found:
            log_line("GigE search found no Baumer camera")
            return {
                "cameras": [],
                "error": "No Baumer GigE camera was found. Close Baumer Camera Explorer if it has the camera open, then search again.",
            }
        log_line(
            "GigE search found "
            + ", ".join(
                "%s serial %s ip %s" % (camera["model"], camera["serial"] or camera["id"], camera["ip"] or "(none)")
                for camera in found
            )
        )
        return {"cameras": found, "error": None}

    def connect(self, address, kind="ip"):
        address = str(address or "").strip()
        if kind == "usb":
            missing = "Choose a USB camera."
            failed = "The USB camera did not connect. Close Baumer Camera Explorer if it is using the camera, then try again."
        elif kind == "gige":
            missing = "Choose a GigE camera."
            failed = "The GigE camera did not connect. Close Baumer Camera Explorer if it is using the camera, then try again."
        else:
            missing = "Enter the camera IP."
            failed = "The camera did not connect."
        log_line("Connect %s address %s" % (kind, address or "(empty)"))
        if not self._connect_lock.acquire(blocking=False):
            log_line("Connect already running for %s" % (address or "(empty)"))
            self._connect_lock.acquire()
            self._connect_lock.release()
            return self.status()
        try:
            return self._connect_locked(address, kind, missing, failed)
        finally:
            self._connect_lock.release()

    def _connect_locked(self, address, kind, missing, failed):
        with self._lock:
            already = self._ip == address and self._frames > 0 and self._jpeg
        if already:
            log_line("Camera already open %s" % address)
            return self.status()
        if not address or len(address) > 256:
            self.disconnect()
            with self._lock:
                self._error = missing
            return self.status()
        if neoapi is None:
            self.disconnect()
            with self._lock:
                self._ip = address
                self._error = "The Baumer neoAPI package is not installed."
            return self.status()
        self.disconnect()
        self._generation += 1
        generation = self._generation
        holder = {}

        def attempt():
            try:
                cam = neoapi.Cam()
                cam.Connect(address)
                holder["format"] = _set_free_run(cam, kind)
                holder["cam"] = cam
            except Exception as exc:
                detail = _exc_text(exc)
                log_line("Camera connect failed for %s: %s" % (address, detail))
                holder["detail"] = detail

        worker = threading.Thread(target=attempt, name="baumer-connect", daemon=True)
        worker.start()
        worker.join(_CONNECT_WAIT)
        if generation != self._generation:
            late = holder.get("cam")
            if late is not None:
                try:
                    late.Disconnect()
                except Exception:
                    pass
            return self.status()

        cam = holder.get("cam")
        if cam is None:
            detail = holder.get("detail")
            with self._lock:
                self._ip = address
                self._connected = False
                self._error = failed if not detail else "%s %s" % (failed, detail)
            return self.status()

        self._cam = cam
        self._swap_rb = holder.get("format") != "RGB8"
        self._stop.clear()
        with self._lock:
            self._ip = address
            self._error = None
            self._frames = 0
        self._thread = threading.Thread(
            target=self._loop,
            args=(cam, generation),
            name="baumer-grab",
            daemon=True,
        )
        self._thread.start()
        deadline = time.time() + _USB_FRAME_WAIT
        while time.time() < deadline:
            with self._lock:
                ready = self._frames > 0 and self._generation == generation
            if ready:
                return self.status()
            time.sleep(0.05)
        with self._lock:
            if self._frames == 0 and self._generation == generation:
                self._error = "The camera connected but no picture arrived."
        return self.status()

    def _loop(self, cam, generation):
        misses = 0
        while not self._stop.is_set() and generation == self._generation:
            try:
                frame = cam.GetImage(1000)
                if frame.IsEmpty():
                    time.sleep(0.02)
                    continue
                rgb = _frame_rgb(frame, self._swap_rb)
                preview_size, jpeg = make_preview(rgb)
                misses = 0
            except Exception:
                misses += 1
                if misses == 1:
                    log_error("Camera frame failed")
                if misses < 8:
                    time.sleep(0.05)
                    continue
                with self._lock:
                    if generation == self._generation:
                        self._connected = False
                        self._error = "The camera stopped sending frames."
                break
            with self._lock:
                if generation != self._generation:
                    break
                self._latest = rgb
                self._jpeg = jpeg
                self._preview_size = preview_size
                self._full_size = (int(rgb.shape[1]), int(rgb.shape[0]))
                self._frames += 1
                first_picture = self._frames == 1
                picture_size = self._full_size
                self._connected = True
                self._error = None
            if first_picture:
                log_line("Camera picture %sx%s" % (picture_size[0], picture_size[1]))

    def snapshot(self):
        """Copy the frame that is current at this call."""
        with self._lock:
            if self._latest is None:
                return None
            image = Image.fromarray(self._latest, "RGB").copy()
            preview = self._preview_size
        return {"image": image, "preview": preview}

    def preview_jpeg(self):
        with self._lock:
            return self._jpeg

    def disconnect(self):
        self._generation += 1
        self._stop.set()
        cam = self._cam
        self._cam = None
        if cam is not None:
            try:
                cam.Disconnect()
            except Exception:
                pass
        thread = self._thread
        self._thread = None
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
        usb_dir = self._usb_dir
        self._usb_dir = None
        if usb_dir:
            shutil.rmtree(usb_dir, ignore_errors=True)
        with self._lock:
            self._connected = False
            self._error = None
            self._latest = None
            self._jpeg = None
            self._frames = 0
            self._full_size = (0, 0)
            self._preview_size = (0, 0)
