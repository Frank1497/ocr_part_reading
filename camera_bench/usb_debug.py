"""Open the Baumer USB camera once and write the result to logs/usb-debug.txt.

Run it with the app's Python, from the PartReading folder:

    runtime\\python.exe camera_bench\\usb_debug.py

Close Baumer Camera Explorer first. It keeps the camera to itself.
"""

import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE if os.path.isdir(os.path.join(HERE, "runtime")) else os.path.dirname(HERE)
LOG_PATH = os.path.join(ROOT, "logs", "usb-debug.txt")
PRODUCER = os.path.join(ROOT, "runtime", "Lib", "site-packages", "neoapi")

if os.path.isdir(PRODUCER):
    current = [part for part in os.environ.get("GENICAM_GENTL64_PATH", "").split(os.pathsep) if part]
    merged = [PRODUCER] + [part for part in current if part != PRODUCER]
    os.environ["GENICAM_GENTL64_PATH"] = os.pathsep.join(merged)

try:
    import neoapi
except ImportError:
    neoapi = None


def say(message):
    line = "%s  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), message)
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except Exception:
        pass


def exc_text(exc):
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


def info(device, name):
    try:
        return str(getattr(device, name)() or "").strip()
    except Exception as exc:
        return "unreadable (%s)" % exc_text(exc)


def try_open(label, connect):
    say("connect try " + label)
    cam = neoapi.Cam()
    try:
        connect(cam)
        say("connect ok " + label)
        try:
            say("pixel format " + str(cam.f.PixelFormat.GetString()))
        except Exception as exc:
            say("pixel format read failed: " + exc_text(exc))
        try:
            cam.f.TriggerMode.SetString("Off")
            say("trigger set Off")
        except Exception as exc:
            say("trigger set failed: " + exc_text(exc))
        image = cam.GetImage(2000)
        if image.IsEmpty():
            say("image empty after 2 seconds")
            return False
        say("image %sx%s format %s" % (image.GetWidth(), image.GetHeight(), image.GetPixelFormat()))
        say("debug finished: the camera opened")
        return True
    except Exception as exc:
        say("connect failed " + label + ": " + exc_text(exc))
        return False
    finally:
        try:
            cam.Disconnect()
        except Exception:
            pass


def main():
    say("debug start. Close Baumer Camera Explorer before trusting a failure.")
    say("python " + sys.executable)
    say("log " + LOG_PATH)
    say("producer " + PRODUCER)
    if neoapi is None:
        say("neoAPI import failed. The Baumer package is not installed in this Python.")
        return 1
    say("neoAPI imported")
    keys = []
    try:
        listing = neoapi.CamInfoList_Get()
        try:
            listing.Refresh()
        except Exception as exc:
            say("refresh failed: " + exc_text(exc))
        count = 0
        for device in listing:
            count += 1
            model = info(device, "GetModelName")
            serial = info(device, "GetSerialNumber")
            ident = info(device, "GetId")
            say(
                "device %s tl=%s vendor=%s model=%s serial=%s id=%s usb=%s"
                % (
                    count,
                    info(device, "GetTLType"),
                    info(device, "GetVendorName"),
                    model,
                    serial,
                    ident,
                    info(device, "GetUSBPortID"),
                )
            )
            for key in (serial, model, ident):
                if key and not key.startswith("unreadable") and key not in keys:
                    keys.append(key)
        say("device count %s" % count)
    except Exception as exc:
        say("list failed: " + exc_text(exc))
        say(traceback.format_exc().rstrip())
        return 1

    for key in keys:
        if try_open(key, lambda cam, key=key: cam.Connect(key)):
            return 0
    if try_open("(first camera)", lambda cam: cam.Connect()):
        return 0
    say("debug finished: the camera did not open. Send logs\\usb-debug.txt")
    return 1


if __name__ == "__main__":
    sys.exit(main())
