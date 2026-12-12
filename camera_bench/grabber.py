"""Open one Baumer USB camera and write frames to disk. The page kills this process if it sticks."""

import os
import sys

import logs


def _atomic_bytes(path, payload):
    temporary = path + ".tmp"
    with open(temporary, "wb") as handle:
        handle.write(payload)
    os.replace(temporary, path)


def main():
    address = sys.argv[1]
    outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    logs.log_line("USB grabber starting for %s" % address)
    try:
        import camera
    except Exception:
        logs.log_error("USB grabber could not load the camera package")
        return 1

    neoapi = camera.neoapi
    if neoapi is None:
        logs.log_line("USB grabber stopped: neoAPI is not installed")
        return 1
    cam = neoapi.Cam()
    announced = False
    try:
        logs.log_line("USB grabber opening %s" % address)
        cam.Connect(address)
        pixel_format = camera._set_free_run(cam)
        logs.log_line("USB grabber opened %s. Pixel format %s" % (address, pixel_format))
        swap = pixel_format != "RGB8"
        while True:
            frame = cam.GetImage(1000)
            if frame.IsEmpty():
                continue
            rgb = camera._frame_rgb(frame, swap)
            preview_size, jpeg = camera.make_preview(rgb)
            full = camera.Image.fromarray(rgb, "RGB")
            if not announced:
                announced = True
                logs.log_line("USB grabber frame %sx%s" % (full.size[0], full.size[1]))
            _atomic_bytes(os.path.join(outdir, "live.jpg"), jpeg)
            temporary = os.path.join(outdir, "frame.tmp.jpg")
            full.save(temporary, format="JPEG", quality=90)
            os.replace(temporary, os.path.join(outdir, "frame.jpg"))
            with open(os.path.join(outdir, "size.txt"), "w", encoding="utf-8") as handle:
                handle.write("%s %s %s %s\n" % (full.size[0], full.size[1], preview_size[0], preview_size[1]))
    except Exception:
        logs.log_error("USB grabber failed for %s" % address)
        return 1
    finally:
        try:
            cam.Disconnect()
        except Exception:
            pass
        logs.log_line("USB grabber stopped for %s" % address)
    return 0


if __name__ == "__main__":
    sys.exit(main())
