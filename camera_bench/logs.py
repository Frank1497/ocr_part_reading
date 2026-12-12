"""Append camera events to logs/camera.txt and print the same line."""

import os
import sys
import threading
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(ROOT, "logs", "camera.txt")
_LOCK = threading.Lock()


def log_line(message):
    line = "%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), message)
    try:
        sys.stderr.write(line)
        sys.stderr.flush()
    except Exception:
        pass
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with _LOCK:
            with open(LOG_PATH, "a", encoding="utf-8") as handle:
                handle.write(line)
    except Exception:
        pass


def log_error(message):
    log_line(message)
    detail = traceback.format_exc().rstrip()
    if detail and detail != "NoneType: None":
        for row in detail.splitlines():
            log_line(row)
