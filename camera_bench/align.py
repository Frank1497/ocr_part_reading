"""Follow drawn regions when the part turns in the live picture.

Matching uses ORB on a grayscale preview. Color is not used: these
detectors describe intensity, and a gray frame is the steadier input
when the part rotates under the same light.
"""

import json
import os
import threading
import uuid

import cv2
import numpy as np
from PIL import Image


def confidence_ratio(confidence):
    """Stricter matches as confidence rises. 0 is loose, 100 is strict."""
    value = max(0, min(100, int(confidence)))
    return 0.92 - (value / 100.0) * 0.32


def confidence_inliers(confidence):
    value = max(0, min(100, int(confidence)))
    return 8 + int(round(value / 100.0 * 12))


def _detect(gray):
    orb = cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if keypoints is None or descriptors is None:
        return [], None
    return keypoints, descriptors


def _gray_preview(image, preview_size, rotation):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image), "RGB")
    else:
        image = image.convert("RGB")
    preview_w, preview_h = int(preview_size[0]), int(preview_size[1])
    if image.size != (preview_w, preview_h):
        image = image.resize((preview_w, preview_h), Image.Resampling.BILINEAR)
    if rotation:
        image = image.rotate(-rotation, expand=True)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)


def _rect_points(roi):
    if roi.get("points"):
        return [{"x": float(point["x"]), "y": float(point["y"])} for point in roi["points"]]
    x = float(roi["x"])
    y = float(roi["y"])
    w = float(roi["w"])
    h = float(roi["h"])
    return [
        {"x": x, "y": y},
        {"x": x + w, "y": y},
        {"x": x + w, "y": y + h},
        {"x": x, "y": y + h},
    ]


def _quad_array(points):
    return np.float32([[point["x"], point["y"]] for point in points]).reshape(-1, 1, 2)


def _quad_usable(points, width, height):
    array = _quad_array(points).reshape(-1, 2)
    if not np.isfinite(array).all():
        return False
    center = array.mean(axis=0)
    if center[0] < -0.2 * width or center[0] > 1.2 * width:
        return False
    if center[1] < -0.2 * height or center[1] > 1.2 * height:
        return False
    area = abs(cv2.contourArea(array.astype(np.float32)))
    return 64 <= area <= 0.85 * width * height


def warp_region(image, rotation, points, preview_size):
    """Lift one followed region out of the full frame and straighten it."""
    if rotation not in (0, 90, 180, 270):
        raise ValueError("The rotation is not valid.")
    if rotation:
        image = image.rotate(-rotation, expand=True)
    preview_w, preview_h = preview_size
    if rotation % 180:
        preview_w, preview_h = preview_h, preview_w
    if preview_w <= 0 or preview_h <= 0:
        raise ValueError("The region is not valid.")
    scale_x = image.width / float(preview_w)
    scale_y = image.height / float(preview_h)
    src = np.float32([
        [float(point["x"]) * scale_x, float(point["y"]) * scale_y]
        for point in points
    ])
    width = max(
        int(round(np.linalg.norm(src[1] - src[0]))),
        int(round(np.linalg.norm(src[2] - src[3]))),
        8,
    )
    height = max(
        int(round(np.linalg.norm(src[3] - src[0]))),
        int(round(np.linalg.norm(src[2] - src[1]))),
        8,
    )
    width = min(width, image.width)
    height = min(height, image.height)
    dst = np.float32([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ])
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(np.asarray(image), matrix, (width, height))
    return Image.fromarray(warped, "RGB")


def _match_ref(ref, gray, confidence):
    """Map one lock's regions onto a gray picture. Sizes may differ."""
    keypoints, descriptors = _detect(gray)
    if descriptors is None or len(keypoints) < 2:
        return {"held": False, "matches": 0, "rois": []}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(ref["descriptors"], descriptors, k=2)
    ratio = confidence_ratio(confidence)
    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < ratio * second.distance:
            good.append(best)
    needed = confidence_inliers(confidence)
    if len(good) < needed:
        return {"held": False, "matches": len(good), "rois": []}
    src = np.float32([ref["points"][item.queryIdx] for item in good])
    dst = np.float32([keypoints[item.trainIdx].pt for item in good])
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    inliers = int(mask.ravel().sum()) if mask is not None else 0
    if homography is None or inliers < needed:
        return {"held": False, "matches": inliers, "rois": []}
    width, height = gray.shape[1], gray.shape[0]
    moved = []
    for quad in ref["quads"]:
        warped = cv2.perspectiveTransform(_quad_array(quad), homography).reshape(-1, 2)
        points = [{"x": float(point[0]), "y": float(point[1])} for point in warped]
        if not _quad_usable(points, width, height):
            return {"held": False, "matches": inliers, "rois": []}
        moved.append(points)
    return {"held": True, "matches": inliers, "rois": moved}


def _lock_name(name, taken):
    cleaned = "".join(ch for ch in str(name or "").strip() if ch.isalnum() or ch in " -_")
    cleaned = " ".join(cleaned.split())[:40] or "Lock"
    if cleaned not in taken:
        return cleaned
    number = 2
    while "%s %s" % (cleaned, number) in taken:
        number += 1
    return "%s %s" % (cleaned, number)


class FeatureLock:
    """Reference features from the frame where the regions were locked."""

    def __init__(self, folder):
        self._folder = folder
        self._guard = threading.Lock()
        self._ref = None

    def clear(self):
        with self._guard:
            self._ref = None
        return {"locked": False, "held": False}

    def drop_last(self):
        with self._guard:
            if self._ref is None:
                return {"locked": False, "held": False, "count": 0}
            self._ref["quads"].pop()
            if self._ref.get("roles"):
                self._ref["roles"].pop()
            count = len(self._ref["quads"])
            if count == 0:
                self._ref = None
                return {"locked": False, "held": False, "count": 0}
            return {"locked": True, "held": False, "count": count}

    def grab(self, image, preview_size, rotation, rois):
        gray = _gray_preview(image, preview_size, rotation)
        keypoints, descriptors = _detect(gray)
        if descriptors is None or len(keypoints) < 12:
            return {
                "locked": False,
                "held": False,
                "error": "Not enough detail to follow. Frame more of the part, then try the feature extractor again.",
            }
        quads = [_rect_points(roi) for roi in rois]
        roles = [bool(roi.get("extract")) for roi in rois]
        with self._guard:
            self._ref = {
                "descriptors": descriptors,
                "points": np.float32([keypoint.pt for keypoint in keypoints]),
                "quads": quads,
                "roles": roles,
                "size": (gray.shape[1], gray.shape[0]),
                "rotation": int(rotation),
            }
        return {"locked": True, "held": True, "features": int(len(keypoints)), "matches": int(len(keypoints))}

    def track(self, image, preview_size, confidence):
        with self._guard:
            ref = None if self._ref is None else {
                "descriptors": self._ref["descriptors"],
                "points": self._ref["points"],
                "quads": [list(quad) for quad in self._ref["quads"]],
                "size": self._ref["size"],
                "rotation": self._ref["rotation"],
            }
        if ref is None:
            return {"locked": False, "held": False}
        gray = _gray_preview(image, preview_size, ref["rotation"])
        if (gray.shape[1], gray.shape[0]) != ref["size"]:
            return {"locked": True, "held": False, "matches": 0, "rois": []}
        matched = _match_ref(ref, gray, confidence)
        matched["locked"] = True
        return matched

    def _paths(self, lock_id):
        return (
            os.path.join(self._folder, "%s.json" % lock_id),
            os.path.join(self._folder, "%s.npz" % lock_id),
        )

    def catalog(self):
        locks = []
        if not os.path.isdir(self._folder):
            return {"locks": locks}
        for name in sorted(os.listdir(self._folder)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(self._folder, name)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    item = json.load(handle)
            except (OSError, ValueError):
                continue
            if item.get("id") and item.get("name"):
                locks.append({
                    "id": item["id"],
                    "name": item["name"],
                    "count": int(item.get("count") or 0),
                })
        locks.sort(key=lambda item: item["name"].lower())
        return {"locks": locks}

    def save(self, name):
        with self._guard:
            ref = None if self._ref is None else {
                "descriptors": self._ref["descriptors"],
                "points": self._ref["points"],
                "quads": self._ref["quads"],
                "roles": list(self._ref.get("roles") or []),
                "size": self._ref["size"],
            }
        if ref is None:
            return {"saved": False, "error": "Run the feature extractor before saving."}
        os.makedirs(self._folder, exist_ok=True)
        taken = {item["name"] for item in self.catalog()["locks"]}
        chosen = _lock_name(name, taken)
        lock_id = uuid.uuid4().hex[:12]
        quads = np.array(
            [[[point["x"], point["y"]] for point in quad] for quad in ref["quads"]],
            dtype=np.float32,
        )
        roles = ref["roles"] if ref.get("roles") else [True] * len(ref["quads"])
        np.savez_compressed(
            os.path.join(self._folder, "%s.npz" % lock_id),
            descriptors=ref["descriptors"],
            points=ref["points"],
            quads=quads,
            roles=np.array(roles, dtype=np.uint8),
            size=np.array(ref["size"], dtype=np.int32),
        )
        record = {"id": lock_id, "name": chosen, "count": int(len(ref["quads"]))}
        with open(os.path.join(self._folder, "%s.json" % lock_id), "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        return {"saved": True, "lock": record}

    def delete(self, lock_id):
        lock_id = str(lock_id or "").strip()
        if not lock_id or "/" in lock_id or "\\" in lock_id or ".." in lock_id:
            return {"deleted": False}
        for path in self._paths(lock_id):
            if os.path.isfile(path):
                os.remove(path)
        return {"deleted": True, "id": lock_id}

    def _load(self, lock_id):
        meta_path, data_path = self._paths(lock_id)
        if not os.path.isfile(meta_path) or not os.path.isfile(data_path):
            return None
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        data = np.load(data_path)
        quads = []
        for quad in data["quads"]:
            quads.append([{"x": float(point[0]), "y": float(point[1])} for point in quad])
        if "roles" in data.files:
            roles = [bool(int(role)) for role in data["roles"]]
        else:
            roles = [True] * len(quads)
        return {
            "id": meta["id"],
            "name": meta["name"],
            "descriptors": data["descriptors"],
            "points": data["points"],
            "quads": quads,
            "roles": roles,
            "size": (int(data["size"][0]), int(data["size"][1])),
        }

    def apply(self, image, confidence, only_ids=None):
        """Match saved locks against this picture. only_ids limits the set."""
        chosen = None if not only_ids else set(str(item) for item in only_ids)
        gray = _gray_preview(image, image.size, 0)
        locks = []
        for item in self.catalog()["locks"]:
            if chosen is not None and item["id"] not in chosen:
                continue
            ref = self._load(item["id"])
            if ref is None:
                continue
            matched = _match_ref(ref, gray, confidence)
            placed = []
            if matched["held"]:
                roles = ref.get("roles") or [True] * len(matched["rois"])
                for points, role in zip(matched["rois"], roles):
                    placed.append({"points": points, "extract": bool(role)})
            locks.append({
                "id": ref["id"],
                "name": ref["name"],
                "count": len(ref["quads"]),
                "held": matched["held"],
                "matches": matched["matches"],
                "rois": placed,
            })
        return {"locks": locks}
