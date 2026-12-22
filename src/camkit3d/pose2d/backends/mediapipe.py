"""MediaPipe Pose (BlazePose, 33 landmarks) backend.

Uses MediaPipe's Tasks API (``PoseLandmarker``). The older ``mp.solutions``
interface was removed from MediaPipe in 0.10.30.

The model file (``pose_landmarker_{lite,full,heavy}.task``) is downloaded from
Google the first time it is needed and kept in ``~/.cache/camkit3d/models``.
Set ``CAMKIT3D_MODEL_DIR`` to keep it somewhere else, or pass ``model_path``.

MediaPipe is imported only when the model loads, so importing
:mod:`camkit3d.pose2d` stays light.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

import logging
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from ..base import PoseBackend

logger = logging.getLogger(__name__)

# model_complexity -> model variant, as in the old mp.solutions.pose.Pose
_MODEL_VARIANTS = {0: "lite", 1: "full", 2: "heavy"}
_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
              "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")


def _model_dir() -> Path:
    return Path(os.environ.get("CAMKIT3D_MODEL_DIR",
                               Path.home() / ".cache" / "camkit3d" / "models"))


def ensure_model(model_complexity: int = 2) -> Path:
    """Path to the PoseLandmarker model for *model_complexity*, downloading it if needed."""
    if model_complexity not in _MODEL_VARIANTS:
        raise ValueError(f"model_complexity must be 0, 1 or 2, not {model_complexity!r}")
    variant = _MODEL_VARIANTS[model_complexity]
    path = _model_dir() / f"pose_landmarker_{variant}.task"
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    url = _MODEL_URL.format(v=variant)
    logger.info("Downloading MediaPipe model %s -> %s", url, path)
    # Download to a temporary file and rename, so a parallel worker never
    # reads a half-written model.
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


class MediaPipeBackend(PoseBackend):
    """MediaPipe Pose. Finds at most one person per frame.

    Settings (all optional); see :attr:`DEFAULT_SETTINGS`:

    min_detection_confidence, min_tracking_confidence, min_presence_confidence
        Thresholds (0-1) passed to ``PoseLandmarker``.
    model_complexity
        0, 1 or 2: the lite, full or heavy model. Higher is more accurate.
    enable_segmentation
        Also compute a segmentation mask (not saved; slower).
    smooth_landmarks
        Kept so older settings still load. The Tasks API always smooths
        landmarks across video frames, so False has no effect.
    model_path
        Use this ``.task`` file instead of downloading one.
    """

    name = "mediapipe"
    skeleton_id = "mediapipe_pose"
    default_run_name = "mediapipe-pose"

    DEFAULT_SETTINGS = dict(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        min_presence_confidence=0.5,
        model_complexity=2,
        enable_segmentation=False,
        smooth_landmarks=True,
        model_path=None,
    )

    def __init__(self, **settings):
        unknown = sorted(set(settings) - set(self.DEFAULT_SETTINGS))
        if unknown:
            raise ValueError(
                f"Unknown MediaPipe setting(s): {', '.join(unknown)} "
                f"(available: {', '.join(self.DEFAULT_SETTINGS)})"
            )
        super().__init__(**{**self.DEFAULT_SETTINGS, **settings})
        self._landmarker = None
        self._model_file = None
        self._frame_index = 0

    def setup(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        s = self.settings
        if not s["smooth_landmarks"]:
            logger.warning("smooth_landmarks=False has no effect: MediaPipe's Tasks API "
                           "always smooths landmarks across video frames.")
        self._model_file = Path(s["model_path"]) if s["model_path"] else ensure_model(s["model_complexity"])

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=s["min_detection_confidence"],
            min_pose_presence_confidence=s["min_presence_confidence"],
            min_tracking_confidence=s["min_tracking_confidence"],
            output_segmentation_masks=s["enable_segmentation"],
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._mp = mp
        self._frame_index = 0

    def predict(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        height, width = frame_bgr.shape[:2]

        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=image_rgb)
        # VIDEO mode needs strictly increasing timestamps in ms; tracking and
        # smoothing use them, so space them at the video's frame rate.
        fps = self.fps or 30.0
        timestamp_ms = int(round(self._frame_index * 1000.0 / fps))
        self._frame_index += 1
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        if not result.pose_landmarks:
            n_landmarks = self.skeleton.num_landmarks
            return (np.empty((0, n_landmarks, 2), dtype=np.float32),
                    np.empty((0, n_landmarks), dtype=np.float32))

        # Cast to float32 before scaling to pixels. Scaling first would round
        # differently and change results in the last digit.
        landmarks = result.pose_landmarks[0]
        xs = np.array([lm.x for lm in landmarks], dtype=np.float32) * width
        ys = np.array([lm.y for lm in landmarks], dtype=np.float32) * height
        scores = np.array([lm.visibility if lm.visibility is not None else 0.0
                           for lm in landmarks], dtype=np.float32)
        return np.stack([xs, ys], axis=-1)[None], scores[None]

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def info(self) -> dict:
        import mediapipe
        info = super().info()
        info["versions"]["mediapipe"] = mediapipe.__version__
        if self._model_file is not None:
            info["model_file"] = self._model_file.name
        return info
