"""MediaPipe Pose (BlazePose, 33 landmarks) backend.

MediaPipe is imported only when the model loads, so importing
:mod:`camkit3d.pose2d` stays light.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from ..base import PoseBackend


class MediaPipeBackend(PoseBackend):
    """MediaPipe Pose. Finds at most one person per frame.

    Settings (all optional) are passed to ``mediapipe.solutions.pose.Pose``; see
    :attr:`DEFAULT_SETTINGS`.
    """

    name = "mediapipe"
    skeleton_id = "mediapipe_pose"
    default_run_name = "mediapipe-pose"

    DEFAULT_SETTINGS = dict(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=2,
        enable_segmentation=False,
        smooth_landmarks=True,
    )

    def __init__(self, **settings):
        unknown = sorted(set(settings) - set(self.DEFAULT_SETTINGS))
        if unknown:
            raise ValueError(
                f"Unknown MediaPipe setting(s): {', '.join(unknown)} "
                f"(available: {', '.join(self.DEFAULT_SETTINGS)})"
            )
        super().__init__(**{**self.DEFAULT_SETTINGS, **settings})
        self._pose = None

    def setup(self) -> None:
        import mediapipe as mp
        self._pose = mp.solutions.pose.Pose(static_image_mode=False, **self.settings)

    def predict(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        height, width = frame_bgr.shape[:2]

        # Marking the image read-only lets MediaPipe skip a copy
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self._pose.process(image_rgb)

        if not results.pose_landmarks:
            n_landmarks = self.skeleton.num_landmarks
            return (np.empty((0, n_landmarks, 2), dtype=np.float32),
                    np.empty((0, n_landmarks), dtype=np.float32))

        # Cast to float32 before scaling to pixels. Scaling first would round
        # differently and change results in the last digit.
        landmarks = results.pose_landmarks.landmark
        xs = np.array([lm.x for lm in landmarks], dtype=np.float32) * width
        ys = np.array([lm.y for lm in landmarks], dtype=np.float32) * height
        scores = np.array([lm.visibility for lm in landmarks], dtype=np.float32)
        return np.stack([xs, ys], axis=-1)[None], scores[None]

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None

    def info(self) -> dict:
        import mediapipe
        info = super().info()
        info["versions"]["mediapipe"] = mediapipe.__version__
        return info
