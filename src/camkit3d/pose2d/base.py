"""The contract every 2D pose model follows.

A backend wraps one pose model. It loads the model, turns a video frame into
keypoints, and says which skeleton those keypoints follow. Everything else
(reading videos, drawing, saving, metrics, parallelism) is shared code in
:mod:`camkit3d.pose2d.runner` and :mod:`camkit3d.pose2d.processor`.

To add a model, subclass :class:`PoseBackend` in ``backends/`` and register it
in :mod:`camkit3d.pose2d.registry`. ``backends/mediapipe.py`` is the example to
copy.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from camkit3d import skeletons
from camkit3d.skeletons import PoseDefinition

# Folder inside each trial that holds all 2D pose output, one subfolder per run.
POSE2D_DIRNAME = "pose2d"


class PoseBackend:
    """Base class for 2D pose models.

    Workers receive the backend *name* and *settings* and build their own
    instance, because loaded models usually can't be pickled. Keep settings to
    plain values (numbers, strings, booleans) for that reason.

    There is one instance per camera, and it sees that camera's frames in order,
    so a model may track or smooth across frames.

    Attributes
    ----------
    name : str
        Registry key, e.g. ``"mediapipe"``.
    skeleton_id : str
        Skeleton descriptor (``skeletons/data/<id>.yaml``) the output follows.
    default_run_name : str
        Name of the output subfolder under ``<trial>/pose2d/``. Lowercase
        letters, digits and hyphens only.
    parallel_safe : bool
        Whether several cameras can run at once. Set to False for models that
        share one GPU; cameras are then processed one at a time.
    """

    name: str = ""
    skeleton_id: str = ""
    default_run_name: str = ""
    parallel_safe: bool = True

    def __init__(self, **settings):
        self.settings = dict(settings)
        # Frame rate of the video being processed, set by the runner before the
        # first predict(). Models that track over time can use it for timestamps.
        self.fps: float | None = None

    @property
    def skeleton(self) -> PoseDefinition:
        """Skeleton definition the keypoints follow."""
        return skeletons.load(self.skeleton_id)

    def setup(self) -> None:
        """Load the model. Called once, inside the worker process."""

    def predict(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate the pose of everyone in one frame.

        Parameters
        ----------
        frame_bgr : ndarray, shape (height, width, 3)
            Frame as read by OpenCV. Must not be modified.

        Returns
        -------
        keypoints : ndarray, shape (n_people, K, 2), float32
            x, y in pixels, in the order of :attr:`skeleton`.
        scores : ndarray, shape (n_people, K), float32
            Confidence per keypoint.

        When nobody is found, return arrays of shape (0, K, 2) and (0, K).
        """
        raise NotImplementedError

    def close(self) -> None:
        """Release the model."""

    def info(self) -> dict:
        """Provenance written to each camera's ``_metadata.json``."""
        return {
            "backend": self.name,
            "skeleton_id": self.skeleton_id,
            "settings": dict(self.settings),
            "versions": {},
        }
