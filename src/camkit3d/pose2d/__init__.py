"""2D pose estimation from synchronized multi-camera videos for CamKit3D.

Runs a pose model on each synchronised camera feed to extract 2D keypoints,
render skeleton-overlay videos, and save keypoint arrays in a FreeMoCap-
compatible layout ready for 3D triangulation.

Key features:

- Pluggable pose models. Each model is a small backend class (see ``base.py``);
  reading, drawing, saving and metrics are shared. MediaPipe Pose is the
  default, and for now the only, backend.
- Parallel per-camera inference. Each camera is processed in its own worker
  process with its own model instance, giving a roughly 2 to 3x speedup on
  multi-camera trials while single-camera use pays little overhead.
- Skeleton-driven topology. Landmark groups (face, hands, shoulders, arms,
  legs, feet) are resolved from a single skeleton descriptor, and a frozen copy
  of that descriptor is saved with the data.
- Task-aware cleaning. Optional Butterworth trajectory smoothing, lower-body
  removal for upper-body tasks, and edge-aware face-landmark cleaning cut
  noise before triangulation, each touching only the landmarks it should.
- Quality metrics. Per-camera detection rate and confidence statistics let
  you spot weak views before they reach the 3D stage.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

from .drawing import draw_pose
from .processor import (
    PoseProcessor,
    clean_face_points_directory,
    remove_lower_body_directory,
    smooth_keypoints_directory,
)
from .registry import available_backends, get_backend
from .runner import PoseEstimationMetrics
from .smoothing import smooth_keypoints_butterworth

__all__ = [
    "PoseProcessor",
    "PoseEstimationMetrics",
    "available_backends",
    "get_backend",
    "draw_pose",
    "smooth_keypoints_butterworth",
    "smooth_keypoints_directory",
    "remove_lower_body_directory",
    "clean_face_points_directory",
]
