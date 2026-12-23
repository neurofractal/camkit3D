"""3D pose analysis, visualisation, and animation for CamKit3D.

  _common.py         set_skeleton                  Module-wide default skeleton.
  orientation.py     detect_person_orientation     Up, forward and right axes
                                                   from the pose itself.
                     align_pose_to_standard_frame  Rotate into the anatomical
                                                   frame (X right, Y forward,
                                                   Z up).
                     get_optimal_camera_angles     Viewing angles for each
                                                   named view.
  interpolation.py   interpolate_nans              Fill short NaN gaps.
  plotting.py        plot_reprojection_errors      Reprojection-error plots.
                     visualize_orientation         Check the detected axes.
                     plot_aligned_skeleton         Static 3D skeleton view.
  animation.py       animate_3d_pose               Single-view animation.
                     animate_3d_pose_multiangle    2x2 multi-view animation.
  interactive.py     interactive_pose_viewer       Play/pause/scrub viewer.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from importlib import import_module

from ._common import set_skeleton
from .interpolation import interpolate_nans
from .orientation import (
    EAR_UP_CORRECTION_DEG,
    align_pose_to_standard_frame,
    detect_person_orientation,
    get_optimal_camera_angles,
)

# Plotting names -> the module that defines them, loaded on first use.
_LAZY = {
    "plot_reprojection_errors": "plotting",
    "visualize_orientation": "plotting",
    "plot_aligned_skeleton": "plotting",
    "animate_3d_pose": "animation",
    "animate_3d_pose_multiangle": "animation",
    "interactive_pose_viewer": "interactive",
}

__all__ = [
    "set_skeleton",
    "detect_person_orientation",
    "align_pose_to_standard_frame",
    "get_optimal_camera_angles",
    "EAR_UP_CORRECTION_DEG",
    "interpolate_nans",
    *_LAZY,
]


def __getattr__(name):
    if name in _LAZY:
        value = getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
        globals()[name] = value            # cache: later lookups bypass __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
