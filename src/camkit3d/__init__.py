"""
CamKit3D — Multi-camera 3D pose estimation pipeline.

A complete workflow for markerless motion capture: synchronised multi-camera
recording, 2D pose estimation (MediaPipe), 3D triangulation (DLT), and
analysis / animation of the resulting skeleton data.

Public names are imported lazily (PEP 562): ``from camkit3d import vid_sync``
loads only the synchronisation module, so recording, synchronisation and the
camera check do not import MediaPipe or the other heavy pose dependencies.
"""

from importlib import import_module

__version__ = "0.1.0"

# Public name -> module that defines it, grouped by pipeline stage.
_LAZY = {
    # Stage 1 – Recording
    "MultiCamRecorder": "recorder",
    "CameraThread": "recorder",
    "create_recorder": "recorder",
    # Stage 2 – Synchronisation
    "synchronize_videos_to_ideal_fps": "sync",
    "plot_sync_results": "sync",
    "plot_sync_summary_stats": "sync",
    "print_sync_summary": "sync",
    "vid_sync": "sync",
    "verify_synced_videos": "sync",
    # Stage 2b – Trigger time (after sync)
    "correct_trial_time": "sync_to_trigger",
    # Stage 3 – 2D Pose Estimation
    "PoseProcessor": "pose2d",
    "PoseEstimationMetrics": "pose2d",
    # Stage 4 – 3D Triangulation
    "Pose3DProjector": "pose3d",
    "CameraCalibration": "pose3d",
    "Projection3DMetrics": "pose3d",
    # Stage 5 – Analysis & Animation
    "plot_reprojection_errors": "analysis",
    "detect_person_orientation": "analysis",
    "get_optimal_camera_angles": "analysis",
    "visualize_orientation": "analysis",
    "align_pose_to_standard_frame": "analysis",
    "plot_aligned_skeleton": "analysis",
    "animate_3d_pose": "analysis",
    "animate_3d_pose_multiangle": "analysis",
}

_SUBMODULES = {
    "recorder", "sync", "sync_to_trigger", "pose2d", "pose2d_hand", "pose2d_holistic", "pose3d",
    "analysis", "quick_view", "viewer", "data_viewer", "skeletons", "camera_check",
}

__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        value = getattr(import_module(f"camkit3d.{_LAZY[name]}"), name)
        globals()[name] = value            # cache: later lookups bypass __getattr__
        return value
    if name in _SUBMODULES:                # e.g. ``import camkit3d; camkit3d.sync.vid_sync``
        return import_module(f"camkit3d.{name}")
    raise AttributeError(f"module 'camkit3d' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY) | _SUBMODULES)
