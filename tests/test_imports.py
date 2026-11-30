"""Smoke tests — verify that the package imports cleanly."""

import pytest


def test_import_package():
    import camkit3d
    assert hasattr(camkit3d, "__version__")


def test_import_recorder():
    from camkit3d.recorder import MultiCamRecorder, create_recorder


def test_import_sync():
    from camkit3d.sync import synchronize_videos_to_ideal_fps, vid_sync


def test_import_sync_qa():
    from camkit3d.sync_qa import VideoAnalyzer


def test_import_pose2d():
    from camkit3d.pose2d import PoseProcessor, PoseEstimationMetrics


def test_import_pose3d():
    from camkit3d.pose3d import Pose3DProjector, CameraCalibration, Projection3DMetrics


def test_import_analysis():
    from camkit3d.analysis import (
        animate_3d_pose,
        animate_3d_pose_multiangle,
        detect_person_orientation,
        get_optimal_camera_angles,
        visualize_orientation,
        align_pose_to_standard_frame,
        plot_aligned_skeleton,
        plot_reprojection_errors,
        interpolate_nans,
        set_skeleton,
    )


def test_load_skeleton():
    # Skeleton edges/colours come from the packaged descriptors (replaced the
    # old SKELETON_CONNECTIONS / BODY_PART_COLORS constants in analysis.py).
    from camkit3d import skeletons
    pose = skeletons.load()
    assert len(pose.edges) > 0


def test_import_camera_check():
    from camkit3d.camera_check import run_camera_test, remove_gap_pattern, main


def test_lazy_imports():
    """Recording, sync and the camera check must not pull in MediaPipe."""
    import subprocess, sys
    code = ("import sys, camkit3d; from camkit3d import vid_sync, MultiCamRecorder; "
            "import camkit3d.camera_check; assert 'mediapipe' not in sys.modules; "
            "assert camkit3d.PoseProcessor is not None and camkit3d.sync.vid_sync is vid_sync")
    subprocess.run([sys.executable, "-c", code], check=True)
