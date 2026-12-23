"""Run one pose backend over one video. Shared by every backend.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .drawing import draw_pose
from .io import save_keypoints
from .registry import get_backend


@dataclass
class PoseEstimationMetrics:
    """Container for pose estimation quality metrics"""
    camera_name: str
    total_frames: int
    frames_with_detection: int
    detection_rate: float
    avg_confidence: float
    confidence_std: float
    min_confidence: float
    max_confidence: float
    keypoints_per_frame: int
    
    def __str__(self):
        return (
            f"\n{'='*60}\n"
            f"Pose Estimation Metrics - {self.camera_name}\n"
            f"{'='*60}\n"
            f"Total Frames:           {self.total_frames}\n"
            f"Frames with Detection:  {self.frames_with_detection}\n"
            f"Detection Rate:         {self.detection_rate:.2%}\n"
            f"Average Confidence:     {self.avg_confidence:.4f}\n"
            f"Confidence Std Dev:     {self.confidence_std:.4f}\n"
            f"Min Confidence:         {self.min_confidence:.4f}\n"
            f"Max Confidence:         {self.max_confidence:.4f}\n"
            f"Keypoints per Frame:    {self.keypoints_per_frame}\n"
            f"{'='*60}\n"
        )


@contextmanager
def native_stderr_to(log_path: Optional[str]):
    """Send what compiled libraries write to stderr to *log_path* for the duration.

    MediaPipe and LiteRT log from C++ straight to file descriptor 2, which Python's
    logging can't silence. Parallel workers share that descriptor, so their lines
    come out interleaved in the terminal and in notebooks. This points descriptor 2
    at a log file instead and restores it afterwards. In a terminal, anything Python
    writes to stderr meanwhile goes to the file too; a notebook shows Python's own
    output as usual. With ``log_path=None`` nothing changes.
    """
    if log_path is None:
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    try:
        with open(log_path, "wb") as log:
            os.dup2(log.fileno(), 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)


# Lives at module level so it can be pickled by multiprocessing.
def process_video_worker(native_log_dir: Optional[str] = None, **kwargs
                         ) -> Tuple[str, np.ndarray, PoseEstimationMetrics]:
    """Run :func:`_process_video`, with the backend's native logging in a file.

    *native_log_dir*, if given, receives ``<camera>_<backend>.log`` holding what the
    backend's compiled code printed; see :func:`native_stderr_to`. The other
    arguments, all by keyword, are those of :func:`_process_video`.
    """
    log_path = None
    if native_log_dir is not None:
        camera_name = Path(kwargs["video_path"]).stem
        log_path = str(Path(native_log_dir) / f"{camera_name}_{kwargs['backend_name']}.log")
    with native_stderr_to(log_path):
        return _process_video(**kwargs)


def _process_video(
    video_path: str,
    labeled_videos_dir: str,
    data_2d_dir: str,
    save_labeled_video: bool,
    draw_skeleton: bool,
    backend_name: str,
    backend_settings: dict,
    overlay_style: Optional[dict] = None,
    progress_queue=None,
) -> Tuple[str, np.ndarray, PoseEstimationMetrics]:
    """Estimate the pose in every frame of one video and save the results.

    Runs in its own process when cameras are processed in parallel. It takes the
    backend's name and settings, not an instance, because loaded models usually
    can't be pickled.

    Parameters
    ----------
    video_path : str
        Video to process. Its stem becomes the camera name.
    labeled_videos_dir, data_2d_dir : str
        Existing output folders.
    save_labeled_video : bool
        Write ``<camera>_labeled.mp4``.
    draw_skeleton : bool
        Draw the pose on the labelled video.
    backend_name, backend_settings
        Passed to :func:`camkit3d.pose2d.get_backend`.
    overlay_style : dict, optional
        Keyword arguments for :func:`camkit3d.pose2d.draw_pose`.
    progress_queue : Queue, optional
        Receives ``(camera_name, frames_done, total_frames)`` every 10 frames.

    Returns
    -------
    camera_name : str
    keypoints : ndarray, shape (n_frames, K, 3), float32
        x, y, confidence. Frames without a detection are zeros.
    metrics : PoseEstimationMetrics
    """
    video_path = Path(video_path)
    camera_name = video_path.stem
    overlay_style = overlay_style or {}

    backend = get_backend(backend_name, **backend_settings)
    skeleton = backend.skeleton
    n_landmarks = skeleton.num_landmarks
    backend.setup()

    # ── Open video ──
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))  # float: keeps e.g. 29.5
    backend.fps = fps or None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ── Prepare video writer ──
    video_writer = None
    if save_labeled_video:
        output_video_path = Path(labeled_videos_dir) / f"{camera_name}_labeled.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(
            str(output_video_path), fourcc, fps, (width, height)
        )

    # ── Pre-allocate arrays (avoids repeated list.append + final np.array copy) ──
    keypoints_array = np.zeros((total_frames, n_landmarks, 3), dtype=np.float32)
    confidences_list: List[float] = []
    frames_with_detection = 0

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        people, scores = backend.predict(frame)

        if len(people) > 0:
            frames_with_detection += 1
            best = int(np.argmax(scores.mean(axis=1)))  # keep the most confident person
            keypoints_array[frame_idx, :, :2] = people[best]
            keypoints_array[frame_idx, :, 2] = scores[best]
            confidences_list.extend(scores[best].tolist())

            if draw_skeleton and video_writer:
                draw_pose(frame, keypoints_array[frame_idx], skeleton, **overlay_style)
                cv2.putText(
                    frame,
                    f"Frame: {frame_idx} | Detection: YES",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
        else:
            if video_writer:
                cv2.putText(
                    frame,
                    f"Frame: {frame_idx} | Detection: NO",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

        if video_writer:
            video_writer.write(frame)

        frame_idx += 1

        if progress_queue and frame_idx % 10 == 0:
            progress_queue.put((camera_name, frame_idx, total_frames))

    cap.release()
    if video_writer:
        video_writer.release()

    # Trim if video had fewer frames than reported
    keypoints_array = keypoints_array[:frame_idx]

    # ── Metrics ──
    confidences = np.array(confidences_list, dtype=np.float32)
    metrics = PoseEstimationMetrics(
        camera_name=camera_name,
        total_frames=frame_idx,
        frames_with_detection=frames_with_detection,
        detection_rate=frames_with_detection / frame_idx if frame_idx > 0 else 0,
        avg_confidence=float(np.mean(confidences)) if len(confidences) > 0 else 0,
        confidence_std=float(np.std(confidences)) if len(confidences) > 0 else 0,
        min_confidence=float(np.min(confidences)) if len(confidences) > 0 else 0,
        max_confidence=float(np.max(confidences)) if len(confidences) > 0 else 0,
        keypoints_per_frame=n_landmarks,
    )

    save_keypoints(camera_name, keypoints_array, data_2d_dir, skeleton, backend.info())
    backend.close()

    return camera_name, keypoints_array, metrics
