"""Process all cameras of a trial, and clean the resulting 2D keypoints.

:class:`PoseProcessor` finds the videos, runs one worker per camera
(:mod:`camkit3d.pose2d.runner`) and writes the output folder. The cleaning
functions work on keypoint arrays or on whole ``data_2d/`` folders.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

import logging
import multiprocessing as _mp
import os
import re
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt
from tqdm.auto import tqdm

from camkit3d import skeletons as _skeletons

from .base import POSE2D_DIRNAME
from .drawing import draw_pose
from .io import freeze_skeleton, save_keypoints
from .registry import get_backend
from .runner import PoseEstimationMetrics, process_video_worker
from .smoothing import smooth_keypoints_butterworth

# Module-level default skeleton. Hoisted here (not just on the class) so that
# comprehensions inside the class body can reference it. Class-body scope is
# not visible to comprehension/generator scopes, but module scope is.
_SKELETON = _skeletons.load()  # mediapipe_pose

logger = logging.getLogger(__name__)


class PoseProcessor:
    """
    Estimate 2D pose in the synchronized videos of one trial.
    
    This class handles:
    - Loading synchronized videos from multiple cameras
    - Running the pose backend (MediaPipe Pose by default) on each frame
    - Extracting 2D keypoint coordinates and confidence scores
    - Generating labeled videos with skeleton overlay
    - Saving data in FreeMoCap-compatible format
    - Computing quality metrics
    
    Output goes to ``<trial>/pose2d/<run>/`` unless ``output_dir`` is given::

        skeleton.yaml                     frozen copy of the skeleton
        data_2d/<camera>_keypoints.npy    (also .npz, and _metadata.json)
        qc/pose_estimation_summary.txt
        qc/labeled_videos/<camera>_labeled.mp4
    
    Performance notes:
    - process_all_videos() runs cameras in parallel using multiprocessing
    - Each worker gets its own backend instance
    - On Apple Silicon (M3), expect ~2-3x speedup with 3+ cameras
    - For single-camera use, the overhead is minimal
    
    Attributes:
        input_dir (Path): Directory containing synchronized videos
        output_dir (Path): Directory for output files
        data_2d_dir (Path): Keypoint files
        qc_dir (Path): Quality-control files (summary, labeled videos)
        labeled_videos_dir (Path): Labeled videos (created when they are saved)
        
    Example:
        >>> processor = PoseProcessor(
        ...     input_dir="path/to/trial/sync",
        ... )
        >>> metrics = processor.process_all_videos()
        >>> for metric in metrics.values():
        ...     print(metric)
    """
    
    # ── Skeleton topology (from the skeleton descriptor) ──
    # pose2d runs MediaPipe inference, so its default skeleton is MediaPipe
    # Pose. These class attributes are derived from the descriptor so the
    # topology lives in one place. To process with a different skeleton,
    # subclass and set SKELETON, or call set_skeleton() before instantiating.
    SKELETON = _skeletons.load()  # mediapipe_pose

    MEDIAPIPE_LANDMARK_NAMES = SKELETON.names

    # Landmark groups for filtering (resolved by group / anchor)
    FACE_LANDMARKS = list(SKELETON.group_indices("face"))
    HAND_LANDMARKS = list(SKELETON.group_indices("hand"))
    SHOULDER_LANDMARKS = [SKELETON.anchor("left_shoulder"),
                          SKELETON.anchor("right_shoulder")]
    HIP_LANDMARKS = [SKELETON.anchor("left_hip"), SKELETON.anchor("right_hip")]
    # Arm = arm-group members that aren't shoulders or hands
    _arm_all = set(SKELETON.group_indices("left_arm")) | set(SKELETON.group_indices("right_arm"))
    ARM_LANDMARKS = sorted(_arm_all - set(SHOULDER_LANDMARKS) - set(HAND_LANDMARKS))
    # Leg = leg-group members that aren't hips; foot = heels + foot indices
    _leg_all = sorted((set(SKELETON.group_indices("left_leg"))
                       | set(SKELETON.group_indices("right_leg"))) - set(HIP_LANDMARKS))
    _foot_names = ("left_heel", "right_heel", "left_foot_index", "right_foot_index")
    FOOT_LANDMARKS = sorted(_SKELETON.index_of(_n) for _n in _foot_names
                            if _n in _SKELETON.names)
    LEG_LANDMARKS = sorted(set(_leg_all) - set(FOOT_LANDMARKS))

    # Landmarks to keep (upper body) / remove (hips and below)
    KEEP_LANDMARKS = sorted(set(FACE_LANDMARKS) | set(SHOULDER_LANDMARKS)
                            | set(ARM_LANDMARKS) | set(HAND_LANDMARKS))
    REMOVE_LANDMARKS = sorted(set(HIP_LANDMARKS) | set(LEG_LANDMARKS) | set(FOOT_LANDMARKS))

    # Skeleton connections, as (start, end) landmark indices
    SKELETON_CONNECTIONS = SKELETON.edges
    
    def __init__(
        self,
        input_dir: str,
        output_dir: Optional[str] = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 2,
        enable_segmentation: bool = False,
        smooth_landmarks: bool = True,
        max_workers: Optional[int] = None,
        backend: str = "mediapipe",
        backend_settings: Optional[dict] = None,
        overlay_style: Optional[dict] = None,
        run_name: Optional[str] = None,
    ):
        """
        Initialize the pose processor.
        
        Args:
            input_dir: Path to directory containing synchronized videos
            output_dir: Path to directory for output files. Defaults to
                        <trial>/pose2d/<run_name>, where <trial> is the parent
                        of input_dir.
            min_detection_confidence: MediaPipe: minimum confidence for detection (0.0-1.0)
            min_tracking_confidence: MediaPipe: minimum confidence for tracking (0.0-1.0)
            model_complexity: MediaPipe: model complexity (0, 1, or 2, higher = more accurate)
            enable_segmentation: MediaPipe: whether to generate segmentation mask
            smooth_landmarks: MediaPipe: kept for older settings; MediaPipe now
                              always smooths across frames, so False has no effect
            max_workers: Max parallel camera workers. Defaults to min(n_cameras, cpu_count).
                         Set to 1 to disable parallelism.
            backend: Pose model to use; see camkit3d.pose2d.available_backends().
            backend_settings: Settings for the backend. For MediaPipe they take
                              precedence over the MediaPipe arguments above.
            overlay_style: Keyword arguments for camkit3d.pose2d.draw_pose, e.g.
                           {"line_color": "black"}.
            run_name: Output subfolder under <trial>/pose2d/ (lowercase letters,
                      digits and hyphens). Defaults to the backend's own name,
                      e.g. "mediapipe-pose". Not used when output_dir is given.
        """
        # Legacy MediaPipe settings, also used by the ``pose`` property
        self._pose_config = dict(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
            enable_segmentation=enable_segmentation,
            smooth_landmarks=smooth_landmarks,
        )
        self._pose = None
        if backend == "mediapipe":
            self._pose_config.update(backend_settings or {})
            backend_settings = self._pose_config

        # This instance only describes the backend. Workers get its name and
        # settings and load the model themselves, as models can't be pickled.
        self._backend = get_backend(backend, **(backend_settings or {}))
        self.backend = backend
        self.backend_settings = self._backend.settings

        # Draw on a blank image, so a typo in the style fails here and not in a worker
        self.overlay_style = dict(overlay_style or {})
        n_landmarks = self._backend.skeleton.num_landmarks
        draw_pose(np.zeros((8, 8, 3), np.uint8), np.zeros((n_landmarks, 3)),
                  self._backend.skeleton, **self.overlay_style)

        self.input_dir = Path(input_dir)
        if output_dir is None:
            run_name = run_name or self._backend.default_run_name
            if not re.fullmatch(r"[a-z0-9-]+", run_name):
                raise ValueError(
                    f"run_name may only contain lowercase letters, digits and hyphens, "
                    f"got {run_name!r}"
                )
            # absolute(), not resolve(): if the video folder is a link, the output
            # belongs beside the link, not beside the folder it points to.
            output_dir = self.input_dir.absolute().parent / POSE2D_DIRNAME / run_name
        self.output_dir = Path(output_dir)
        
        self.data_2d_dir = self.output_dir / "data_2d"
        self.data_2d_dir.mkdir(parents=True, exist_ok=True)
        self.qc_dir = self.output_dir / "qc"
        self.qc_dir.mkdir(exist_ok=True)
        self.labeled_videos_dir = self.qc_dir / "labeled_videos"  # created when needed
        self.logs_dir = self.qc_dir / "logs"   # backend's native logging, one file per camera
        
        # Parallelism settings
        self.max_workers = max_workers
        
        logger.info(f"PoseProcessor initialized")
        logger.info(f"Input directory: {self.input_dir}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Backend: {self.backend} {self.backend_settings}")

    @property
    def pose(self):
        """Loaded MediaPipe backend, created on first use (kept for older code).

        MediaPipe removed the old ``mp.solutions.pose.Pose`` object this used to
        return. This now returns a :class:`MediaPipeBackend`: call
        ``predict(frame_bgr)`` on it instead of ``process(frame_rgb)``.
        """
        if self._pose is None:
            from .backends.mediapipe import MediaPipeBackend
            self._pose = MediaPipeBackend(**self._pose_config)
            self._pose.setup()
        return self._pose

    def _prepare_output(self, save_labeled_videos: bool) -> None:
        """Freeze the skeleton and create the folders the workers write to."""
        freeze_skeleton(self._backend.skeleton_id, self.output_dir)
        self.logs_dir.mkdir(exist_ok=True)
        if save_labeled_videos:
            self.labeled_videos_dir.mkdir(exist_ok=True)

    def _worker_kwargs(self, video_path: Path, save_labeled_video: bool,
                       draw_skeleton: bool = True) -> dict:
        """Arguments for process_video_worker (all picklable)."""
        return dict(
            video_path=str(video_path),
            labeled_videos_dir=str(self.labeled_videos_dir),
            data_2d_dir=str(self.data_2d_dir),
            save_labeled_video=save_labeled_video,
            draw_skeleton=draw_skeleton,
            backend_name=self.backend,
            backend_settings=self.backend_settings,
            overlay_style=self.overlay_style,
            native_log_dir=str(self.logs_dir),
        )

    def get_video_files(self) -> List[Path]:
        """
        Get all video files from the input directory.

        Skips the hidden "._" files macOS adds to external drives.
        
        Returns:
            List of Path objects for video files
        """
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(self.input_dir.glob(f'*{ext}'))
        
        video_files = sorted(v for v in video_files if not v.name.startswith("._"))
        logger.info(f"Found {len(video_files)} video files")
        
        return video_files
    
    def process_video(
        self,
        video_path: Path,
        save_labeled_video: bool = True,
        draw_skeleton: bool = True
    ) -> Tuple[np.ndarray, PoseEstimationMetrics]:
        """
        Process a single video file (in-process).
        
        For parallel multi-camera processing, prefer process_all_videos().
        
        Args:
            video_path: Path to input video
            save_labeled_video: Whether to save video with skeleton overlay
            draw_skeleton: Whether to draw skeleton on frames
            
        Returns:
            Tuple of (keypoints_array, metrics)
            - keypoints_array: shape (n_frames, n_keypoints, 3) [x, y, confidence]
            - metrics: PoseEstimationMetrics object
        """
        self._prepare_output(save_labeled_video)
        _, keypoints, metrics = process_video_worker(
            **self._worker_kwargs(video_path, save_labeled_video, draw_skeleton)
        )
        return keypoints, metrics
    
    def process_all_videos(
        self,
        save_labeled_videos: bool = True
    ) -> Dict[str, PoseEstimationMetrics]:
        """
        Process all videos in the input directory, in parallel.
        
        Each camera is processed in its own subprocess with its own
        backend instance.  On an M3 MacBook Air with 3 cameras
        this typically gives a ~2-3x wall-clock speedup.
        
        Args:
            save_labeled_videos: Whether to save videos with skeleton overlay
            
        Returns:
            Dictionary mapping camera names to metrics
        """
        video_files = self.get_video_files()
        
        if not video_files:
            logger.warning("No video files found!")
            return {}

        self._prepare_output(save_labeled_videos)

        n_videos = len(video_files)
        # Default: one worker per camera, capped at CPU count
        n_workers = self.max_workers or min(n_videos, os.cpu_count() or 1)
        # Don't spawn more workers than videos
        n_workers = min(n_workers, n_videos)
        if not self._backend.parallel_safe:
            n_workers = 1

        all_metrics: Dict[str, PoseEstimationMetrics] = {}
        all_keypoints: Dict[str, np.ndarray] = {}

        t0 = time.perf_counter()

        if n_workers <= 1:
            # ── Sequential fallback (single video or explicit max_workers=1) ──
            logger.info(f"Processing {n_videos} video(s) sequentially")
            pbar = tqdm(total=n_videos, desc="Processing videos", unit="video")
            for video_path in video_files:
                camera_name, keypoints, metrics = process_video_worker(
                    **self._worker_kwargs(video_path, save_labeled_videos)
                )
                all_metrics[camera_name] = metrics
                all_keypoints[camera_name] = keypoints
                pbar.set_postfix_str(f"{camera_name} - {metrics.detection_rate:.1%} detection")
                pbar.update(1)
            pbar.close()
        else:
            # ── Parallel processing ──────────────────────────────────────
            logger.info(
                f"Processing {n_videos} videos in parallel "
                f"({n_workers} workers)"
            )

            # Use 'spawn' context: safest on macOS and avoids fork issues
            # with MediaPipe / OpenCV.
            ctx = _mp.get_context("spawn")
            
            # Create progress queue for real-time updates
            manager = ctx.Manager()
            progress_queue = manager.Queue()
            
            # Get frame counts and create progress bars
            video_frame_counts = {}
            progress_bars = {}
            
            for idx, video_path in enumerate(video_files):
                cap = cv2.VideoCapture(str(video_path))
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cam_name = video_path.stem
                video_frame_counts[cam_name] = frame_count
                cap.release()
                
                # Create a progress bar for each video with unique position
                progress_bars[cam_name] = tqdm(
                    total=frame_count,
                    desc=f"{cam_name}",
                    position=idx,
                    leave=True,
                    unit="frame"
                )
            
            # Thread to monitor progress queue and update correct progress bar
            stop_monitoring = threading.Event()
            
            def monitor_progress():
                frames_processed = {cam: 0 for cam in video_frame_counts.keys()}
                while not stop_monitoring.is_set():
                    try:
                        camera_name, frame_idx, total = progress_queue.get(timeout=0.1)
                        if camera_name in progress_bars:
                            frames_done = frame_idx - frames_processed[camera_name]
                            frames_processed[camera_name] = frame_idx
                            progress_bars[camera_name].update(frames_done)
                    except:
                        pass
            
            monitor_thread = threading.Thread(target=monitor_progress, daemon=True)
            monitor_thread.start()
            
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
            ) as executor:
                future_to_cam = {}
                for video_path in video_files:
                    fut = executor.submit(
                        process_video_worker,
                        progress_queue=progress_queue,
                        **self._worker_kwargs(video_path, save_labeled_videos),
                    )
                    future_to_cam[fut] = video_path.stem

                for future in as_completed(future_to_cam):
                    cam = future_to_cam[future]
                    try:
                        camera_name, keypoints, metrics = future.result()
                        all_metrics[camera_name] = metrics
                        all_keypoints[camera_name] = keypoints
                        
                        # Close the progress bar for this camera
                        if camera_name in progress_bars:
                            # Workers report every 10 frames: fill in the rest
                            progress_bars[camera_name].n = progress_bars[camera_name].total
                            progress_bars[camera_name].set_postfix_str(
                                f"✓ {metrics.detection_rate:.1%} detection"
                            )
                            progress_bars[camera_name].close()
                        
                        logger.info(
                            f"✓ {camera_name} done — "
                            f"detection rate {metrics.detection_rate:.1%}"
                        )
                    except Exception as exc:
                        logger.error(f"✗ {cam} failed: {exc}")
                        if cam in progress_bars:
                            progress_bars[cam].close()
            
            # Stop monitoring and clean up
            stop_monitoring.set()
            monitor_thread.join(timeout=1.0)
            
            # Ensure all progress bars are closed
            for pbar in progress_bars.values():
                if not pbar.disable:
                    pbar.close()


        elapsed = time.perf_counter() - t0
        logger.info(f"All videos processed in {elapsed:.1f}s")

        # Save combined summary
        self._save_summary(all_metrics)
        
        return all_metrics
    
    def _save_keypoints_data(self, camera_name: str, keypoints: np.ndarray):
        """
        Save keypoints data in multiple formats.
        
        Args:
            camera_name: Name of the camera
            keypoints: Keypoint array (n_frames, n_landmarks, 3)
        """
        save_keypoints(camera_name, keypoints, self.data_2d_dir,
                       self._backend.skeleton, self._backend.info())
    
    def _save_summary(self, metrics_dict: Dict[str, PoseEstimationMetrics]):
        """
        Save a summary of all processing metrics.
        
        Args:
            metrics_dict: Dictionary of camera names to metrics
        """
        summary_path = self.qc_dir / "pose_estimation_summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write(f"{self.backend.upper()} POSE ESTIMATION SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            
            for camera_name, metrics in metrics_dict.items():
                f.write(str(metrics))
                f.write("\n")
            
            # Overall statistics
            f.write("\nOVERALL STATISTICS\n")
            f.write("=" * 70 + "\n")
            
            avg_detection_rate = np.mean([m.detection_rate for m in metrics_dict.values()])
            avg_confidence = np.mean([m.avg_confidence for m in metrics_dict.values()])
            
            f.write(f"Number of cameras: {len(metrics_dict)}\n")
            f.write(f"Average detection rate: {avg_detection_rate:.2%}\n")
            f.write(f"Average confidence: {avg_confidence:.4f}\n")
        
        logger.info(f"Summary saved to {summary_path}")
    
    def smooth_keypoints_butterworth(
        self,
        keypoints: np.ndarray,
        cutoff_freq: float = 2.0,
        sampling_freq: float = 30.0,
        order: int = 4,
        interpolate_nans: bool = True,
        restore_nans: bool = True
    ) -> np.ndarray:
        """Same as :func:`camkit3d.pose2d.smooth_keypoints_butterworth`."""
        return smooth_keypoints_butterworth(
            keypoints, cutoff_freq, sampling_freq, order, interpolate_nans, restore_nans
        )

    @staticmethod
    def detect_face_at_edge(
        keypoints_2d: np.ndarray,
        frame_width: int,
        frame_height: int,
        edge_margin_px: int = 50,
        min_face_landmarks_visible: int = 5,
        confidence_threshold: float = 0.5
    ) -> np.ndarray:
        """
        Detect when face landmarks are near frame edges (likely problematic).
        
        Strategy: If face is within edge_margin_px of any frame edge AND fewer than
        min_face_landmarks_visible have good confidence, mark all face landmarks
        for that frame as suspicious.
        
        Args:
            keypoints_2d: Shape (n_frames, n_landmarks, 3) where last dim is [x, y, confidence]
            frame_width: Width of video frame in pixels
            frame_height: Height of video frame in pixels
            edge_margin_px: Distance from edge to consider "at edge" (default: 50px)
            min_face_landmarks_visible: Minimum face points needed for valid detection (default: 5)
            confidence_threshold: Confidence threshold for "visible" (default: 0.5)
        
        Returns:
            Boolean mask of shape (n_frames, n_landmarks) indicating problematic face landmarks
            True = suspicious face landmark, should be filtered/handled carefully
        """
        n_frames, n_landmarks, _ = keypoints_2d.shape
        
        suspicious_mask = np.zeros((n_frames, n_landmarks), dtype=bool)
        
        for frame_idx in range(n_frames):
            face_data = keypoints_2d[frame_idx, PoseProcessor.FACE_LANDMARKS, :]
            
            # Extract x, y, confidence
            x_coords = face_data[:, 0]
            y_coords = face_data[:, 1]
            confidences = face_data[:, 2]
            
            # Count visible face landmarks
            n_visible = np.sum(confidences > confidence_threshold)
            
            if n_visible < min_face_landmarks_visible:
                # Too few face landmarks visible - likely at edge or occluded
                suspicious_mask[frame_idx, PoseProcessor.FACE_LANDMARKS] = True
                continue
            
            # Check if any face landmark is near edge
            valid_points = confidences > confidence_threshold
            
            if not np.any(valid_points):
                continue
            
            x_valid = x_coords[valid_points]
            y_valid = y_coords[valid_points]
            
            # Check proximity to edges
            near_left = np.any(x_valid < edge_margin_px)
            near_right = np.any(x_valid > frame_width - edge_margin_px)
            near_top = np.any(y_valid < edge_margin_px)
            near_bottom = np.any(y_valid > frame_height - edge_margin_px)
            
            if near_left or near_right or near_top or near_bottom:
                suspicious_mask[frame_idx, PoseProcessor.FACE_LANDMARKS] = True
        
        return suspicious_mask
    
    @staticmethod
    def remove_lower_body_keypoints(
        keypoints_2d: np.ndarray
    ) -> np.ndarray:
        """
        Remove lower-body landmarks (hips and everything below) by setting them to NaN.

        For upper-body tasks (face, shoulders, arms, hands) the legs and feet carry
        no useful signal and only add noise to downstream triangulation, so they are
        dropped here. Face, shoulder, arm and hand landmarks are left untouched.

        Args:
            keypoints_2d: Shape (n_frames, n_landmarks, 3), last dim is [x, y, confidence]

        Returns:
            A copy of the array with REMOVE_LANDMARKS (hips, legs, feet) set to NaN.
        """
        cleaned = keypoints_2d.copy()
        cleaned[:, PoseProcessor.REMOVE_LANDMARKS, :] = np.nan
        logger.info(f"  ✓ Removed {len(PoseProcessor.REMOVE_LANDMARKS)} landmarks (hips and below)")
        logger.info(f"  ✓ Kept {len(PoseProcessor.KEEP_LANDMARKS)} landmarks (face, shoulders, arms, hands)")
        return cleaned

    @staticmethod
    def clean_face_points(
        keypoints_2d: np.ndarray,
        frame_width: int,
        frame_height: int,
        face_edge_strategy: str = 'reduce_confidence',
        edge_margin_px: int = 50,
        confidence_reduction_factor: float = 0.3
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect and handle spurious face landmarks near the frame edges.

        Face landmarks tend to be unreliable when the face is close to a frame
        boundary or only partially visible. This detects those frames and either
        down-weights or removes the affected face landmarks. Only face landmarks
        are ever modified; shoulders, arms and hands keep their original values.

        Args:
            keypoints_2d: Shape (n_frames, n_landmarks, 3), last dim is [x, y, confidence]
            frame_width: Width of video frame in pixels
            frame_height: Height of video frame in pixels
            face_edge_strategy: How to handle suspicious face landmarks:
                - 'reduce_confidence': Multiply confidence by reduction factor (default)
                - 'remove': Set suspicious face landmarks to NaN
                - 'keep': Keep for manual handling (just return mask)
            edge_margin_px: Pixels from edge for face detection (default: 50)
            confidence_reduction_factor: Factor to reduce confidence by (default: 0.3)

        Returns:
            Tuple of:
            - Cleaned keypoints array (a copy)
            - Face edge mask of shape (n_frames, n_landmarks)
        """
        cleaned = keypoints_2d.copy()

        face_edge_mask = PoseProcessor.detect_face_at_edge(
            keypoints_2d,  # Use the input as-is for detection
            frame_width,
            frame_height,
            edge_margin_px=edge_margin_px
        )

        n_suspicious = np.sum(face_edge_mask[:, PoseProcessor.FACE_LANDMARKS])
        n_face_total = face_edge_mask.shape[0] * len(PoseProcessor.FACE_LANDMARKS)
        pct_suspicious = 100 * n_suspicious / n_face_total

        # Restrict any action to face landmarks only
        face_mask_only = face_edge_mask.copy()
        for i in range(face_mask_only.shape[1]):
            if i not in PoseProcessor.FACE_LANDMARKS:
                face_mask_only[:, i] = False

        if face_edge_strategy == 'reduce_confidence':
            cleaned[face_mask_only, 2] *= confidence_reduction_factor
            logger.info(f"  ✓ Reduced confidence for {n_suspicious} suspicious face landmarks "
                      f"({pct_suspicious:.1f}%) to {confidence_reduction_factor*100:.0f}%")

        elif face_edge_strategy == 'remove':
            cleaned[face_mask_only] = np.nan
            logger.info(f"  ✓ Removed {n_suspicious} suspicious face landmarks ({pct_suspicious:.1f}%)")

        elif face_edge_strategy == 'keep':
            logger.info(f"  ✓ Detected {n_suspicious}/{n_face_total} ({pct_suspicious:.1f}%) "
                      f"suspicious face landmarks (mask returned for manual handling)")

        else:
            raise ValueError(f"Unknown face_edge_strategy: {face_edge_strategy}")

        return cleaned, face_edge_mask

    def __del__(self):
        """Close the MediaPipe instance, if the ``pose`` property created one."""
        if getattr(self, '_pose', None) is not None:
            self._pose.close()


# ── Standalone batch functions ────────────────────────────────────────────────
# These operate on directories of keypoint files and don't need a PoseProcessor
# instance. They wrap the per-array methods on PoseProcessor.

def smooth_keypoints_directory(
    input_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    cutoff_freq: float = 4.0,
    sampling_freq: float = 30.0,
    order: int = 4,
    interpolate_nans: bool = True,
    restore_nans: bool = True,
    pattern: str = "*_keypoints.npy",
) -> Dict[str, np.ndarray]:
    """
    Batch temporal smoothing: Butterworth low-pass over every keypoint file in a directory.

    If output_dir is None, smoothed data overwrites the raw files in place.
    Only x, y are filtered; the confidence channel (index 2) is left untouched.

    Args:
        input_dir: Directory containing keypoint files (e.g. the data_2d folder)
        output_dir: Directory to save smoothed files. If None (default), files
                    are overwritten in place in input_dir.
        cutoff_freq: Low-pass cutoff in Hz (default: 4.0). Lower = smoother.
        sampling_freq: Frame rate in Hz (default: 30.0). Must exceed 2*cutoff_freq.
        order: Butterworth filter order (default: 4)
        interpolate_nans: Interpolate NaNs before filtering (default: True)
        restore_nans: Restore original NaN positions after filtering (default: True)
        pattern: Glob pattern for keypoint files (default: "*_keypoints.npy")

    Returns:
        Dictionary mapping camera names to smoothed keypoint arrays.

    Example:
        >>> from camkit3d.pose2d import smooth_keypoints_directory
        >>> # Overwrite raw keypoints in place
        >>> smooth_keypoints_directory(
        ...     input_dir="/path/to/data_2d",
        ...     cutoff_freq=4.0,
        ...     sampling_freq=29.97,
        ... )
    """
    input_dir = Path(input_dir)
    output_dir = input_dir if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    in_place = output_dir.resolve() == input_dir.resolve()

    if cutoff_freq >= sampling_freq / 2:
        raise ValueError(
            f"cutoff_freq ({cutoff_freq} Hz) must be < Nyquist ({sampling_freq/2} Hz)"
        )

    nyquist = sampling_freq / 2.0
    b, a = butter(order, cutoff_freq / nyquist, btype="low", analog=False)

    files = [f for f in sorted(input_dir.glob(pattern))
            if not f.name.startswith("._")
            and not f.name.endswith("_face_edge_mask.npy")]
    
    if not files:
        logger.warning(f"No files found matching pattern: {pattern}")
        return {}

    logger.info(f"Found {len(files)} keypoint files to smooth")
    logger.info(f"Cutoff: {cutoff_freq}Hz | Sampling: {sampling_freq}Hz | Order: {order}")
    logger.info(f"Writing {'in place (overwriting raw files)' if in_place else f'to {output_dir}'}")

    min_points = max(2 * order + 1, 10)
    smoothed_dict = {}

    for file_path in files:
        camera_name = file_path.stem
        logger.info(f"\nProcessing {file_path.name}...")
        kp = np.load(file_path)
        logger.info(f"  Loaded: {kp.shape}")

        smoothed = kp.copy()
        n_frames, n_kp, _ = kp.shape

        for k in range(n_kp):
            for dim in range(2):  # x, y only
                sig = kp[:, k, dim].copy()
                nan_mask = np.isnan(sig)
                n_nan = int(nan_mask.sum())

                if n_frames - n_nan < min_points:
                    continue  # too few valid points; leave untouched

                if n_nan > 0 and interpolate_nans:
                    valid = np.where(~nan_mask)[0]
                    vals = sig[~nan_mask]
                    interp = interp1d(valid, vals, kind="linear",
                                      bounds_error=False,
                                      fill_value=(vals[0], vals[-1]))
                    sig = interp(np.arange(n_frames))
                elif n_nan > 0:
                    continue

                filt = filtfilt(b, a, sig)
                if restore_nans and n_nan > 0:
                    filt[nan_mask] = np.nan
                smoothed[:, k, dim] = filt

        smoothed_dict[camera_name] = smoothed
        np.save(output_dir / file_path.name, smoothed)
        logger.info(f"  ✓ Saved: {output_dir / file_path.name}")

    logger.info("\n" + "="*70)
    logger.info("Smoothing complete!")
    logger.info(f"Output directory: {output_dir}")
    logger.info("="*70)

    return smoothed_dict


def remove_lower_body_directory(
    input_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    pattern: str = "*_keypoints.npy",
) -> Dict[str, np.ndarray]:
    """
    Batch lower-body removal: NaN out hips/legs/feet for every keypoint file in a directory.

    If output_dir is None, results overwrite the input files in place.

    Args:
        input_dir: Directory containing keypoint files
        output_dir: Directory to save results. If None (default), overwrite in place.
        pattern: Glob pattern for keypoint files (default: "*_keypoints.npy")

    Returns:
        Dictionary mapping camera names to processed keypoint arrays.

    Example:
        >>> from camkit3d.pose2d import remove_lower_body_directory
        >>> remove_lower_body_directory(
        ...     input_dir="/path/to/data_2d",
        ...     output_dir="/path/to/data_2d_upper",
        ... )
    """
    input_dir = Path(input_dir)
    output_dir = input_dir if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    in_place = output_dir.resolve() == input_dir.resolve()

    files = [f for f in sorted(input_dir.glob(pattern))
             if not f.name.startswith("._")
             and not f.name.endswith("_face_edge_mask.npy")]
    if not files:
        logger.warning(f"No files found matching pattern: {pattern}")
        return {}

    logger.info(f"Found {len(files)} keypoint files for lower-body removal")
    logger.info(f"Writing {'in place (overwriting input files)' if in_place else f'to {output_dir}'}")
    logger.info("="*70)

    result_dict = {}
    for file_path in files:
        camera_name = file_path.stem
        logger.info(f"\nProcessing {file_path.name}...")
        kp = np.load(file_path)
        logger.info(f"  Loaded: {kp.shape}")

        kept = PoseProcessor.remove_lower_body_keypoints(kp)
        result_dict[camera_name] = kept

        np.save(output_dir / file_path.name, kept)
        logger.info(f"  ✓ Saved: {output_dir / file_path.name}")

    logger.info("\n" + "="*70)
    logger.info("Lower-body removal complete!")
    logger.info(f"Output directory: {output_dir}")
    logger.info("="*70)

    return result_dict


def clean_face_points_directory(
    input_dir: Union[str, Path],
    frame_width: int,
    frame_height: int,
    output_dir: Optional[Union[str, Path]] = None,
    face_edge_strategy: str = 'reduce_confidence',
    edge_margin_px: int = 50,
    confidence_reduction_factor: float = 0.3,
    pattern: str = "*_keypoints.npy",
    save_face_masks: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Batch face cleaning: handle spurious edge face landmarks for every keypoint file.

    If output_dir is None, results overwrite the input files in place.

    Args:
        input_dir: Directory containing keypoint files
        frame_width: Width of video frames in pixels
        frame_height: Height of video frames in pixels
        output_dir: Directory to save results. If None (default), overwrite in place.
        face_edge_strategy: 'reduce_confidence', 'remove', or 'keep' (default: 'reduce_confidence')
        edge_margin_px: Distance from frame edge (px) to consider "at edge" (default: 50)
        confidence_reduction_factor: Confidence multiplier for suspicious faces (default: 0.3)
        pattern: Glob pattern for keypoint files (default: "*_keypoints.npy")
        save_face_masks: Save face edge masks alongside output (default: True)

    Returns:
        Dictionary mapping camera names to cleaned keypoint arrays.

    Example:
        >>> from camkit3d.pose2d import clean_face_points_directory
        >>> clean_face_points_directory(
        ...     input_dir="/path/to/data_2d_upper",
        ...     frame_width=1920,
        ...     frame_height=1080,
        ...     output_dir="/path/to/data_2d_cleaned",
        ... )
    """
    input_dir = Path(input_dir)
    output_dir = input_dir if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    in_place = output_dir.resolve() == input_dir.resolve()

    files = [f for f in sorted(input_dir.glob(pattern))
             if not f.name.startswith("._")
             and not f.name.endswith("_face_edge_mask.npy")]
    if not files:
        logger.warning(f"No files found matching pattern: {pattern}")
        return {}

    logger.info(f"Found {len(files)} keypoint files for face cleaning")
    logger.info(f"Frame dimensions: {frame_width}x{frame_height}")
    logger.info(f"Face edge strategy: {face_edge_strategy}")
    logger.info(f"Edge margin: {edge_margin_px}px")
    if face_edge_strategy == 'reduce_confidence':
        logger.info(f"Confidence reduction: {confidence_reduction_factor} "
                  f"(suspicious faces → {confidence_reduction_factor*100:.0f}% confidence)")
    logger.info(f"Writing {'in place (overwriting input files)' if in_place else f'to {output_dir}'}")
    logger.info("="*70)

    cleaned_dict = {}
    for file_path in files:
        camera_name = file_path.stem
        logger.info(f"\nProcessing {file_path.name}...")
        kp = np.load(file_path)
        logger.info(f"  Loaded: {kp.shape}")

        cleaned, face_mask = PoseProcessor.clean_face_points(
            kp,
            frame_width,
            frame_height,
            face_edge_strategy=face_edge_strategy,
            edge_margin_px=edge_margin_px,
            confidence_reduction_factor=confidence_reduction_factor,
        )
        cleaned_dict[camera_name] = cleaned

        np.save(output_dir / file_path.name, cleaned)
        logger.info(f"  ✓ Saved: {output_dir / file_path.name}")

        if save_face_masks and face_mask is not None:
            mask_filename = file_path.name.replace('.npy', '_face_edge_mask.npy')
            np.save(output_dir / mask_filename, face_mask)
            logger.info(f"  ✓ Saved face mask: {output_dir / mask_filename}")

    logger.info("\n" + "="*70)
    logger.info("Face cleaning complete!")
    logger.info(f"Output directory: {output_dir}")
    logger.info("="*70)

    return cleaned_dict
