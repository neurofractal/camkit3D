# Stage 3 — 2D pose estimation

`camkit3d.pose2d`

Runs MediaPipe Pose on each synchronised video to extract 33 body keypoints per frame (x, y, confidence). Processing is parallelised across cameras. After estimation, a set of optional cleaning steps prepare the 2D trajectories for triangulation.

## Estimate keypoints

```python
from camkit3d.pose2d import PoseProcessor

processor = PoseProcessor(
    input_dir="recordings/trial_001/synchronized_videos",
    model_complexity=2,          # 0 fastest … 2 most accurate
)
metrics = processor.process_all_videos(save_labeled_videos=True)
```

**Outputs:** in `recordings/trial_001/pose2d/mediapipe-pose/`: `data_2d/camera_*_keypoints.npy` (frames × 33 × 3), and labelled overlay videos in `qc/labeled_videos/`. Pass `output_dir` to write elsewhere. `metrics` reports per-camera detection rate and confidence.

## Clean the keypoints

Three directory-level functions prepare the data for triangulation. Each takes an `input_dir` and, by default, overwrites the files in place (pass `output_dir` to keep originals).

```python
from camkit3d.pose2d import (
    smooth_keypoints_directory,
    remove_lower_body_directory,
    clean_face_points_directory,
)

data_2d = "recordings/trial_001/pose2d/mediapipe-pose/data_2d"

# 1. Butterworth low-pass on x, y, z — removes jitter before triangulation amplifies it
smooth_keypoints_directory(data_2d, cutoff_freq=4.0, sampling_freq=30.0)

# 2. Drop hips and below (NaN) — keeps face, shoulders, arms, hands
remove_lower_body_directory(data_2d)

# 3. Down-weight or remove unreliable face landmarks near frame edges
clean_face_points_directory(data_2d, frame_width=1920, frame_height=1080)
```

**Smoothing** filters only the x/y channels (confidence untouched); set `sampling_freq` to your true frame rate. **Lower-body removal** affects only hips/legs/feet. **Face cleaning** flags face landmarks that are occluded or near a frame border and removes them or reduces their confidence.

!!! tip "Smooth before you triangulate"
    See the [Smoothing Strategy](smoothing.md) page for why 2D smoothing
    before triangulation is the recommended default.

## Overlay videos

`overlay_style` sets how the labelled videos look. It takes the keyword arguments of `camkit3d.pose2d.draw_pose`: `line_color` (`"white"` or `"black"`), `conf_threshold`, `point_radius`, `face_point_radius`, `hand_point_radius` and `line_thickness`. Face and hand points are smaller than body points by default.

```python
processor = PoseProcessor(
    input_dir="recordings/trial_001/synchronized_videos",
    overlay_style={"line_color": "black"},
)
```

## Backends

The pose model is a *backend*, chosen with `PoseProcessor(backend="mediapipe")`. MediaPipe Pose is the default and, for now, the only one; `available_backends()` lists them.

A backend is a small class that loads a model and turns one video frame into keypoints and confidence scores. It also names the skeleton those keypoints follow. Reading videos, drawing, saving and metrics are shared by all backends. To add one:

1. Subclass `PoseBackend` from `src/camkit3d/pose2d/base.py`, which documents each method. `backends/mediapipe.py` is a complete example.
2. Register it in `src/camkit3d/pose2d/registry.py`.
3. Add a skeleton YAML if the model's landmarks need a new one.

Each `_metadata.json` records the model that made the keypoints: `skeleton_id`, `skeleton_sha256`, `backend`, `backend_settings` and `backend_versions`. See [Data organisation](../data_organisation.md).
