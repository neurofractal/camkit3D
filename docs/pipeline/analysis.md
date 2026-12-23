# Stage 5 — Analysis and animation

`camkit3d.analysis`

Tools for inspecting and presenting triangulated 3D pose data (shape `(n_frames, n_keypoints, 3)`, units in mm, missing detections as NaN). The module is skeleton-agnostic: landmark indices are resolved by name from the loaded descriptor, so the same workflow applies to any defined skeleton (e.g. `mediapipe_pose`, `mediapipe_holistic`).

```python
import numpy as np
from camkit3d import skeletons
from camkit3d.analysis import (
    detect_person_orientation,
    align_pose_to_standard_frame,
    plot_aligned_skeleton,
    interpolate_nans,
    animate_3d_pose,
)
from camkit3d.quick_view import quick_view

points_3d = np.load("pose3d/mediapipe-pose/pose_3d.npy")
pose = skeletons.load()  # mediapipe_pose by default
```

## Module layout

Every function is imported from `camkit3d.analysis`. The code is split by what it does:

| Module | Functions | Needs |
|---|---|---|
| `orientation.py` | `detect_person_orientation`, `align_pose_to_standard_frame`, `get_optimal_camera_angles` | numpy |
| `interpolation.py` | `interpolate_nans` | numpy, scipy |
| `plotting.py` | `plot_reprojection_errors`, `visualize_orientation`, `plot_aligned_skeleton` | matplotlib |
| `animation.py` | `animate_3d_pose`, `animate_3d_pose_multiangle` | matplotlib, FFmpeg |
| `interactive.py` | `interactive_pose_viewer` | matplotlib (Tk or Qt) |
| `_common.py` | `set_skeleton` (the default skeleton for every function) | |

The plotting functions are loaded on first use, so a script that only aligns or fills gaps doesn't import matplotlib. Outside a notebook, the first plotting import selects matplotlib's non-interactive `Agg` backend; `interactive_pose_viewer` switches to an interactive one. From the terminal, `python -m camkit3d.analysis pose_3d.npy` aligns a file and saves a front and a diagonal skeleton plot.

## Detect, align and plot orientation

`detect_person_orientation(points_3d)` derives a body-centred coordinate frame from the pose landmarks, so a recording can be re-expressed in upright, person-facing, floor-referenced coordinates independent of camera placement. **Up** runs from the hip midpoint to the shoulder midpoint (torso long axis), **forward** points out of the chest toward the nose, and **right** is the orthogonal third axis. If too few frames have both hips (for example the lower body was removed or filtered out), up is instead estimated from the shoulder midpoint to the ear midpoint, rotated back by a fixed 30° (`EAR_UP_CORRECTION_DEG`) because the head sits forward of the shoulders. This is approximate. The floor is estimated as the 5th percentile of ankle heights projected onto the up-axis. The function returns the three orthogonal axes, a `rotation_matrix` mapping world to anatomical frame, and `ground_plane_z`. Estimates are averaged across sampled frames for robustness.

```python
orientation = detect_person_orientation(points_3d, skeleton="mediapipe_pose")
```

`align_pose_to_standard_frame(points_3d)` applies the detected rotation so that X is medial-lateral, Y is anterior-posterior, and Z is superior-inferior. Orientation is auto-detected if not supplied. NaNs are preserved through the rotation. This standardises the frame so that downstream plots and viewpoints are consistent regardless of original camera geometry.

```python
points_3d_aligned, R, orient = align_pose_to_standard_frame(points_3d)
```

`plot_aligned_skeleton(...)` renders a single frame of the aligned skeleton with bones coloured by anatomical group and labelled anatomical axes. It is used to confirm visually that alignment succeeded before producing video output. Viewing angle is set with `elev` and `azim`.

```python
plot_aligned_skeleton(points_3d_aligned, elev=0, azim=90)
```
![](../images/align_pose.png)

## Interpolate missing data

`interpolate_nans(...)` fills short tracking dropouts. Each landmark coordinate is treated as an independent signal; only bounded gaps (valid data on both sides) up to `max_gap_seconds` are filled, while leading, trailing, and over-long gaps are left as NaN. This avoids fabricating data across long occlusions. The function returns the filled array and a `report` dict summarising gaps filled and skipped.

Key arguments:

- **`method`** — `"pchip"` (smooth, shape-preserving, no overshoot; recommended default for mocap), `"linear"` (fast but produces kinks at gap boundaries), or `"savgol"` (linear fill followed by Savitzky-Golay smoothing, for noisy data).
- **`max_gap_seconds`** — maximum gap duration to fill; longer gaps stay NaN.
- **`fps`** — frame rate, used to convert `max_gap_seconds` into frames.
- **`savgol_window`**, **`savgol_polyorder`** — Savitzky-Golay filter settings (used only when `method="savgol"`).
- **`verbose`** — print a summary of values and gaps filled or skipped.

```python
points_3d_filled, report = interpolate_nans(
    points_3d_aligned, method="pchip", max_gap_seconds=1.0, fps=30
)
```
![](../images/nans.png)


## Interactive viewers

Three interactive viewers are available for data inspection. 

**Data Viewer.** from `camkit3d.data_viewer`. Written in html.

```python
from camkit3d.data_viewer import data_viewer
data_viewer(all_data, fps=30) # all_data is (n_trials, frames, 33, 3) array
```

Or from terminal:
```bash
python -m camkit3d.data_viewer path_to_folder
```

![](../images/dataviewer.png)

data_viewer can load either raw data, individual datasets (single folder) or a folders of many datasets (many folders).

**Quick View.** From `camkit3d.quick_view`. A fast look at one 3D pose sequence: a standalone HTML file that plays the skeleton in the browser.

```python
from camkit3d.quick_view import quick_view
quick_view(points_3d_filled, fps=30, output_path="quick_view.html")
```

`quick_view` was called `viewer` (`from camkit3d.viewer import viewer`) before. The old name still works but is deprecated, and will be removed in a future release.
![](../images/viewer.png)

**Matplotlib Viewer.** `interactive_pose_viewer(...)` from `camkit3d.analysis`.

```python
from camkit3d.analysis import interactive_pose_viewer
%matplotlib qt
interactive_pose_viewer(points_3d_filled, fps=30, initial_view="front")
```

## Animate to video

`animate_3d_pose(...)` exports the skeleton as a real-time video via FFmpeg, using the matplotlib viewer from above. The camera can be fixed or rotating. Overlays (floor, axes, frame number, timestamp) and output quality (DPI and bitrate presets) are configurable.

```python
animate_3d_pose(
    points_3d_filled,
    output_path="animations/pose_front.mp4",
    view_mode="custom",
    elevation=20, azimuth_start=128, rotation_speed=0,
    show_floor=False, show_axes=True,
    keypoint_size=70, line_width=4,
    fps=30, quality="high",
)
```

![](../images/pose_front.gif)