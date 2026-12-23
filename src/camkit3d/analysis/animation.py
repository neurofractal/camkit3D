"""Animations for :mod:`camkit3d.analysis`.

  animate_3d_pose               Single-view animation with export options.
  animate_3d_pose_multiangle    2x2 front/right/top/left animation.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import math
from pathlib import Path

# plotting first: it chooses the matplotlib backend before pyplot loads
from .plotting import (
    _ALIGNED_VIEWS,
    _box_aspect,
    _compute_bounds,
    _draw_floor,
    _draw_skeleton_on_ax,
    _hide_axes_3d,
)
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

try:
    from tqdm import tqdm
except ImportError:
    # Lightweight fallback when tqdm is not installed
    def tqdm(iterable=None, total=None, desc=None, **kwargs):
        if iterable is not None:
            return iterable
        class _Dummy:
            def update(self, n=1): pass
            def __enter__(self): return self
            def __exit__(self, *a): pass
        return _Dummy()


# --- Single-view animation --------------------------------------------------

def animate_3d_pose(
    points_3d,
    output_path,
    fps=30,
    frames_to_animate=None,
    view_mode="rotating",
    elevation=20,
    azimuth_start=45,
    rotation_speed=0.5,
    rotation_axis="z",
    show_floor=True,
    show_frame_number=True,
    show_timestamp=True,
    show_axes=True,
    keypoint_size=50,
    line_width=2.5,
    figure_size=(12, 10),
    dpi=100,
    quality="high",
    skeleton=None,
):
    """
    Create an animated 3D visualization of pose over time.

    Parameters
    ----------
    points_3d : np.ndarray - (n_frames, n_keypoints, 3)
        The named views ('front', 'side', 'top') assume aligned data
        (align_pose_to_standard_frame); 'rotating' and 'custom' work on any.
    output_path : str - e.g. "pose.mp4"
    fps : int
    frames_to_animate : int or None (all)
    view_mode : str - 'rotating', 'front', 'side' (person's right),
        'top', 'diagonal', 'custom'
    elevation, azimuth_start : float - camera angles
    rotation_speed : float - degrees/frame for rotating mode
    rotation_axis : str - 'z', 'x', 'y', 'both'
    show_floor, show_frame_number, show_timestamp, show_axes : bool
    keypoint_size, line_width : numeric
    figure_size : tuple
    dpi : int - used only when quality is None (a quality preset sets dpi)
    quality : str or None - 'low', 'medium', 'high', 'ultra'

    Returns
    -------
    str - path to saved video
    """
    print("\n" + "=" * 70)
    print("CREATING 3D POSE ANIMATION")
    print("=" * 70)

    if points_3d.ndim != 3 or points_3d.shape[2] != 3:
        raise ValueError(f"Expected shape (n_frames, n_keypoints, 3), got {points_3d.shape}")

    n_frames = points_3d.shape[0]
    if frames_to_animate is None:
        frames_to_animate = n_frames
    else:
        frames_to_animate = min(frames_to_animate, n_frames)

    quality_presets = {
        "low": {"dpi": 75, "bitrate": 1500},
        "medium": {"dpi": 100, "bitrate": 3000},
        "high": {"dpi": 150, "bitrate": 5000},
        "ultra": {"dpi": 200, "bitrate": 8000},
    }
    if quality in quality_presets:
        dpi = quality_presets[quality]["dpi"]
        bitrate = quality_presets[quality]["bitrate"]
    else:
        bitrate = 3000

    print(f"\nSettings:")
    print(f"  Frames: {frames_to_animate}/{n_frames}  FPS: {fps}  Duration: {frames_to_animate / fps:.2f}s")
    print(f"  View: {view_mode}  Quality: {quality} (DPI: {dpi})")
    if view_mode == "rotating":
        print(f"  Rotation axis: {rotation_axis.upper()}  Speed: {rotation_speed} deg/frame")
    print(f"  Output: {output_path}")

    x_range, y_range, z_range = _compute_bounds(points_3d)
    box_aspect = _box_aspect(x_range, y_range, z_range)

    # Named views follow the anatomical frame (see _ALIGNED_VIEWS)
    view_presets = {
        "front": _ALIGNED_VIEWS["front"],
        "side": _ALIGNED_VIEWS["right"],
        "top": _ALIGNED_VIEWS["top"],
        "diagonal": {"elev": 30, "azim": 45},
        "rotating": {"elev": elevation, "azim": azimuth_start},
        "custom": {"elev": elevation, "azim": azimuth_start},
    }
    initial_view = view_presets.get(view_mode, view_presets["rotating"])

    fig = plt.figure(figsize=figure_size, facecolor="white")
    ax = fig.add_subplot(111, projection="3d", facecolor="white")

    def _setup_axes():
        ax.set_xlim(x_range); ax.set_ylim(y_range); ax.set_zlim(z_range)
        ax.set_box_aspect(box_aspect)  # real-world proportions
        if show_axes:
            ax.set_xlabel("X (mm)", fontsize=10, labelpad=10)
            ax.set_ylabel("Y (mm)", fontsize=10, labelpad=10)
            ax.set_zlabel("Z (mm)", fontsize=10, labelpad=10)
        else:
            _hide_axes_3d(ax)

    def init():
        ax.clear()
        _setup_axes()
        ax.view_init(elev=initial_view["elev"], azim=initial_view["azim"])
        if show_floor:
            _draw_floor(ax, x_range, y_range, z_range)
        return []

    def update(frame_num):
        ax.clear()
        _setup_axes()

        # View angle
        if view_mode == "rotating":
            ra = rotation_axis.lower()
            if ra == "z":
                cur_azim = azimuth_start + frame_num * rotation_speed
                cur_elev = elevation
            elif ra == "x":
                cur_azim = azimuth_start
                cur_elev = elevation + frame_num * rotation_speed
            elif ra == "y":
                cur_azim = azimuth_start + frame_num * rotation_speed
                cur_elev = elevation + frame_num * rotation_speed * 0.5
            elif ra == "both":
                cur_azim = azimuth_start + frame_num * rotation_speed
                cur_elev = elevation + 30 * math.sin(frame_num * rotation_speed * math.pi / 180)
            else:
                cur_azim = azimuth_start + frame_num * rotation_speed
                cur_elev = elevation
            ax.view_init(elev=cur_elev, azim=cur_azim)
        else:
            ax.view_init(elev=initial_view["elev"], azim=initial_view["azim"])

        if show_floor:
            _draw_floor(ax, x_range, y_range, z_range)

        _draw_skeleton_on_ax(ax, points_3d[frame_num],
                             keypoint_size=keypoint_size, line_width=line_width,
                             skeleton=skeleton)

        if show_frame_number or show_timestamp:
            parts = []
            if show_frame_number:
                parts.append(f"Frame: {frame_num}/{frames_to_animate - 1}")
            if show_timestamp:
                parts.append(f"Time: {frame_num / fps:.2f}s")
            ax.text2D(0.05, 0.95, "\n".join(parts), transform=ax.transAxes, fontsize=12,
                      verticalalignment="top",
                      bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        ax.set_title("3D Pose Reconstruction", fontsize=14, fontweight="bold", pad=20)
        return []

    print("\nGenerating animation frames...")
    anim = FuncAnimation(fig, update, init_func=init, frames=frames_to_animate,
                         interval=1000 / fps, blit=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving video to {output_path}...")
    writer = FFMpegWriter(fps=fps, bitrate=bitrate, codec="libx264")

    with tqdm(total=frames_to_animate, desc="Rendering") as pbar:
        def progress_callback(current_frame, total_frames):
            pbar.update(1)
        anim.save(str(output_path), writer=writer, dpi=dpi, progress_callback=progress_callback)

    plt.close(fig)
    file_size_mb = output_path.stat().st_size / 1_000_000
    print(f"\n✓ Animation saved! {output_path} ({file_size_mb:.2f} MB, {frames_to_animate / fps:.2f}s)")
    return str(output_path)


# --- Multi-angle animation (2x2 grid) ---------------------------------------

def animate_3d_pose_multiangle(
    points_3d_aligned,
    output_path,
    fps=30,
    frames_to_animate=None,
    show_floor=False,
    show_axes=False,
    keypoint_size=70,
    line_width=4,
    figure_size=(16, 16),
    dpi=100,
    quality="high",
    skeleton=None,
):
    """
    2x2 multi-angle animation (Front, Right, Top, Left). Data must be pre-aligned.

    Parameters
    ----------
    points_3d_aligned : np.ndarray - (n_frames, n_keypoints, 3), already aligned
    output_path : str
    fps, frames_to_animate, show_floor, show_axes : as animate_3d_pose
    keypoint_size, line_width, figure_size, dpi, quality : as animate_3d_pose

    Returns
    -------
    str - path to saved video
    """
    print("\n" + "=" * 70)
    print("CREATING MULTI-ANGLE 3D POSE ANIMATION")
    print("=" * 70)

    if points_3d_aligned.ndim != 3 or points_3d_aligned.shape[2] != 3:
        raise ValueError(f"Expected shape (n_frames, n_keypoints, 3), got {points_3d_aligned.shape}")

    n_frames = points_3d_aligned.shape[0]
    if frames_to_animate is None:
        frames_to_animate = n_frames
    else:
        frames_to_animate = min(frames_to_animate, n_frames)

    quality_presets = {"low": (75, 1500), "medium": (100, 3000), "high": (150, 5000), "ultra": (200, 8000)}
    dpi, bitrate = quality_presets.get(quality, (dpi, 3000))

    print(f"\n  Frames: {frames_to_animate}/{n_frames}  FPS: {fps}  Duration: {frames_to_animate / fps:.2f}s")
    print(f"  Quality: {quality} (DPI: {dpi})  Output: {output_path}")

    x_range, y_range, z_range = _compute_bounds(points_3d_aligned)
    box_aspect = _box_aspect(x_range, y_range, z_range)

    views = {
        "Front": {**_ALIGNED_VIEWS["front"], "pos": 1},
        "Right": {**_ALIGNED_VIEWS["right"], "pos": 2},
        "Top": {**_ALIGNED_VIEWS["top"], "pos": 3},
        "Left": {**_ALIGNED_VIEWS["left"], "pos": 4},
    }

    fig = plt.figure(figsize=figure_size, facecolor="white")
    ax_map = {}
    for vn, vi in views.items():
        ax_map[vn] = {
            "ax": fig.add_subplot(2, 2, vi["pos"], projection="3d", facecolor="white"),
            "elev": vi["elev"],
            "azim": vi["azim"],
        }

    def _setup_subplot(ax, elev, azim, title):
        ax.set_xlim(x_range); ax.set_ylim(y_range); ax.set_zlim(z_range)
        ax.set_box_aspect(box_aspect)  # real-world proportions, as animate_3d_pose
        if not show_axes:
            ax.set_axis_off(); ax.grid(False)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
        if show_floor:
            _draw_floor(ax, x_range, y_range, z_range)

    def init():
        for vn, ai in ax_map.items():
            ai["ax"].clear()
            _setup_subplot(ai["ax"], ai["elev"], ai["azim"], vn)
        return []

    def update(frame_num):
        pose = points_3d_aligned[frame_num]
        for vn, ai in ax_map.items():
            ax = ai["ax"]; ax.clear()
            _setup_subplot(ax, ai["elev"], ai["azim"], vn)
            _draw_skeleton_on_ax(ax, pose, keypoint_size=keypoint_size,
                                 line_width=line_width, skeleton=skeleton)
        fig.suptitle(f"Frame: {frame_num}/{frames_to_animate - 1}  |  Time: {frame_num / fps:.2f}s",
                     fontsize=16, fontweight="bold", y=0.98)
        return []

    print("\nGenerating animation frames...")
    anim = FuncAnimation(fig, update, init_func=init, frames=frames_to_animate,
                         interval=1000 / fps, blit=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving video to {output_path}...")
    writer = FFMpegWriter(fps=fps, metadata={"artist": "pose3DAnalysis"},
                          bitrate=bitrate, codec="libx264")

    with tqdm(total=frames_to_animate, desc="Rendering") as pbar:
        def progress_callback(current_frame, total_frames):
            pbar.update(1)
        anim.save(str(output_path), writer=writer, dpi=dpi, progress_callback=progress_callback)
    plt.close(fig)

    file_size_mb = output_path.stat().st_size / 1_000_000
    print(f"\n✓ Multi-angle animation saved! {output_path} ({file_size_mb:.2f} MB)")
    return str(output_path)
