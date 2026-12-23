"""Static plots for :mod:`camkit3d.analysis`, and the drawing helpers the
animations and the interactive viewer share.

  plot_reprojection_errors      Reprojection-error timeseries plus histogram.
  visualize_orientation         Two-panel plot to sanity-check the detected
                                orientation.
  plot_aligned_skeleton         Inline static 3D skeleton view (Agg, no Qt).

Importing this module selects matplotlib's Agg backend outside notebooks
(notebooks keep their own backend). The other plotting modules import it
before pyplot, so the choice is made in one place.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import builtins
from pathlib import Path

import numpy as np
import matplotlib
if not hasattr(builtins, "__IPYTHON__"):  # notebooks keep their own backend
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Patch

from ._common import _quiet_nan_warnings, _resolve


def plot_reprojection_errors(
    reprojection_errors,
    mean_reprojection_error=None,
    median_reprojection_error=None,
    good_reconstruction_threshold=None,
    output_path=None,
    figsize=(14, 8),
):
    """
    Plot reprojection errors over time (top) and as a histogram (bottom).

    Parameters
    ----------
    reprojection_errors : np.ndarray
        Shape (n_frames, n_keypoints, n_cameras) or (n_frames, n_keypoints).
    mean_reprojection_error : float, optional
        Overall mean (auto-computed if None).
    median_reprojection_error : float, optional
        Overall median (auto-computed if None).
    good_reconstruction_threshold : float, optional
        Threshold line in pixels (default 5.0).
    output_path : str or Path, optional
        Save figure here.
    figsize : tuple

    Returns
    -------
    matplotlib.figure.Figure
    """
    errors = np.asarray(reprojection_errors, dtype=float)
    axes_to_mean = tuple(range(1, errors.ndim))
    with _quiet_nan_warnings():  # frames with no valid views -> NaN, expected
        mean_errors_per_frame = np.nanmean(errors, axis=axes_to_mean)

    flat_valid = errors[~np.isnan(errors)].ravel()
    if mean_reprojection_error is None:
        mean_reprojection_error = float(np.mean(flat_valid))
    if median_reprojection_error is None:
        median_reprojection_error = float(np.median(flat_valid))
    if good_reconstruction_threshold is None:
        good_reconstruction_threshold = 5.0

    fig, axes = plt.subplots(2, 1, figsize=figsize)

    # --- timeseries ---
    axes[0].plot(mean_errors_per_frame, linewidth=1, alpha=0.7, color="steelblue")
    axes[0].axhline(mean_reprojection_error, color="red", linestyle="--", linewidth=2,
                     label=f"Overall Mean: {mean_reprojection_error:.2f}px")
    axes[0].axhline(good_reconstruction_threshold, color="green", linestyle="--", linewidth=2,
                     label=f"Good Threshold: {good_reconstruction_threshold:.2f}px")
    axes[0].set_ylim([0, min(100, np.nanmax(mean_errors_per_frame) * 1.2)])
    axes[0].set_xlabel("Frame Number", fontsize=12)
    axes[0].set_ylabel("Mean Reprojection Error (pixels)", fontsize=12)
    axes[0].set_title("Reprojection Error Over Time", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # --- histogram ---
    axes[1].hist(flat_valid, bins=50, alpha=0.7, edgecolor="black", color="steelblue")
    axes[1].axvline(mean_reprojection_error, color="red", linestyle="--", linewidth=2,
                     label=f"Mean: {mean_reprojection_error:.2f}px")
    axes[1].axvline(median_reprojection_error, color="blue", linestyle="--", linewidth=2,
                     label=f"Median: {median_reprojection_error:.2f}px")
    axes[1].set_xlabel("Reprojection Error (pixels)", fontsize=12)
    axes[1].set_ylabel("Count", fontsize=12)
    axes[1].set_title("Reprojection Error Distribution", fontsize=14, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"✓ Reprojection error plot saved to: {output_path}")
    return fig


# --- Plotting helpers -------------------------------------------------------

# Named camera views for data already in the standard anatomical frame
# (X right, Y forward, Z up). One source of truth for every animation and
# viewer below, so "front" means the same thing everywhere.
_ALIGNED_VIEWS = {
    "front":    {"elev": 0,  "azim": 90},   # camera at +Y, facing the person
    "right":    {"elev": 0,  "azim": 0},    # camera at +X, the person's right
    "back":     {"elev": 0,  "azim": -90},
    "left":     {"elev": 0,  "azim": 180},
    "top":      {"elev": 90, "azim": 0},
    "diagonal": {"elev": 25, "azim": 45},
}


def _hide_axes_3d(ax):
    """Hide all axis furniture on a 3D axes (shared helper)."""
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.xaxis.line.set_color((1, 1, 1, 0))
    ax.yaxis.line.set_color((1, 1, 1, 0))
    ax.zaxis.line.set_color((1, 1, 1, 0))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a._axinfo["tick"]["color"] = (1, 1, 1, 0)
        a._axinfo["axisline"]["color"] = (1, 1, 1, 0)
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("none")
    ax.yaxis.pane.set_edgecolor("none")
    ax.zaxis.pane.set_edgecolor("none")
    ax.tick_params(axis="both", which="both", colors="white", length=0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.grid(False)


def _draw_skeleton_on_ax(ax, pose, keypoint_size=50, line_width=2.5, skeleton=None):
    """Draw skeleton connections + keypoints onto a 3D axes.

    `pose` is the (n_keypoints, 3) array of points for one frame; `skeleton`
    is the topology (defaults to the module skeleton).
    """
    skel = _resolve(skeleton)
    for c in skel.connections:
        sp, ep = pose[c.start], pose[c.end]
        if not (np.any(np.isnan(sp)) or np.any(np.isnan(ep))):
            color = skel.groups[c.group].color if c.group in skel.groups else "#888888"
            ax.plot3D([sp[0], ep[0]], [sp[1], ep[1]], [sp[2], ep[2]],
                      color=color, linewidth=line_width, alpha=0.8)
    vmask = ~np.isnan(pose).any(axis=1)
    if vmask.any():
        vp = pose[vmask]
        ax.scatter(vp[:, 0], vp[:, 1], vp[:, 2], c="#2C3E50", s=keypoint_size,
                   alpha=0.9, edgecolors="white", linewidths=1, depthshade=True)


def _draw_floor(ax, x_range, y_range, z_range):
    """Draw a semi-transparent floor grid at the bottom of z_range."""
    xx, yy = np.meshgrid(np.linspace(x_range[0], x_range[1], 10),
                          np.linspace(y_range[0], y_range[1], 10))
    ax.plot_surface(xx, yy, np.ones_like(xx) * z_range[0],
                    alpha=0.1, color="gray", linewidth=0, antialiased=True)


def _valid_points(points_3d):
    """All non-NaN points as an (N, 3) array (rows with any NaN dropped)."""
    pts = np.asarray(points_3d, dtype=float).reshape(-1, 3)
    return pts[~np.isnan(pts).any(axis=1)]


def _compute_bounds(points_3d, padding=200):
    """Compute 1st/99th percentile bounds + padding from (possibly NaN) data."""
    vp = _valid_points(points_3d)
    lo = np.percentile(vp, 1, axis=0) - padding
    hi = np.percentile(vp, 99, axis=0) + padding
    return [lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]]


def _box_aspect(x_range, y_range, z_range):
    """Box aspect matching real-world proportions (falls back to a cube)."""
    ranges = np.array([x_range[1] - x_range[0],
                       y_range[1] - y_range[0],
                       z_range[1] - z_range[0]])
    return ranges if ranges.min() > 0 else [1, 1, 1]


# --- Orientation diagnostic -------------------------------------------------

def visualize_orientation(points_3d, orientation, camera_angles, output_path=None,
                          frame_idx=None, skeleton=None):
    """
    Two-panel plot: LEFT = diagonal with orientation arrows, RIGHT = front view.

    Both panels use the detected orientation (camera_angles from
    get_optimal_camera_angles), so a correct detection shows an upright
    person; a wrong one shows a tilted or sideways skeleton.

    Returns matplotlib.figure.Figure
    """
    skel = _resolve(skeleton)
    if frame_idx is None:
        frame_idx = points_3d.shape[0] // 2
    frame = points_3d[frame_idx]

    # Body centre (mean of hip-midpoint and shoulder-midpoint), with fallback
    body_center = None
    if skel.has_anchors("left_hip", "right_hip", "left_shoulder", "right_shoulder"):
        l_hip, r_hip = frame[skel.anchor("left_hip")], frame[skel.anchor("right_hip")]
        l_sh, r_sh = frame[skel.anchor("left_shoulder")], frame[skel.anchor("right_shoulder")]
        if not np.any(np.isnan([l_hip, r_hip, l_sh, r_sh])):
            body_center = ((l_hip + r_hip) / 2 + (l_sh + r_sh) / 2) / 2
    if body_center is None:
        valid_pts = frame[~np.isnan(frame).any(axis=1)]
        body_center = np.mean(valid_pts, axis=0)

    up_vec = orientation["up_vector"]
    forward_vec = orientation["forward_vector"]
    right_vec = orientation["right_vector"]
    scale = 500  # mm

    # Equal-axis limits
    valid_all = _valid_points(points_3d)
    mins, maxs = valid_all.min(axis=0), valid_all.max(axis=0)
    max_range = (maxs - mins).max() / 2.0
    mid_x, mid_y, mid_z = (maxs + mins) * 0.5

    # Simplified skeleton connections for this diagnostic plot: drop the
    # dense face mesh, keep torso + limbs.
    connections = [(c.start, c.end) for c in skel.connections if c.group != "face"]
    valid_mask = ~np.isnan(frame).any(axis=1)
    valid_pts = frame[valid_mask]

    fig = plt.figure(figsize=(18, 8))

    def _draw_skel(ax):
        if len(valid_pts) > 0:
            ax.scatter(valid_pts[:, 0], valid_pts[:, 1], valid_pts[:, 2],
                       c="lightgray", s=30, alpha=0.6)
        for si, ei in connections:
            s, e = frame[si], frame[ei]
            if not (np.any(np.isnan(s)) or np.any(np.isnan(e))):
                ax.plot3D([s[0], e[0]], [s[1], e[1]], [s[2], e[2]],
                          "gray", linewidth=1, alpha=0.4)
        ax.scatter(*body_center, c="black", s=200, marker="o",
                   edgecolors="white", linewidths=2, zorder=10)

    def _draw_arrows(ax, show_opposites=True):
        for vec, label, col in [
            (up_vec, "UP", "green"), (forward_vec, "FORWARD", "red"), (right_vec, "RIGHT", "blue"),
        ]:
            ax.quiver(*body_center, *vec, length=scale, color=col,
                      arrow_length_ratio=0.15, linewidth=4, alpha=0.9)
            ax.text(*(body_center + vec * scale * 1.1), label,
                    fontsize=16, fontweight="bold", color=col)
            if show_opposites:
                opp_label = {"UP": "DOWN", "FORWARD": "BACK", "RIGHT": "LEFT"}[label]
                opp_col = {"UP": "lightgreen", "FORWARD": "pink", "RIGHT": "lightblue"}[label]
                ax.quiver(*body_center, *(-vec), length=scale * 0.7, color=opp_col,
                          arrow_length_ratio=0.15, linewidth=2, alpha=0.6)
                ax.text(*(body_center - vec * scale * 0.8), opp_label,
                        fontsize=12, color=opp_col, alpha=0.7)

    def _set_lims(ax):
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xlabel("X (mm)", fontsize=10)
        ax.set_ylabel("Y (mm)", fontsize=10)
        ax.set_zlabel("Z (mm)", fontsize=10)
        ax.grid(True, alpha=0.3)

    def _view(ax, name):
        v = camera_angles[name]
        ax.view_init(elev=v["elevation"], azim=v["azimuth"], roll=v.get("roll", 0.0))
        return v

    # LEFT panel - diagonal
    ax1 = fig.add_subplot(121, projection="3d")
    _draw_skel(ax1); _draw_arrows(ax1, show_opposites=True); _set_lims(ax1)
    _view(ax1, "diagonal")
    ax1.set_title("3D View: Detected Orientation\n(Diagonal Perspective)",
                  fontsize=14, fontweight="bold", pad=20)

    # RIGHT panel - front
    ax2 = fig.add_subplot(122, projection="3d")
    _draw_skel(ax2); _draw_arrows(ax2, show_opposites=False); _set_lims(ax2)
    v = _view(ax2, "front")
    ax2.set_title(f"FRONT View\nElevation: {v['elevation']:.1f}°, Azimuth: {v['azimuth']:.1f}°, "
                  f"Roll: {v.get('roll', 0.0):.1f}°",
                  fontsize=14, fontweight="bold", pad=20)

    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"\n✓ Orientation visualization saved to: {output_path}")
    return fig


# --- Static skeleton --------------------------------------------------------

def plot_aligned_skeleton(
    points_3d_aligned,
    frame_idx=None,
    output_path=None,
    figsize=(16, 12),
    elev=0,
    azim=90,
    title_suffix="",
    skeleton=None,
):
    """
    Static 3D skeleton plot - works inline (Agg backend) or in Jupyter.

    Parameters
    ----------
    points_3d_aligned : np.ndarray - (n_frames, n_keypoints, 3), already aligned
    frame_idx : int, optional - default: the frame nearest the middle with the
        most valid keypoints (the middle frame itself may be a NaN gap, and
        some landmarks, such as the legs, may be missing throughout)
    output_path : str or Path, optional
    elev, azim : float - viewing angles (default: front view)
    title_suffix : str

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_valid = (~np.isnan(points_3d_aligned).any(axis=2)).sum(axis=1)
    if not n_valid.any():
        raise ValueError("No valid keypoints in any frame")
    middle = points_3d_aligned.shape[0] // 2
    if frame_idx is None:
        best = np.flatnonzero(n_valid == n_valid.max())
        frame_idx = int(best[np.argmin(np.abs(best - middle))])
    frame = points_3d_aligned[frame_idx]
    skel = _resolve(skeleton)

    valid_mask = ~np.isnan(frame).any(axis=1)
    valid_pts = frame[valid_mask]
    if len(valid_pts) == 0:
        usable = np.flatnonzero(n_valid > 0)
        nearest = int(usable[np.argmin(np.abs(usable - frame_idx))])
        raise ValueError(f"No valid keypoints in frame {frame_idx}; "
                         f"the nearest frame with any is {nearest}")

    mins = valid_pts.min(axis=0)
    maxs = valid_pts.max(axis=0)
    ranges = maxs - mins
    pad = 0.2

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    # Skeleton
    drawn_groups = set()
    for c in skel.connections:
        sp, ep = frame[c.start], frame[c.end]
        if not (np.any(np.isnan(sp)) or np.any(np.isnan(ep))):
            color = skel.groups[c.group].color if c.group in skel.groups else "#888888"
            ax.plot3D([sp[0], ep[0]], [sp[1], ep[1]], [sp[2], ep[2]],
                      color=color, linewidth=3, alpha=0.8)
            drawn_groups.add(c.group)

    # Keypoints
    ax.scatter(valid_pts[:, 0], valid_pts[:, 1], valid_pts[:, 2],
               c="#2C3E50", s=100, alpha=0.9, edgecolors="white",
               linewidths=2, depthshade=True)

    # Body-centre axes
    center = None
    if skel.has_anchors("left_hip", "right_hip", "left_shoulder", "right_shoulder"):
        mid_hip = (frame[skel.anchor("left_hip")] + frame[skel.anchor("right_hip")]) / 2
        mid_sh = (frame[skel.anchor("left_shoulder")] + frame[skel.anchor("right_shoulder")]) / 2
        if not np.any(np.isnan([mid_hip, mid_sh])):
            center = (mid_hip + mid_sh) / 2
    if center is None:
        center = np.nanmean(valid_pts, axis=0)

    axis_len = max(ranges) * 0.5
    for vec, label, colour in [
        ([1, 0, 0], "RIGHT (+X)", "red"),
        ([0, 1, 0], "FORWARD (+Y)", "green"),
        ([0, 0, 1], "UP (+Z)", "blue"),
    ]:
        ax.quiver(center[0], center[1], center[2],
                  vec[0] * axis_len, vec[1] * axis_len, vec[2] * axis_len,
                  color=colour, linewidth=4, arrow_length_ratio=0.15, alpha=0.9)
        ax.text(center[0] + vec[0] * axis_len * 1.25,
                center[1] + vec[1] * axis_len * 1.25,
                center[2] + vec[2] * axis_len * 1.25,
                label, fontsize=12, color=colour, fontweight="bold",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

    ax.set_xlabel("X (mm) - Medial/Lateral", fontsize=11, fontweight="bold")
    ax.set_ylabel("Y (mm) - Anterior/Posterior", fontsize=11, fontweight="bold")
    ax.set_zlabel("Z (mm) - Superior/Inferior", fontsize=11, fontweight="bold")
    ax.set_title(f"Aligned 3D Pose  (frame {frame_idx})  elev={elev} azim={azim}{title_suffix}",
                 fontsize=13, fontweight="bold", pad=18)
    ax.set_xlim([mins[0] - ranges[0] * pad, maxs[0] + ranges[0] * pad])
    ax.set_ylim([mins[1] - ranges[1] * pad, maxs[1] + ranges[1] * pad])
    ax.set_zlim([mins[2] - ranges[2] * pad, maxs[2] + ranges[2] * pad])
    ax.set_box_aspect(ranges if ranges.min() > 0 else [1, 1, 1])
    ax.view_init(elev=elev, azim=azim)
    ax.grid(True, alpha=0.3)

    # Legend: only the groups drawn in this frame (e.g. no legs if they are missing)
    legend_elements = [
        Patch(facecolor=g.color, label=name.replace("_", " ").title())
        for name, g in skel.groups.items() if name in drawn_groups
    ]
    if legend_elements:
        ax.legend(handles=legend_elements, loc="upper left", fontsize=9)
    plt.tight_layout()

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"✓ Skeleton plot saved to: {output_path}")
    return fig
