"""Interactive matplotlib viewer for :mod:`camkit3d.analysis`.

  interactive_pose_viewer       Interactive viewer with play/pause and
                                timeline scrubbing. Switches to an
                                interactive backend (Tk or Qt) if needed.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import numpy as np

# plotting first: it chooses the matplotlib backend before pyplot loads
from .plotting import _ALIGNED_VIEWS, _box_aspect, _compute_bounds
from ._common import _resolve


# --- Interactive viewer -----------------------------------------------------

def interactive_pose_viewer(
    points_3d,
    fps=30,
    keypoint_size=50,
    line_width=2.5,
    figure_size=(14, 10),
    initial_view="front",
    show_floor=True,
    window_title="3D Pose Viewer",
    skeleton=None,
):
    """
    Interactive 3D pose viewer with play/pause, timeline scrubbing, and
    free mouse-drag rotation.

    Requires a GUI backend (TkAgg or Qt5Agg). In a script, call this
    *without* setting matplotlib.use('Agg') beforehand, so it picks the
    right backend automatically.  In Jupyter, run  %matplotlib tk  or
    %matplotlib qt  before calling.

    Controls
    --------
    - Play / Pause button (or press SPACE)
    - Timeline slider   : drag to scrub to any frame
    - Left / Right keys : step one frame
    - Mouse drag        : rotate the 3D view freely
    - Scroll wheel      : zoom in / out
    - Press 1-5         : snap to preset views
        1 = Front, 2 = Right, 3 = Back, 4 = Top, 5 = Diagonal

    Parameters
    ----------
    points_3d : np.ndarray
        (n_frames, n_keypoints, 3), can be raw or pre-aligned (preset views
        assume aligned). NaNs handled.
    fps : int
        Playback frame rate (default 30).
    keypoint_size : int
        Marker size for joints.
    line_width : float
        Skeleton bone thickness.
    figure_size : tuple
        Figure size in inches.
    initial_view : str
        Starting camera angle: 'front', 'right', 'back', 'top', 'diagonal'.
    show_floor : bool
        Draw a translucent ground plane.
    window_title : str
        Window title bar text.
    """
    import matplotlib
    # Try to get an interactive backend
    _backend = matplotlib.get_backend().lower()
    if "agg" == _backend or "agg" in _backend and "tk" not in _backend and "qt" not in _backend:
        # Pure Agg: try switching
        for candidate in ("TkAgg", "Qt5Agg", "QtAgg"):
            try:
                matplotlib.use(candidate, force=True)
                break
            except Exception:
                continue
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button
    from mpl_toolkits.mplot3d import Axes3D  # noqa

    # ------------------------------------------------------------------
    # Skeleton definition (from the skeleton descriptor)
    # ------------------------------------------------------------------
    skel = _resolve(skeleton)
    CONNECTIONS = [(c.start, c.end) for c in skel.connections]
    _edge_color = {
        (c.start, c.end): (skel.groups[c.group].color
                           if c.group in skel.groups else "#888888")
        for c in skel.connections
    }

    def _conn_color(s, e):
        return _edge_color.get((s, e), _edge_color.get((e, s), "#888888"))

    # ------------------------------------------------------------------
    # Data setup
    # ------------------------------------------------------------------
    data = np.asarray(points_3d, dtype=np.float64)
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(f"Expected (n_frames, n_keypoints, 3), got {data.shape}")

    n_frames = data.shape[0]
    duration = n_frames / fps

    # Bounds (1st-99th percentile + padding)
    x_range, y_range, z_range = _compute_bounds(data, padding=200)
    box_aspect = _box_aspect(x_range, y_range, z_range)

    # Preset views
    VIEW_PRESETS = {k: _ALIGNED_VIEWS[k] for k in ("front", "right", "back", "top", "diagonal")}
    init_view = VIEW_PRESETS.get(initial_view, VIEW_PRESETS["front"])

    # ------------------------------------------------------------------
    # Build figure layout
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=figure_size, facecolor="white")
    fig.canvas.manager.set_window_title(window_title)

    # Main 3D axes, leave room at bottom for controls
    ax = fig.add_axes([0.05, 0.15, 0.90, 0.80], projection="3d", facecolor="white")

    # Slider axes
    ax_slider = fig.add_axes([0.15, 0.045, 0.55, 0.03], facecolor="#e8e8e8")
    slider = Slider(
        ax_slider, "Time", 0, max(n_frames - 1, 1),
        valinit=0, valstep=1, valfmt="%d",
        color="#45B7D1",
    )

    # Play/Pause button
    ax_btn = fig.add_axes([0.76, 0.035, 0.08, 0.045])
    btn_play = Button(ax_btn, "▶  Play", color="#4ECDC4", hovercolor="#96CEB4")

    # Frame/time readout (text axes)
    ax_info = fig.add_axes([0.86, 0.035, 0.12, 0.045])
    ax_info.set_axis_off()
    info_text = ax_info.text(
        0.5, 0.5, "", transform=ax_info.transAxes,
        ha="center", va="center", fontsize=11,
        fontfamily="monospace", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"),
    )

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    state = {"playing": False, "frame": 0, "timer": None}

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def draw_frame(frame_idx):
        """Redraw the skeleton for a given frame, preserving the camera angle."""
        frame_idx = min(int(frame_idx), n_frames - 1)
        # Remember current view
        elev = ax.elev
        azim = ax.azim

        ax.clear()

        pose = data[frame_idx]

        # Skeleton bones
        for s_idx, e_idx in CONNECTIONS:
            sp, ep = pose[s_idx], pose[e_idx]
            if not (np.any(np.isnan(sp)) or np.any(np.isnan(ep))):
                ax.plot3D(
                    [sp[0], ep[0]], [sp[1], ep[1]], [sp[2], ep[2]],
                    color=_conn_color(s_idx, e_idx),
                    linewidth=line_width, alpha=0.85,
                )

        # Keypoints
        vmask = ~np.isnan(pose).any(axis=1)
        if vmask.any():
            vp = pose[vmask]
            ax.scatter(
                vp[:, 0], vp[:, 1], vp[:, 2],
                c="#2C3E50", s=keypoint_size, alpha=0.9,
                edgecolors="white", linewidths=1.2, depthshade=True,
            )

        # Floor
        if show_floor:
            xx, yy = np.meshgrid(
                np.linspace(x_range[0], x_range[1], 8),
                np.linspace(y_range[0], y_range[1], 8),
            )
            ax.plot_surface(
                xx, yy, np.ones_like(xx) * z_range[0],
                alpha=0.08, color="gray", linewidth=0, antialiased=True,
            )

        # Axis setup
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_zlim(z_range)

        # Make the 3D box match the real-world proportions
        ax.set_box_aspect(box_aspect)

        ax.set_xlabel("X (mm)", fontsize=9, labelpad=8)
        ax.set_ylabel("Y (mm)", fontsize=9, labelpad=8)
        ax.set_zlabel("Z (mm)", fontsize=9, labelpad=8)
        ax.view_init(elev=elev, azim=azim)
        ax.grid(True, alpha=0.25)

        # Title
        t_sec = frame_idx / fps
        ax.set_title(
            f"Frame {frame_idx}/{n_frames - 1}   •   {t_sec:.2f} s / {duration:.2f} s",
            fontsize=13, fontweight="bold", pad=14,
        )

        # Info readout
        info_text.set_text(f"F {frame_idx:>5d}\n{t_sec:>6.2f}s")

        fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def on_slider_change(val):
        frame_idx = int(val)
        state["frame"] = frame_idx
        draw_frame(frame_idx)

    def advance_frame():
        """Timer callback: advance one frame."""
        if not state["playing"]:
            return
        nxt = state["frame"] + 1
        if nxt >= n_frames:
            nxt = 0  # loop
        state["frame"] = nxt
        slider.set_val(nxt)  # triggers on_slider_change → draw_frame

        # Re-schedule
        interval_ms = 1000.0 / fps
        state["timer"] = fig.canvas.new_timer(interval=interval_ms)
        state["timer"].add_callback(advance_frame)
        state["timer"].single_shot = True
        state["timer"].start()

    def on_play_pause(event):
        if state["playing"]:
            # Pause
            state["playing"] = False
            if state["timer"] is not None:
                state["timer"].stop()
                state["timer"] = None
            btn_play.label.set_text("▶  Play")
            btn_play.color = "#4ECDC4"
        else:
            # Play
            state["playing"] = True
            btn_play.label.set_text("❚❚ Pause")
            btn_play.color = "#FF6B6B"
            advance_frame()
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == " ":
            on_play_pause(event)
        elif event.key == "1":
            ax.view_init(**VIEW_PRESETS["front"]); fig.canvas.draw_idle()
        elif event.key == "2":
            ax.view_init(**VIEW_PRESETS["right"]); fig.canvas.draw_idle()
        elif event.key == "3":
            ax.view_init(**VIEW_PRESETS["back"]); fig.canvas.draw_idle()
        elif event.key == "4":
            ax.view_init(**VIEW_PRESETS["top"]); fig.canvas.draw_idle()
        elif event.key == "5":
            ax.view_init(**VIEW_PRESETS["diagonal"]); fig.canvas.draw_idle()
        elif event.key == "left":
            nxt = max(0, state["frame"] - 1)
            state["frame"] = nxt
            slider.set_val(nxt)
        elif event.key == "right":
            nxt = min(n_frames - 1, state["frame"] + 1)
            state["frame"] = nxt
            slider.set_val(nxt)

    # Connect callbacks
    slider.on_changed(on_slider_change)
    btn_play.on_clicked(on_play_pause)
    fig.canvas.mpl_connect("key_press_event", on_key)

    # ------------------------------------------------------------------
    # Initial draw & show
    # ------------------------------------------------------------------
    ax.view_init(**init_view)
    draw_frame(0)
    plt.show()
