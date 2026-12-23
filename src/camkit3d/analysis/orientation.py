"""Body orientation and alignment for :mod:`camkit3d.analysis`.

Detects the up, forward and right axes from the pose itself, rotates data into
the standard anatomical frame (X right, Y forward, Z up), and works out
viewing angles for each named view. Uses numpy only, so pipelines can align
data without importing matplotlib.

  detect_person_orientation     Auto-detect the up, forward, and right axes.
  align_pose_to_standard_frame  Rotate the data into the anatomical frame.
  get_optimal_camera_angles     Viewing angles (elevation, azimuth, roll) for
                                each named view, for any body orientation.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import numpy as np

from ._common import _resolve


def _view_angles(view_dir, screen_up):
    """Matplotlib (elev, azim, roll) for a camera placed along `view_dir`.

    `view_dir` points from the person toward the camera; `screen_up` is the
    world direction that should appear vertical on screen. Works for any
    orientation, so raw (un-aligned) data whose up-axis is not +Z still gets
    an upright front view. Requires matplotlib >= 3.6 for `roll`.
    """
    d = np.asarray(view_dir, dtype=float)
    d /= np.linalg.norm(d)
    elev = np.degrees(np.arcsin(np.clip(d[2], -1.0, 1.0)))
    azim = np.degrees(np.arctan2(d[1], d[0]))

    # What matplotlib shows as "up" at roll=0: world +Z projected onto the
    # image plane (or, when looking straight along Z, the -azimuth direction).
    if abs(d[2]) > 0.999:
        a = np.radians(azim)
        up0 = -np.sign(d[2]) * np.array([np.cos(a), np.sin(a), 0.0])
    else:
        up0 = np.array([0.0, 0.0, 1.0]) - d * d[2]
        up0 /= np.linalg.norm(up0)

    # Signed angle (about the view axis) from that default up to the wanted up
    u = np.asarray(screen_up, dtype=float)
    u = u - d * (u @ d)
    u /= np.linalg.norm(u)
    roll = np.degrees(np.arctan2(np.cross(up0, u) @ d, up0 @ u))
    return float(elev), float(azim), float(-roll)  # matplotlib roll is clockwise-positive


def get_optimal_camera_angles(orientation_info):
    """
    Get optimal camera angles based on detected orientation.

    Each view places the camera on the named side of the person, with the
    person's up-axis vertical on screen (for "top", their forward direction
    points up the screen). This holds for any orientation, including raw
    CamKit3D world coordinates where up is not +Z.

    Parameters
    ----------
    orientation_info : dict
        Output of detect_person_orientation().

    Returns
    -------
    dict of views ("front", "back", "left_side", "right_side", "top",
    "diagonal"), each with elevation, azimuth, roll, description. Use as
    ax.view_init(elev=v["elevation"], azim=v["azimuth"], roll=v["roll"]).
    """
    fwd = np.asarray(orientation_info["forward_vector"], dtype=float)
    up = np.asarray(orientation_info["up_vector"], dtype=float)
    right = np.asarray(orientation_info["right_vector"], dtype=float)

    # Diagonal: 45 deg between front and right, 30 deg above the shoulders
    diag = (np.cos(np.radians(30)) * (fwd + right) / np.sqrt(2)
            + np.sin(np.radians(30)) * up)

    # (camera direction, screen-up direction, description) for each view
    views = {
        "front": (fwd, up, "Looking at person from front"),
        "back": (-fwd, up, "Looking at person from back"),
        "left_side": (-right, up, "Looking at person from their left side"),
        "right_side": (right, up, "Looking at person from their right side"),
        "top": (up, fwd, "Looking down at person from above (forward = screen up)"),
        "diagonal": (diag, up, "Diagonal view from front-right, 30 deg above"),
    }

    out = {}
    for name, (view_dir, screen_up, desc) in views.items():
        elev, azim, roll = _view_angles(view_dir, screen_up)
        out[name] = {"elevation": elev, "azimuth": azim, "roll": roll,
                     "description": desc}
    return out


# The shoulders -> ears direction leans forward of the trunk's up axis, as the
# head sits in front of the shoulders. When the hips are missing, "up" is that
# direction rotated back by this angle about the shoulder line.
EAR_UP_CORRECTION_DEG = 30.0

def detect_person_orientation(points_3d, frame_range=None, skeleton=None,
                              min_valid_frames=10):
    """
    Detect which way is "up" and which direction the person is facing.

    Up is the hips -> shoulders (trunk) axis, so for a leaning or seated
    person it follows the trunk rather than gravity. If too few frames have
    both hips (e.g. the lower body was removed or filtered out), up falls back
    to the shoulders -> ears direction, rotated back about the shoulder line by
    ``EAR_UP_CORRECTION_DEG`` because the head sits forward of the shoulders.
    That fallback is an estimate: expect a few degrees of error, more for an
    unusual head posture. ``up_method`` in the result says which was used.

    Parameters
    ----------
    points_3d : np.ndarray - (n_frames, n_keypoints, 3)
    frame_range : tuple, optional - (start, end) slice. Default: middle half.
    skeleton : str or PoseDefinition, optional
        Skeleton providing the anatomy anchors (nose, shoulders, ankles, and
        hips and/or ears for up). Defaults to the module skeleton. Raises if
        the skeleton lacks the required anchors.
    min_valid_frames : int
        Minimum number of sampled frames with both hips + both shoulders
        (for up; else nose + both ears + both shoulders for the fallback) and
        nose + both shoulders (for forward). Raises ValueError below this
        rather than silently falling back to a default axis.

    Returns
    -------
    dict with keys: up_vector, forward_vector, right_vector,
         rotation_matrix, ground_plane_z, up_axis, forward_axis,
         n_frames_used, up_method ("hips_to_shoulders" or "shoulders_to_ears")

    `rotation_matrix` has the body axes as columns (body -> world); the
    matrix returned by align_pose_to_standard_frame is its transpose.
    `ground_plane_z` is NaN when no ankle data is available (e.g. seated).
    """
    skel = _resolve(skeleton)
    required = ("nose", "left_shoulder", "right_shoulder",
                "left_ankle", "right_ankle")
    has_hips = skel.has_anchors("left_hip", "right_hip")
    has_ears = skel.has_anchors("left_ear", "right_ear")
    if not skel.has_anchors(*required) or not (has_hips or has_ears):
        missing = [r for r in required if r not in skel.anatomy]
        if not (has_hips or has_ears):
            missing.append("left_hip/right_hip or left_ear/right_ear")
        raise KeyError(
            f"detect_person_orientation requires anatomy anchors {missing} "
            f"which skeleton '{skel.skeleton_id}' does not define."
        )
    NOSE = skel.anchor("nose")
    L_SH, R_SH = skel.anchor("left_shoulder"), skel.anchor("right_shoulder")
    L_ANK, R_ANK = skel.anchor("left_ankle"), skel.anchor("right_ankle")

    if frame_range is None:
        n = points_3d.shape[0]
        start, end = n // 4, 3 * n // 4
    else:
        start, end = frame_range
    sample = points_3d[start:end]

    print("\n" + "=" * 70)
    print("DETECTING PERSON ORIENTATION")
    print("=" * 70)

    # --- UP (hips -> shoulders) ---
    up_vecs = []
    if has_hips:
        L_HIP, R_HIP = skel.anchor("left_hip"), skel.anchor("right_hip")
        for f in sample:
            pts = [f[L_HIP], f[R_HIP], f[L_SH], f[R_SH]]
            if any(np.any(np.isnan(p)) for p in pts):
                continue
            mid_hip = (f[L_HIP] + f[R_HIP]) / 2
            mid_sh = (f[L_SH] + f[R_SH]) / 2
            v = mid_sh - mid_hip
            n_ = np.linalg.norm(v)
            if n_ > 0:
                up_vecs.append(v / n_)
    n_hip_frames = len(up_vecs)
    up_method = "hips_to_shoulders"

    # --- UP fallback (shoulders -> ears, rotated back) ---
    # The shoulders -> ears direction, made perpendicular to the shoulder
    # line, leans forward of the trunk axis by about EAR_UP_CORRECTION_DEG.
    # Rotate it back by that angle within the plane it shares with forward.
    if n_hip_frames < min_valid_frames and has_ears:
        L_EAR, R_EAR = skel.anchor("left_ear"), skel.anchor("right_ear")
        theta = np.radians(EAR_UP_CORRECTION_DEG)
        up_vecs = []
        for f in sample:
            pts = [f[L_EAR], f[R_EAR], f[L_SH], f[R_SH], f[NOSE]]
            if any(np.any(np.isnan(p)) for p in pts):
                continue
            sh_vec = f[L_SH] - f[R_SH]
            sh_len = np.linalg.norm(sh_vec)
            if sh_len == 0:
                continue
            sh_u = sh_vec / sh_len
            mid_sh = (f[L_SH] + f[R_SH]) / 2
            ear_dir = (f[L_EAR] + f[R_EAR]) / 2 - mid_sh
            ear_dir -= np.dot(ear_dir, sh_u) * sh_u
            n_ = np.linalg.norm(ear_dir)
            if n_ == 0:
                continue
            ear_dir /= n_
            fwd = np.cross(sh_u, ear_dir)              # forward, perpendicular to ear_dir
            if np.dot(fwd, f[NOSE] - mid_sh) < 0:
                fwd = -fwd
            up_vecs.append(np.cos(theta) * ear_dir - np.sin(theta) * fwd)
        up_method = "shoulders_to_ears"

    # Too few usable frames: tell the user about the failure.
    if len(up_vecs) < min_valid_frames:
        fallback = (f"; {len(up_vecs)} have the nose, both ears and both shoulders "
                    f"for the fallback" if has_ears else "")
        raise ValueError(
            f"Only {n_hip_frames} of {len(sample)} sampled frames "
            f"({start}-{end}) have both hips and both shoulders{fallback} "
            f"(need {min_valid_frames}). Try frame_range=(0, n_frames), "
            f"run interpolate_nans first, loosen the reprojection NaN filter, "
            f"or pass an orientation dict explicitly."
        )
    up_vector = np.mean(up_vecs, axis=0)
    up_vector /= np.linalg.norm(up_vector)
    if up_method == "shoulders_to_ears":
        print(f"\n⚠ Only {n_hip_frames} sampled frames have both hips and both shoulders: "
              f"estimating UP from shoulders -> ears, rotated back "
              f"{EAR_UP_CORRECTION_DEG:g} deg (approximate)")
    print(f"\n✓ UP direction detected: [{up_vector[0]:.3f}, {up_vector[1]:.3f}, {up_vector[2]:.3f}]"
          f"  ({len(up_vecs)} frames, {up_method.replace('_', ' ')})")
    print(f"  Dominant axis: {'X' if abs(up_vector[0]) > 0.7 else 'Y' if abs(up_vector[1]) > 0.7 else 'Z'}")

    # --- FORWARD (cross of shoulder line x up, toward nose) ---
    fwd_vecs = []
    for f in sample:
        pts = [f[L_SH], f[R_SH], f[NOSE]]
        if any(np.any(np.isnan(p)) for p in pts):
            continue
        sh_vec = f[L_SH] - f[R_SH]
        mid_sh = (f[L_SH] + f[R_SH]) / 2
        nose_dir = f[NOSE] - mid_sh
        fwd = np.cross(sh_vec, up_vector)
        if np.dot(fwd, nose_dir) < 0:
            fwd = -fwd
        n_ = np.linalg.norm(fwd)
        if n_ > 0:
            fwd_vecs.append(fwd / n_)

    if len(fwd_vecs) < min_valid_frames:
        raise ValueError(
            f"Only {len(fwd_vecs)} of {len(sample)} sampled frames have the nose "
            f"and both shoulders (need {min_valid_frames}); cannot detect forward."
        )
    forward_vector = np.mean(fwd_vecs, axis=0)
    forward_vector /= np.linalg.norm(forward_vector)
    print(f"✓ FORWARD direction detected: [{forward_vector[0]:.3f}, {forward_vector[1]:.3f}, {forward_vector[2]:.3f}]"
          f"  ({len(fwd_vecs)} frames)")

    # --- RIGHT ---
    right_vector = np.cross(forward_vector, up_vector)
    right_vector /= np.linalg.norm(right_vector)
    print(f"✓ RIGHT direction detected: [{right_vector[0]:.3f}, {right_vector[1]:.3f}, {right_vector[2]:.3f}]")

    # --- Ground plane ---
    ankle_h = []
    for f in sample:
        for idx in [L_ANK, R_ANK]:
            if not np.any(np.isnan(f[idx])):
                ankle_h.append(np.dot(f[idx], up_vector))
    if ankle_h:
        ground_z = float(np.percentile(ankle_h, 5))
        print(f"✓ Ground plane detected at: {ground_z:.2f} mm along up-axis")
    else:
        ground_z = float("nan")
        print("⚠ No ankle data (e.g. seated / legs out of view): ground plane unknown (NaN)")

    rotation_matrix = np.column_stack([right_vector, forward_vector, up_vector])
    print(f"\n✓ Orientation detection complete!")

    return {
        "up_vector": up_vector,
        "forward_vector": forward_vector,
        "right_vector": right_vector,
        "rotation_matrix": rotation_matrix,
        "ground_plane_z": ground_z,
        "up_axis": int(np.argmax(np.abs(up_vector))),
        "forward_axis": int(np.argmax(np.abs(forward_vector))),
        "n_frames_used": len(up_vecs),
        "up_method": up_method,
    }


def align_pose_to_standard_frame(points_3d, orientation=None):
    """
    Rotate 3D pose data into the standard anatomical frame:
        X = medial-lateral (right +),  Y = anterior-posterior (forward +),
        Z = superior-inferior (up +)

    Rotation only: the origin is unchanged, so after alignment the aligned
    Z of the ankles equals orientation["ground_plane_z"].

    Parameters
    ----------
    points_3d : np.ndarray - (n_frames, n_keypoints, 3) or (n_keypoints, 3)
    orientation : dict, optional - from detect_person_orientation(); auto-detected if None.

    Returns
    -------
    rotated : np.ndarray, rotation_matrix : (3,3), orientation : dict
        rotation_matrix has the body axes as rows (world -> body), i.e. the
        transpose of orientation["rotation_matrix"].
    """
    if orientation is None:
        if points_3d.ndim == 3:
            orientation = detect_person_orientation(points_3d)
        else:
            raise ValueError("Cannot auto-detect orientation from a single frame. Supply orientation dict.")

    R = np.array([
        orientation["right_vector"],
        orientation["forward_vector"],
        orientation["up_vector"],
    ])

    if points_3d.ndim == 3:
        nan_mask = np.any(np.isnan(points_3d), axis=-1)
        rotated = np.einsum("ij,nkj->nki", R, points_3d)
        rotated[nan_mask] = np.nan
    else:
        nan_mask = np.any(np.isnan(points_3d), axis=-1)
        rotated = (R @ points_3d.T).T
        rotated[nan_mask] = np.nan

    up_new = R @ orientation["up_vector"]
    fwd_new = R @ orientation["forward_vector"]
    right_new = R @ orientation["right_vector"]
    print(f"Alignment check  UP->{np.round(up_new, 2)}  FWD->{np.round(fwd_new, 2)}  RIGHT->{np.round(right_new, 2)}")

    return rotated, R, orientation
