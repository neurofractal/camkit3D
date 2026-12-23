"""Gap filling for :mod:`camkit3d.analysis`.

  interpolate_nans              Fill short NaN gaps (pchip, linear, or savgol)
                                while leaving long dropouts untouched.

Uses numpy and scipy only, so pipelines can fill gaps without importing
matplotlib.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import numpy as np


def interpolate_nans(
    points_3d,
    method="pchip",
    max_gap_seconds=1.0,
    fps=30,
    savgol_window=7,
    savgol_polyorder=3,
    savgol_smooth_margin=False,
    verbose=True,
):
    """
    Interpolate short NaN gaps in 3D pose data, leaving long gaps untouched.

    Each keypoint is treated as one 3D trajectory: a frame where any of its
    x/y/z is NaN counts as missing for that keypoint, and x, y, z are then
    interpolated independently over the same gaps. Only *bounded* gaps
    (valid data on both sides) up to `max_gap_seconds` are filled. Leading /
    trailing NaN runs and gaps longer than the threshold are left as NaN.
    Original (non-NaN) samples are never changed, unless
    savgol_smooth_margin=True.

    Methods
    -------
    "pchip"   : Piecewise Cubic Hermite Interpolating Polynomial.
               Smooth C1 curve that passes through every data point and
               **never overshoots** between them.  Best default for mocap:
               preserves velocity continuity without the ringing artefacts
               of cubic spline.

    "linear"  : Straight-line interpolation between gap boundaries.
               Fastest, zero-parameter, and completely safe from overshoot.
               Fine for 1-3 frame micro-gaps but produces visible kinks at
               boundary frames for anything longer.

    "savgol"  : Linear interpolation followed by a Savitzky-Golay smoothing
               pass. The SG filter fits a local polynomial (least-squares)
               over the filled region ± a margin of real data, which softens
               the sharp transitions that linear interp creates; only the
               filled samples are written back, the real data in the margin
               is used as context but not modified. Useful when the data
               around the gap is noisy.  Tune with `savgol_window` (must be
               odd, default 7) and `savgol_polyorder` (default 3).
               With savgol_smooth_margin=True the margin is smoothed too
               (the original behaviour): this also changes real samples
               next to each gap, counted in report["real_samples_smoothed"].

    Parameters
    ----------
    points_3d : np.ndarray
        Shape (n_frames, n_keypoints, 3).  Modified in-place is *not* done;
        a copy is returned.
    method : str
        "pchip", "linear", or "savgol".
    max_gap_seconds : float
        Gaps longer than this (in seconds) are skipped. Default 1.0 s.
    fps : int
        Frame rate, used to convert max_gap_seconds to frames.
    savgol_window : int
        Window length for SG filter (odd integer, only used when method="savgol").
    savgol_polyorder : int
        Polynomial order for SG filter (only used when method="savgol").
    savgol_smooth_margin : bool
        method="savgol" only. False (default): write back filled samples
        only. True: also overwrite the real samples within savgol_window
        frames of each filled gap with their smoothed values. This can hide
        glitches beside a gap, but only there - for whole-trajectory
        smoothing use a dedicated filter instead.
    verbose : bool
        Print a summary report.

    Returns
    -------
    filled : np.ndarray
        Same shape as input, with eligible gaps interpolated.
    report : dict
        Keys: total_values, nan_before, nan_filled, nan_after,
              gaps_found, gaps_filled, gaps_skipped_long, gaps_skipped_boundary,
              real_samples_smoothed (values; 0 unless savgol_smooth_margin).
        Gap counts are per keypoint (one 3D gap = one gap, not three).
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.signal import savgol_filter

    method = method.lower().strip()
    if method not in ("pchip", "linear", "savgol"):
        raise ValueError(f"method must be 'pchip', 'linear', or 'savgol', got '{method}'")

    data = np.array(points_3d, dtype=np.float64)  # copy
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(f"Expected (n_frames, n_keypoints, 3), got {data.shape}")

    n_frames, n_kp, _ = data.shape
    max_gap_frames = int(max_gap_seconds * fps)
    frames = np.arange(n_frames)

    # Counters
    total_values = data.size
    nan_before = int(np.isnan(data).sum())
    gaps_found = 0
    gaps_filled = 0
    gaps_skipped_long = 0
    gaps_skipped_boundary = 0
    real_samples_smoothed = 0

    # Process each keypoint as one 3D trajectory
    for kp in range(n_kp):
        is_nan = np.isnan(data[:, kp, :]).any(axis=1)

        if not is_nan.any():
            continue
        if is_nan.all():
            # Entirely NaN: nothing to interpolate
            gaps_found += 1
            gaps_skipped_boundary += 1
            continue

        # A partially-NaN point is treated as fully missing, so the three
        # coordinates always share one set of gaps.
        data[is_nan, kp, :] = np.nan

        # --- Find NaN runs (vectorised: +1 marks a run start, -1 its end) ---
        edges = np.diff(np.concatenate([[0], is_nan.astype(np.int8), [0]]))
        gap_starts = np.where(edges == 1)[0]
        gap_ends = np.where(edges == -1)[0]  # exclusive

        # Classify each gap
        fill_mask = np.zeros(n_frames, dtype=bool)
        filled_gaps = []
        for gs, ge in zip(gap_starts, gap_ends):
            gaps_found += 1

            if gs == 0 or ge == n_frames:
                # Leading / trailing gap: no boundary on one side
                gaps_skipped_boundary += 1
                continue

            if ge - gs > max_gap_frames:
                gaps_skipped_long += 1
                continue

            # Mark for filling
            fill_mask[gs:ge] = True
            filled_gaps.append((gs, ge))
            gaps_filled += 1

        if not fill_mask.any():
            continue

        # --- Interpolate each coordinate over the same gaps ---
        valid = ~is_nan  # original valid points (not yet filled)

        for coord in range(3):
            signal = data[:, kp, coord]  # view: edits write through to data

            if method == "linear":
                signal[fill_mask] = np.interp(frames[fill_mask], frames[valid], signal[valid])

            elif method == "pchip":
                pchip = PchipInterpolator(frames[valid], signal[valid])
                signal[fill_mask] = pchip(frames[fill_mask])

            elif method == "savgol":
                # Step 1: linear fill
                signal[fill_mask] = np.interp(frames[fill_mask], frames[valid], signal[valid])

                # Step 2: SG smooth over filled regions + margin of real data
                margin = savgol_window  # frames of context either side
                smooth_mask = np.zeros(n_frames, dtype=bool)
                for gs, ge in filled_gaps:
                    smooth_mask[max(0, gs - margin):min(n_frames, ge + margin)] = True
                # Only smooth where we have continuous data (no remaining NaN)
                smooth_mask &= ~np.isnan(signal)
                smooth_indices = np.where(smooth_mask)[0]
                # Find contiguous runs to filter independently
                breaks = np.where(np.diff(smooth_indices) > 1)[0] + 1
                for run in np.split(smooth_indices, breaks):
                    if len(run) < savgol_window:
                        continue
                    win = savgol_window if savgol_window % 2 else savgol_window - 1
                    if win < savgol_polyorder + 2:
                        continue
                    smoothed = savgol_filter(signal[run], win, savgol_polyorder)
                    in_gap = fill_mask[run]
                    if savgol_smooth_margin:
                        # Original behaviour: overwrite the margin's real samples too
                        real_samples_smoothed += int((smoothed[~in_gap] != signal[run][~in_gap]).sum())
                        signal[run] = smoothed
                    else:
                        # Write back the filled samples only; margin is context
                        signal[run[in_gap]] = smoothed[in_gap]

    nan_after = int(np.isnan(data).sum())

    report = {
        "total_values": total_values,
        "nan_before": nan_before,
        "nan_filled": nan_before - nan_after,
        "nan_after": nan_after,
        "gaps_found": gaps_found,
        "gaps_filled": gaps_filled,
        "gaps_skipped_long": gaps_skipped_long,
        "gaps_skipped_boundary": gaps_skipped_boundary,
        "real_samples_smoothed": real_samples_smoothed,
    }

    if verbose:
        pct = lambda n: n / total_values * 100
        print()
        print("=" * 62)
        print(f"  INTERPOLATION REPORT  —  method: {method.upper()}")
        print(f"  max gap: {max_gap_seconds}s ({max_gap_frames} frames @ {fps} fps)")
        print("=" * 62)
        print(f"  Data shape        : {data.shape}")
        print(f"  Total values      : {total_values:>10,d}")
        print(f"  NaN before        : {nan_before:>10,d}  ({pct(nan_before):5.1f}%)")
        print(f"  Interpolated      : {report['nan_filled']:>10,d}  ({pct(report['nan_filled']):5.1f}%)")
        print(f"  NaN after         : {nan_after:>10,d}  ({pct(nan_after):5.1f}%)")
        print("-" * 62)
        print(f"  Gaps found        : {gaps_found:>6d}  (per keypoint)")
        print(f"    Filled          : {gaps_filled:>6d}")
        print(f"    Skipped (long)  : {gaps_skipped_long:>6d}  (> {max_gap_seconds}s)")
        print(f"    Skipped (edge)  : {gaps_skipped_boundary:>6d}  (leading/trailing/all-NaN)")
        if savgol_smooth_margin and method == "savgol":
            print(f"  Real values smoothed: {real_samples_smoothed:>4,d}  (margin around filled gaps)")
        print("=" * 62)

    return data, report
