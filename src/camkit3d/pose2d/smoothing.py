"""Temporal smoothing of 2D keypoint trajectories.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

logger = logging.getLogger(__name__)


def smooth_keypoints_butterworth(
    keypoints: np.ndarray,
    cutoff_freq: float = 2.0,
    sampling_freq: float = 30.0,
    order: int = 4,
    interpolate_nans: bool = True,
    restore_nans: bool = True
) -> np.ndarray:
    """
    Apply Butterworth low-pass filter to keypoint trajectories.

    This function smooths keypoint data while properly handling NaN values.
    The filter is applied using zero-phase filtering (filtfilt) to avoid
    temporal phase shifts.

    Args:
        keypoints: Array of shape (n_frames, n_keypoints, 3) containing
                  [x, y, confidence/visibility] for each keypoint
        cutoff_freq: Cutoff frequency in Hz (default: 2.0 Hz)
                    Lower values = more smoothing
                    Typical range: 1-10 Hz
        sampling_freq: Sampling frequency (frame rate) in Hz (default: 30.0)
        order: Filter order (default: 4)
              Higher order = sharper cutoff but potential instability
              Typical range: 2-6
        interpolate_nans: Whether to interpolate NaN values before filtering
                        (default: True)
        restore_nans: Whether to restore original NaN positions after filtering
                     (default: True)

    Returns:
        Smoothed keypoints array of same shape as input

    Example:
        >>> keypoints = np.load('data_2d/camera_0_keypoints.npy')
        >>> smoothed = smooth_keypoints_butterworth(
        ...     keypoints,
        ...     cutoff_freq=2.0,
        ...     sampling_freq=30.0,
        ...     order=4
        ... )
        >>> np.save('data_2d/camera_0_keypoints_smoothed.npy', smoothed)

    Notes:
        - NaN handling strategy:
          1. Detect NaN positions
          2. Interpolate NaNs (if interpolate_nans=True)
          3. Apply Butterworth filter
          4. Restore original NaNs (if restore_nans=True)

        - Confidence/visibility channel (index 2) is NOT filtered

        - Edge effects: The filtfilt function uses padding to minimize
          edge effects, but first/last few frames may still show artifacts

        - Nyquist frequency: cutoff_freq must be < sampling_freq/2
    """
    logger.info(f"Applying Butterworth filter (cutoff={cutoff_freq}Hz, order={order})")

    # Validate inputs
    if keypoints.ndim != 3:
        raise ValueError(f"Expected 3D array (n_frames, n_keypoints, 3), got shape {keypoints.shape}")

    if cutoff_freq >= sampling_freq / 2:
        raise ValueError(
            f"Cutoff frequency ({cutoff_freq} Hz) must be less than "
            f"Nyquist frequency ({sampling_freq/2} Hz)"
        )

    n_frames, n_keypoints, n_dims = keypoints.shape

    # Design Butterworth filter
    nyquist = sampling_freq / 2.0
    normal_cutoff = cutoff_freq / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    # Initialize output array
    smoothed = keypoints.copy()

    # Only filter x, y coordinates (not confidence channel)
    dims_to_filter = 2  # x and y only

    # Track statistics
    n_interpolated = 0
    n_skipped = 0

    # Process each keypoint independently
    for kp_idx in range(n_keypoints):
        for dim in range(dims_to_filter):
            signal = keypoints[:, kp_idx, dim].copy()

            nan_mask = np.isnan(signal)
            n_nans = nan_mask.sum()

            if n_nans == n_frames:
                n_skipped += 1
                continue

            min_points = max(2 * order + 1, 10)
            if n_frames - n_nans < min_points:
                logger.warning(
                    f"Keypoint {kp_idx}, dim {dim}: Too few valid points "
                    f"({n_frames - n_nans}/{min_points} required). Skipping."
                )
                n_skipped += 1
                continue

            if n_nans > 0:
                if interpolate_nans:
                    valid_indices = np.where(~nan_mask)[0]
                    valid_values = signal[~nan_mask]

                    interp_func = interp1d(
                        valid_indices,
                        valid_values,
                        kind='linear',
                        bounds_error=False,
                        fill_value=(valid_values[0], valid_values[-1])
                    )

                    signal_interp = interp_func(np.arange(n_frames))
                    n_interpolated += n_nans
                else:
                    n_skipped += 1
                    continue
            else:
                signal_interp = signal

            try:
                signal_filtered = filtfilt(b, a, signal_interp)
            except Exception as e:
                logger.error(
                    f"Filtering failed for keypoint {kp_idx}, dim {dim}: {e}"
                )
                n_skipped += 1
                continue

            if restore_nans and n_nans > 0:
                signal_filtered[nan_mask] = np.nan

            smoothed[:, kp_idx, dim] = signal_filtered

    logger.info(f"Filtering complete:")
    logger.info(f"  - Total signals processed: {n_keypoints * dims_to_filter}")
    logger.info(f"  - Signals skipped: {n_skipped}")
    if interpolate_nans:
        logger.info(f"  - NaN values interpolated: {n_interpolated}")

    return smoothed
