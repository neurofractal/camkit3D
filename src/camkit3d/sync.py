"""Timestamp-based multi-camera video synchronization and plotting for CamKit3D.

When several cameras record at once, each has its own internal clock and its
own frame drops and timing jitter. Frame number 100 on one camera may not be 
the same as frame 100 on another. Lining up frame numbers does NOT
give temporally aligned video.

This module resynchronises the recordings against a common reference clock and
provides diagnostics to confirm the synchronization is working correctly.

Key features:

- Ideal-clock resampling. Rather than aligning to a chosen master camera,
  it builds a perfect timing grid at the target FPS over the window common
  to all cameras, then picks each camera's nearest real frame by timestamp.
  Every camera is treated equally and the output tracks the desired FPS as
  closely as the data allow.
- Drop and jitter handling. A dropped frame is corrected by reusing the 
  nearest frame neighbour. A fast-running camera skips a frame. All videos 
  are output with the same number of frames.
- Sync report. One figure with a PASSED / CAUTION verdict, whether dejittering
  was applied, each camera's timestamps vs a perfect clock, inter-camera timing,
  lost frames and things the user should be cautious about.
- Output check. Re-opens the written videos and confirms frame count,
  duration, frame rate and resolution match across cameras.
- Tiled review video. For quality checking the videos by eye this combines
 synchronised videos into a grid in one video.

Quick-start:

    from camkit3d.sync import vid_sync

    trial = "./recordings/2026-02-04_12-00-00"
    results, figs = vid_sync(trial, target_fps=30.0)

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from pathlib import Path
import json
import math
import os
import re
from typing import Dict, Tuple, List, Optional

import numpy as np
import cv2
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from camkit3d.paths import FRAME_MAPPINGS_NAME, QC_DIRNAME, SYNC_DIRNAME, find_sync_videos_dir, sync_dir
from camkit3d.time_table import build_time_table, recording_clock, trigger_T0, write_time_table


# ═══════════════════════════════════════════════════════════════════════════════
#  INTERNAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _find_nearest_frame_indices(
    target_times: np.ndarray,
    source_times: np.ndarray,
) -> np.ndarray:
    """Return the index in *source_times* closest to each value in *target_times*.

    This is the core of the timestamp-based sync approach.  For every tick of
    the ideal clock (target_times) we need to pick the single frame from a
    real camera (source_times) whose capture time is nearest.

    Algorithm (brute-force, O(N·M)):
        For each target time tₖ compute |source_times − tₖ| and take argmin.

    This is simple and perfectly adequate for typical video lengths (a few
    thousand frames).  A binary-search approach (np.searchsorted) could be
    used for very long recordings if needed.

    Parameters
    ----------
    target_times : array-like, shape (N,)
        The ideal clock ticks we want to map *to* (seconds).
    source_times : array-like, shape (M,)
        The real camera timestamps we are mapping *from* (seconds).

    Returns
    -------
    indices : np.ndarray, shape (N,), dtype int64
        ``indices[i]`` is the position in *source_times* whose value is
        closest to ``target_times[i]``.
    """
    target_times = np.asarray(target_times).ravel()
    source_times = np.asarray(source_times).ravel()

    indices = np.zeros(len(target_times), dtype=np.int64)
    for i, t in enumerate(target_times):
        indices[i] = np.argmin(np.abs(source_times - t))

    return indices


def _read_frame_sequential(cap: cv2.VideoCapture, state: Dict, src_idx: int):
    """Return frame ``src_idx`` by reading forward from the current position.

    The frame mappings only move forward, so each video can be read once, in
    order: a repeated index reuses the last frame, skipped frames are passed
    over with ``grab()`` (no decoding). This gives the same frames as seeking to
    each one with ``CAP_PROP_POS_FRAMES``, about 10x faster. ``state`` holds
    ``pos`` (index of the last frame read, -1 at start) and ``frame``.
    """
    if src_idx == state["pos"] and state["frame"] is not None:
        return True, state["frame"]
    if src_idx < state["pos"]:                      # going backwards: fall back to a seek
        cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
        state["pos"] = src_idx - 1
    while state["pos"] < src_idx - 1:               # skip frames that aren't needed
        if not cap.grab():
            return False, None
        state["pos"] += 1
    ret, frame = cap.read()
    if ret:
        state["pos"], state["frame"] = src_idx, frame
    return ret, frame


# ═══════════════════════════════════════════════════════════════════════════════
#  TIMESTAMP CORRECTION (DEJITTERING)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Frames are timestamped when they arrive in Python, not when the camera captured
# them. With certain webcams, the USB/driver passes frames on at its own fixed rate,
# slightly faster than the camera captures. Each frame therefore arrives a little
# late, by up to one frame interval (e.g. 0-33 ms at 30 fps), and every so often
# there is a double-length gap between timestamps. This looks like a dropped frame,
# but the camera actually captured every frame perfectly - it's just the delivery
# of frames over USB that is jittered.
#
# To correct this, we "dejitter" the timestamps, similar to Lab Streaming Layer
# (LSL): a straight line is fitted to the timestamps and used in their place. Unlike
# LSL, the line follows the earliest arrivals (the lower edge of the points), because
# USB delay can only make frames late, never early.
#
# Real dropped frames are still detected, as a lasting one-frame jump. If the
# timestamps don't fit a steady line, the raw timestamps are kept.

def _clock_line(t: np.ndarray, k: np.ndarray) -> Tuple[float, float]:
    """Fit the straight line (start a, frame period P) that lies just under all arrival times."""
    from scipy.optimize import linprog

    y = t - t[0]
    n = len(y)
    res = linprog(c=[-n, -k.sum()], A_ub=np.column_stack([np.ones(n), k]), b_ub=y,
                  bounds=[(None, None), (None, None)], method="highs")
    if not res.success:
        P, a = np.polyfit(k, y, 1)
        return float(t[0] + a), float(P)
    return float(t[0] + res.x[0]), float(res.x[1])


def _robust_period(t: np.ndarray, win_s: float = 4.0, with_error: bool = False):
    """Camera frame period, as the median over short windows (so a lost frame can't skew it).

    With ``with_error`` also returns its standard error.
    """
    P0 = float(np.median(np.diff(t)))
    W = max(20, int(win_s / P0))
    if len(t) < 2 * W:
        P = _clock_line(t, np.arange(len(t), dtype=float))[1]
        return (P, float("inf")) if with_error else P
    slopes = np.array([_clock_line(t[s:s + W], np.arange(W, dtype=float))[1]
                       for s in range(0, len(t) - W + 1, W // 2)])
    P = float(np.median(slopes))
    if not with_error:
        return P
    mad = 1.4826 * np.median(np.abs(slopes - P))
    return P, float(1.25 * mad / np.sqrt(len(slopes) / 2))   # windows overlap by half


def _place_step(r: np.ndarray, d: np.ndarray, i: int, shift: int, W: int) -> int:
    """Pin down exactly which frame a lost-frame step happened at, near candidate ``i``.

    The right frame is the one that leaves all nearby delays in the normal 0–1 frame range.
    """
    lo, hi = max(1, i - W), min(len(r), i + W)
    idx = np.arange(lo, hi)
    best, best_score = i, None
    for c in range(lo, hi):
        rr = r[lo:hi] - shift * (idx >= c)
        score = (int(np.sum(rr < -0.05) + np.sum(rr > 1.05)), -float(d[c - 1]))
        if best_score is None or score < best_score:
            best, best_score = c, score
    return best


def _number_frames_local(t: np.ndarray, side_s: float = 2.5, look_s: float = 4.0,
                         beat_s: float = 0.0) -> np.ndarray:
    """Number the frames, skipping a number wherever a frame was really lost.

    At each long gap, compares the smallest delay a few seconds before and after:
    a lasting rise of ~1 frame means a real loss. Losses are handled from first to
    last, so everything before the one being placed is already correct and its
    smallest delay is a safe zero for judging where the loss happened.
    """
    P = _robust_period(t)
    k = np.arange(len(t), dtype=float)
    d = np.diff(t)
    need, look = int(side_s / P), int(max(look_s, 2.2 * beat_s) / P)
    gaps = np.where(d > 1.5 * np.median(d))[0] + 1
    gaps = gaps[(gaps >= need) & (len(t) - gaps >= need)]
    for _ in range(100):
        r = (t - t[0] - P * k) / P
        for i in gaps:
            zero = r[max(0, i - look):i].min()
            step = r[i:i + look].min() - zero
            if step > 0.5:                                      # frames can be lost, never gained
                break
        else:
            break                                               # no losses left
        shift = max(1, int(step + 0.1))                         # 2+ only if lost back to back
        k[_place_step(r - zero, d, i, shift, look):] += shift
    return k


def _number_frames_global(t: np.ndarray, window_s: float = 5.0, beat_s: float = 0.0) -> np.ndarray:
    """Alternative to :func:`_number_frames_local` that refits the whole line after each loss."""
    k = np.arange(len(t), dtype=float)
    d = np.diff(t)
    med = np.median(d)
    for _ in range(100):
        a, P = _clock_line(t, k)
        r = (t - (a + P * k)) / P
        W = int(window_s / P)
        best = None
        for i in np.where(d > 1.5 * med)[0] + 1:
            if i < W // 3 or len(t) - i < W // 3:
                continue
            step = r[i:i + W].min() - r[max(0, i - W):i].min()
            if step > 0.5 and (best is None or step > best[1]):     # frames can be lost, never gained
                best = (i, step)
        if best is None:
            break
        shift = int(round(best[1]))
        c = _place_step(r - np.min(r), d, best[0], shift, W)
        k[c:] += shift
    return k


def _robust_floor(t: np.ndarray, k: np.ndarray, P: float, beat_s: float):
    """Each frame's delay (in frames) and the usual minimum delay F. Returns (r, F, W)."""
    r = (t - t[0] - P * k) / P
    W = max(int(max(5.0, 2.2 * beat_s) / P), 20)
    if len(r) < 2 * W:
        return r, float(np.min(r)), W
    starts = sorted(set(list(range(0, len(r) - W + 1, W)) + [len(r) - W]))
    mins = np.array([r[i:i + W].min() for i in starts])
    centres = np.array([i + W / 2 for i in starts])
    slope = np.median(np.diff(mins) / np.diff(centres)) if len(mins) > 2 else 0.0
    r = r - slope * np.arange(len(r))
    F = float(np.median(mins - slope * centres))
    return r, F, W


def _regular_gaps(t: np.ndarray) -> Dict:
    """Detect the USB pattern: double-length gaps recurring at a regular interval."""
    d = np.diff(t)
    med = float(np.median(d))
    single = (d > 1.5 * med) & (d < 2.5 * med)
    gap_t = t[1:][single]
    out = {"n_gaps": int(single.sum()), "regular": False, "gap_period_s": float("nan")}
    if len(gap_t) >= 4:
        sp = np.diff(gap_t)
        per = float(np.median(sp))
        fits = np.abs(sp - np.maximum(1, np.round(sp / per)) * per) <= 2.5 * med
        out["gap_period_s"] = per
        out["regular"] = bool(fits.mean() >= 0.7)
    return out


def _fit_quality(t: np.ndarray, k: np.ndarray, beat_s: float,
                 P_robust: float = None, P_err: float = None) -> Tuple[bool, float, float, np.ndarray]:
    """Fit the clock line and check it genuinely describes the recording.

    Passes only if: almost all frames are 0–1 frame late; the minimum delay stays
    the same throughout (no missed losses, no drifting frame rate); and the frame
    rate matches the short-window estimate.
    """
    a, P = _clock_line(t, k)
    if P_robust is not None:
        r, F, W = _robust_floor(t, k, P_robust, beat_s)
        # Frames earlier than the usual minimum delay mean a lost frame was missed
        # (stricter near the start/end, where losses are hardest to spot).
        edge = max(int(2.5 / P_robust), 1)
        if np.any(r[:edge] < F - 0.1) or np.any(r[-edge:] < F - 0.1) or np.any(r < F - 0.3):
            return False, a, P, t - (a + P * k)
        tail = r[-W:] > F + 1.0            # ends a whole frame late: missed loss near end
        if len(tail) >= 2 and tail[-1] and tail[-2]:
            return False, a, P, t - (a + P * k)
        n_span = k[-1] - k[0]
        allowed = max(0.25 * P, 4 * (P_err or 0) * n_span)     # allowed error over the whole recording
        if abs(P - P_robust) * n_span > allowed:
            return False, a, P, t - (a + P * k)
    resid = t - (a + P * k)
    spread_ok = np.percentile(resid, 99) < 1.3 * P
    W = max(int(max(5.0, 2.2 * beat_s) / P), 20)
    if len(t) >= 2 * W:
        mins = [resid[i:i + W].min() for i in range(0, len(t) - W + 1, W)] + [resid[-W:].min()]
        floor_ok = np.ptp(mins) < 0.35 * P
    else:
        floor_ok = True
    return bool(spread_ok and floor_ok), a, P, resid


def correct_frame_timestamps(t, min_duration_s: float = 3.0) -> Dict:
    """Dejitter one camera's timestamps: replace arrival times with steady capture times.

    Removes the variable USB delay, similar to LSL's dejittering (see notes above);
    the video itself is untouched.

    Parameters
    ----------
    t : array-like
        Timestamps (s), one per frame in the video.
    min_duration_s : float
        Shorter recordings are left unchanged (the USB pattern must repeat a few times).

    Returns
    -------
    dict
        ``applied``; ``corrected`` (equals ``t`` if not applied); ``reason``;
        ``rate_hz`` (true frame rate); ``frame_numbers``; ``n_dropped`` and
        ``dropped_at_s`` (frames really lost); ``regular_gaps``, ``n_gaps``,
        ``gap_period_s`` (the USB pattern); ``method``; ``typical_shift_ms`` and
        ``max_shift_ms`` (how much delay was removed).

    If the fit fails its checks, timestamps are returned unchanged. Losses within
    ~2.5 s of the start or end can't be detected.
    """
    t = np.asarray(t, dtype=float)
    n = len(t)
    gaps = _regular_gaps(t) if n > 10 else {"n_gaps": 0, "regular": False, "gap_period_s": float("nan")}
    out = {"applied": False, "corrected": t.copy(), "reason": "", "method": None,
           "rate_hz": float((n - 1) / (t[-1] - t[0])) if n > 1 and t[-1] > t[0] else float("nan"),
           "frame_numbers": np.arange(n), "n_dropped": 0, "dropped_at_s": [],
           "regular_gaps": gaps["regular"], "n_gaps": gaps["n_gaps"], "gap_period_s": gaps["gap_period_s"],
           "typical_shift_ms": 0.0, "max_shift_ms": 0.0}
    if n < 30 or t[-1] - t[0] < min_duration_s:
        out["reason"] = f"recording too short (needs at least {min_duration_s:g} s)"
        return out
    beat = gaps["gap_period_s"] if gaps["regular"] else 0.0
    P_rob, P_err = _robust_period(t, with_error=True)
    if not np.isfinite(P_err):
        P_rob, P_err = None, None
    attempts = [("no lost frames", lambda: np.arange(n, dtype=float)),
                ("lost frames located (local)", lambda: _number_frames_local(t, beat_s=beat)),
                ("lost frames located (global)", lambda: _number_frames_global(t, beat_s=beat))]
    for name, make_k in attempts:
        try:
            k = make_k()
        except Exception:
            continue
        if np.any(np.diff(k) < 1):
            continue
        ok, a, P, resid = _fit_quality(t, k, beat, P_rob, P_err)
        if ok:
            corrected = a + P * k
            lost = np.where(np.diff(k) > 1)[0] + 1
            out.update(applied=True, corrected=corrected, method=name, rate_hz=1.0 / P,
                       frame_numbers=k.astype(np.int64), n_dropped=int(k[-1] - (n - 1)),
                       dropped_at_s=[round(float(t[i] - t[0]), 2) for i in lost],
                       typical_shift_ms=float(np.median(resid) * 1e3),
                       max_shift_ms=float(np.max(resid) * 1e3))
            return out
    out["reason"] = ("timestamps don't fit a steady camera clock (frame rate varies, e.g. "
                     "auto-exposure in dim light, or lost frames couldn't be located)")
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  SYNCHRONISATION
# ═══════════════════════════════════════════════════════════════════════════════

def verify_synced_videos(
    videos,
    expected_frames: Optional[int] = None,
    expected_fps: Optional[float] = None,
    expected_resolution: Optional[Tuple[int, int]] = None,
    duration_tol_s: float = 0.1,
) -> Dict:
    """Re-open synchronised videos and check they agree with each other.

    Checks that frame count, duration, frame rate and resolution match across
    cameras (and the expected values, when given). Run automatically at the end
    of :func:`synchronize_videos_to_ideal_fps`; can also be called on an
    existing ``sync`` folder (or ``synchronized_videos`` in older trials).

    Parameters
    ----------
    videos : str | Path | dict
        Folder of ``camera_<id>_synchronized.mp4`` files, or ``{cam_id: path}``.
    expected_frames, expected_fps, expected_resolution : optional
        Values every video should have.
    duration_tol_s : float
        Allowed spread in duration across cameras (s).

    Returns
    -------
    dict
        ``per_camera`` ({cam_id: frame_count, fps, duration, resolution,
        matches_ideal}), ``checks`` ({frame_count_match, duration_match,
        fps_match, resolution_match}), ``all_ok`` and ``problems`` (list of str).
    """
    if isinstance(videos, dict):
        paths = {k: Path(v) for k, v in videos.items()}
    else:
        paths = {}
        for p in sorted(Path(videos).glob("*.mp4")):
            m = re.search(r"camera_(\d+)", p.name)
            paths[int(m.group(1)) if m else p.stem] = p

    per: Dict = {}
    for cid, p in paths.items():
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            per[cid] = dict(frame_count=0, fps=0.0, duration=0.0, resolution=(0, 0),
                            matches_ideal=False, opened=False)
            continue
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        res = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        per[cid] = dict(frame_count=fc, fps=fps, duration=fc / fps if fps > 0 else 0.0,
                        resolution=res, opened=True,
                        matches_ideal=expected_frames is None or fc == expected_frames)

    def _fps_close(a, b):
        return abs(a - b) <= 0.01 * max(b, 1e-9)

    v = list(per.values())
    fcs, fpss = [x["frame_count"] for x in v], [x["fps"] for x in v]
    durs, ress = [x["duration"] for x in v], [x["resolution"] for x in v]
    ref_fps = expected_fps if expected_fps is not None else (fpss[0] if fpss else 0.0)
    checks = {
        "frame_count_match": len(set(fcs)) <= 1 and all(x["matches_ideal"] for x in v),
        "duration_match":    (max(durs) - min(durs)) < duration_tol_s if durs else False,
        "fps_match":         all(_fps_close(f, ref_fps) for f in fpss),
        "resolution_match":  len(set(ress)) <= 1 and (expected_resolution is None
                                                      or all(r == tuple(expected_resolution) for r in ress)),
    }

    problems: List[str] = []
    unopened = [str(c) for c, x in per.items() if not x["opened"]]
    if unopened:
        problems.append(f"Output video for camera {', '.join(unopened)} could not be opened")
    if not v:
        problems.append("No synchronised videos found")
    if not checks["frame_count_match"]:
        problems.append("Output videos have different frame counts: "
                        + ", ".join(f"cam {c} {x['frame_count']}" for c, x in per.items())
                        + (f" (expected {expected_frames})" if expected_frames is not None else ""))
    if not checks["duration_match"] and v:
        problems.append(f"Output video durations differ by {max(durs) - min(durs):.2f} s")
    if not checks["fps_match"]:
        problems.append("Output videos have different frame rates: "
                        + ", ".join(f"cam {c} {x['fps']:.2f}" for c, x in per.items()))
    if not checks["resolution_match"]:
        problems.append("Output videos have different resolutions: "
                        + ", ".join(f"cam {c} {x['resolution'][0]}×{x['resolution'][1]}"
                                    for c, x in per.items()))

    return {"per_camera": per, "checks": checks, "all_ok": not problems, "problems": problems}


GRID_ALIGNMENTS = ("centre", "first_frame")


def _centred_grid(timestamps: Dict, global_start: float, global_end: float,
                  frame_duration: float) -> Tuple[np.ndarray, Dict]:
    """Ideal ticks placed in the middle of the cameras' frame times.

    Each camera's frames sit at a fixed position ("phase") within the output
    frame. If the ticks fall on one camera (the old behaviour: the first frame
    of the last camera to start), a camera sitting just past half a frame away
    is matched to its frame on the far side of each tick, so frames nearly a
    whole frame apart end up paired although a much closer one exists. Placing
    each tick at the centre of the tightest group the cameras form keeps every
    camera within half a frame of the tick, on the correct side, so the paired
    frames are never further apart than the cameras really are.

    Returns ``(ideal_times, info)``; ``info`` holds the shift of the ticks from
    ``global_start`` (always within +-half a frame), the cameras' spread and
    each camera's offset from the ticks.
    """
    P = frame_duration
    cams = list(timestamps)
    phase = {}
    for c in cams:
        t = np.asarray(timestamps[c], dtype=np.float64)
        ang = 2 * np.pi * (((t - global_start) % P) / P)
        phase[c] = (np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi) * P) % P
    p = np.sort(np.array(list(phase.values())))
    gaps = np.r_[np.diff(p), p[0] + P - p[-1]]
    k = int(np.argmax(gaps))                     # the largest empty stretch...
    centre = (p[0] + p[-1]) / 2 if k == len(p) - 1 else (p[k + 1] + p[k] + P) / 2
    shift = (centre + P / 2) % P - P / 2         # ...and the middle of the rest
    offsets = {c: (phase[c] - shift + P / 2) % P - P / 2 for c in cams}   # frame - tick

    # Keep only ticks at which every camera has its matching frame.
    tol = 0.002
    g_min = max(float(timestamps[c][0]) - offsets[c] for c in cams) - tol
    g_max = min(float(timestamps[c][-1]) - offsets[c] for c in cams) + tol
    t0 = global_start + shift
    first = t0 + np.ceil((g_min - t0) / P) * P
    n = int(np.floor((g_max - first) / P)) + 1
    ideal_times = first + np.arange(max(n, 0)) * P
    info = {
        "grid_alignment": "centre",
        "grid_shift_s": float(shift),
        "camera_spread_ms": float((P - gaps.max()) * 1e3),
        "camera_offsets_ms": {str(c): round(float(o) * 1e3, 3) for c, o in offsets.items()},
    }
    return ideal_times, info


def synchronize_videos_to_ideal_fps(
    trial_folder: str,
    target_fps: float = 30.0,
    raw_videos_subdir: str = "raw_videos",
    out_subdir: str = SYNC_DIRNAME,
    max_time_diff_ms: float = 100.0,
    progress_callback=None,
    correct_timestamps: bool = True,
    verbose: bool = True,
    grid_alignment: str = "centre",
) -> Dict:
    """Synchronise every camera to an ideal clock at *target_fps*.

    How it works - step by step
    ---------------------------
    1. **Load timestamps** - Each camera must have a corresponding
       ``camera_<id>_timestamps.npy`` file in *trial_folder* containing a 1-D
       array of Unix time (one entry per captured frame).

    1b. **Correct timestamps** (``correct_timestamps=True``) - Dejitters each
       camera's timestamps (similar to LSL), removing the variable USB delay so
       they reflect when frames were actually captured (see
       :func:`correct_frame_timestamps`).
       Saves ``timestamp_correction.json`` (the per-camera summary) in the
       output folder; the corrected times themselves are kept in ``time.tsv``
       (step 5b) and the raw files are untouched. Applied to all cameras or
       none, so they share one time base.

    2. **Find the common time window** - The overlap region is defined as
       ``[max(start times), min(end times)]`` across all cameras.  Only this
       window is included in the output so every camera contributes data for
       every output frame.

    3. **Build an ideal timing grid** - A perfect array of timestamps at
       exactly ``1 / target_fps`` spacing is created over the common window.
       This is the "reference clock" that all cameras are mapped onto. With
       ``grid_alignment="centre"`` (default) the ticks are placed in the middle
       of the cameras' frame times (shifted by at most half a frame from the
       window start), so no camera is matched to a frame on the wrong side of
       a tick. ``"first_frame"`` starts the ticks on the first frame of the
       last camera to start (the behaviour before this option existed).

    4. **Map real frames to ideal ticks** - For each ideal tick and each camera
       the nearest real frame (by timestamp) is selected.  A single source
       frame may be reused (if the camera dropped a frame) or skipped (if the
       camera ran slightly fast).

    5. **Write synchronised videos** - New MP4 files are written where frame
       *n* of every camera corresponds to the same ideal time point.  The
       frame mapping is saved beside them as ``frame_mappings_to_ideal_fps.npz``.

    5b. **Write the time table** - ``time.tsv`` (one row per synced frame: its
       time, its time since the start trigger, and each camera's source frame,
       capture time, offset and whether it is a repeat) and ``time.json`` (the
       single values) beside the frame mappings (see :mod:`camkit3d.time_table`).

    6. **Verify & report** - Output videos are re-opened and their frame
       count, duration, frame rate and resolution are checked
       (:func:`verify_synced_videos`).  Timing-error statistics are returned so you can
       judge sync quality.

    Why align to an *ideal* clock rather than to cam 0?
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    No single camera is perfect - all have jitter and drops.  Using an ideal
    grid treats every camera equally and produces output whose timing is as
    close to the desired FPS as possible.

    Parameters
    ----------
    trial_folder : str
        Path to the trial directory.  Must contain ``camera_*_timestamps.npy``
        files and a subdirectory of raw video files.
    target_fps : float
        Desired output frame rate (default 30.0).
    raw_videos_subdir : str
        Name of the subdirectory that holds the raw camera videos.
    out_subdir : str
        Name of the subdirectory for everything this function writes
        (default ``sync``).
    max_time_diff_ms : float
        If a matched frame is further than this many milliseconds from the
        ideal tick a warning is printed (default 100 ms).
    progress_callback : callable or None
        Optional ``callback(frames_done, total_frames)`` for progress bars.
    correct_timestamps : bool
        Remove variable USB delay from timestamps before syncing (default True).
    verbose : bool
        Print progress to the terminal (default True).
    grid_alignment : str
        ``"centre"`` (default) or ``"first_frame"``; see step 3.

    Returns
    -------
    results : dict
        Keys include ``'frame_count'``, ``'ideal_times'``, ``'sync_metrics'``,
        ``'frame_mappings'``, ``'timestamps_original'``, ``'output_files'``,
        ``'time_table'`` (path to ``time.tsv``, or None if it couldn't be
        written) and more - everything needed by the plotting functions.
    """
    trial_folder = Path(trial_folder)
    raw_dir = trial_folder / raw_videos_subdir
    out_dir = trial_folder / out_subdir

    log = print if verbose else (lambda *a, **k: None)

    # -- 1. Load timestamps ---------------------------------------------------

    ts_files = list(trial_folder.glob("camera_*_timestamps.npy"))
    if not ts_files:
        raise FileNotFoundError(f"No timestamp files found in {trial_folder}")

    cam_re = re.compile(r"camera_(\d+)_timestamps\.npy$")
    timestamps: Dict[int, np.ndarray] = {}

    for ts_file in ts_files:
        match = cam_re.search(ts_file.name)
        if match:
            cam_id = int(match.group(1))
            ts = np.load(ts_file)
            timestamps[cam_id] = ts

    camera_ids = sorted(timestamps.keys())
    log(f"\nSynchronising {trial_folder.name} to {target_fps:g} fps ({len(camera_ids)} cameras)")
    timestamps_raw = {cid: ts.copy() for cid, ts in timestamps.items()}

    out_dir.mkdir(parents=True, exist_ok=True)

    # -- 1b. Check and correct timestamps --------------------------------------
    corrections: Dict[int, Dict] = {}
    corrected_used = False
    if correct_timestamps:
        log("  Dejittering timestamps ...", end=" ", flush=True)
        for cam_id in camera_ids:
            corrections[cam_id] = correct_frame_timestamps(timestamps[cam_id])
        if all(c["applied"] for c in corrections.values()):
            corrected_used = True
            for cam_id in camera_ids:
                timestamps[cam_id] = corrections[cam_id]["corrected"]
            log("done")
        else:
            failed = ", ".join(str(cid) for cid, c in corrections.items() if not c["applied"])
            log(f"not possible for camera {failed}; raw timestamps used")
        try:
            import json
            summary = {str(cid): {k: v for k, v in c.items() if k not in ("corrected", "frame_numbers")}
                       for cid, c in corrections.items()}
            with open(out_dir / "timestamp_correction.json", "w") as f:
                json.dump({"used_corrected_timestamps": corrected_used, "cameras": summary}, f, indent=2,
                          default=lambda o: o.item() if hasattr(o, "item") else str(o))
        except Exception as e:
            log(f"  (could not save timestamp_correction.json: {e})")

    # -- 2. Global time range (common overlap) ---------------------------------
    global_start = max(ts[0] for ts in timestamps.values())   # latest start
    global_end   = min(ts[-1] for ts in timestamps.values())   # earliest end


    # -- 3. Ideal timing grid --------------------------------------------------
    if grid_alignment not in GRID_ALIGNMENTS:
        raise ValueError(f"grid_alignment must be one of {GRID_ALIGNMENTS}, not {grid_alignment!r}")
    frame_duration = 1.0 / target_fps
    if grid_alignment == "centre":
        ideal_times, grid_info = _centred_grid(timestamps, global_start, global_end, frame_duration)
        log(f"  Output grid centred on the cameras (shifted {grid_info['grid_shift_s'] * 1e3:+.1f} ms; "
            f"cameras span {grid_info['camera_spread_ms']:.1f} ms)")
    else:
        num_ideal_frames = int(np.floor((global_end - global_start) / frame_duration)) + 1
        ideal_times = global_start + np.arange(num_ideal_frames) * frame_duration
        ideal_times = ideal_times[ideal_times <= global_end]
        grid_info = {"grid_alignment": "first_frame", "grid_shift_s": 0.0}
    num_ideal_frames = len(ideal_times)


    # -- 4. Locate raw video files ---------------------------------------------
    video_files: Dict[int, Path] = {}
    for cam_id in camera_ids:
        for ext in (".avi", ".mp4", ".mov"):
            video_path = raw_dir / f"camera_{cam_id}{ext}"
            if video_path.exists():
                video_files[cam_id] = video_path
                break
        if cam_id not in video_files:
            raise FileNotFoundError(f"Video file not found for camera {cam_id}")

    # -- 5. Video properties (resolution from first camera) --------------------
    ref_cam_id = camera_ids[0]
    cap_ref = cv2.VideoCapture(str(video_files[ref_cam_id]))
    if not cap_ref.isOpened():
        raise RuntimeError(f"Cannot open camera {ref_cam_id} video")

    width_out  = int(cap_ref.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_out = int(cap_ref.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_ref.release()


    # -- 6. Build frame mapping (nearest-neighbour in time) --------------------
    frame_maps: Dict[int, np.ndarray] = {}
    sync_metrics: Dict[int, Dict] = {}

    for cam_id in camera_ids:
        cam_times = timestamps[cam_id]
        nearest_indices = _find_nearest_frame_indices(ideal_times, cam_times)

        matched_times = cam_times[nearest_indices]
        time_diffs = np.abs(matched_times - ideal_times) * 1000  # → ms

        frame_maps[cam_id] = nearest_indices
        sync_metrics[cam_id] = {
            "time_diffs_ms": time_diffs,
            "mean_diff_ms":  float(np.mean(time_diffs)),
            "max_diff_ms":   float(np.max(time_diffs)),
            "rms_diff_ms":   float(np.sqrt(np.mean(time_diffs ** 2))),
            "p95_diff_ms":   float(np.percentile(time_diffs, 95)),
            "p99_diff_ms":   float(np.percentile(time_diffs, 99)),
        }

        bad_matches = np.sum(time_diffs > max_time_diff_ms)
        if bad_matches > 0:
            log(f"  ⚠ Camera {cam_id}: {bad_matches}/{len(time_diffs)} frames more than "
                f"{max_time_diff_ms:g} ms from the clock")

    # -- 7. Write synchronised videos ------------------------------------------
    captures: Dict[int, cv2.VideoCapture] = {}
    for cam_id in camera_ids:
        cap = cv2.VideoCapture(str(video_files[cam_id]))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for camera {cam_id}")
        captures[cam_id] = cap

    writers: Dict[int, cv2.VideoWriter] = {}
    output_paths: Dict[int, Path] = {}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for cam_id in camera_ids:
        output_path = out_dir / f"camera_{cam_id}_synchronized.mp4"
        writer = cv2.VideoWriter(
            str(output_path), fourcc, target_fps, (width_out, height_out),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open video writer for camera {cam_id}")
        writers[cam_id] = writer
        output_paths[cam_id] = output_path

    # -- 8. Process frames -----------------------------------------------------
    # Each video is read once, in order (seeking to every frame is ~10x slower)
    readers: Dict[int, Dict] = {cam_id: {"pos": -1, "frame": None} for cam_id in camera_ids}
    try:
        for frame_idx in range(num_ideal_frames):
            if progress_callback is not None:
                progress_callback(frame_idx, num_ideal_frames)
            elif frame_idx % 100 == 0:
                log(f"\r  Writing synchronised videos ... {100 * frame_idx / num_ideal_frames:3.0f}%",
                    end="", flush=True)

            for cam_id in camera_ids:
                src_idx = int(frame_maps[cam_id][frame_idx])
                ret, frame = _read_frame_sequential(captures[cam_id], readers[cam_id], src_idx)

                if not ret:
                    raise RuntimeError(
                        f"Failed to read frame {src_idx} from camera {cam_id} "
                        f"(frame {frame_idx}/{num_ideal_frames} in sync sequence)"
                    )

                if frame.shape[1] != width_out or frame.shape[0] != height_out:
                    frame = cv2.resize(frame, (width_out, height_out))

                writers[cam_id].write(frame)

        if progress_callback is None:
            log(f"\r  Writing synchronised videos ... done ({num_ideal_frames} frames)")

    finally:
        for cap in captures.values():
            cap.release()
        for writer in writers.values():
            writer.release()

    # -- 9. Save frame-mapping indices -----------------------------------------
    npz_path = out_dir / FRAME_MAPPINGS_NAME
    np.savez(
        npz_path,
        target_fps=target_fps,
        frame_count=num_ideal_frames,
        ideal_times=ideal_times,
        global_start=global_start,
        global_end=global_end,
        grid=json.dumps(grid_info),
        **{f"cam_{cid}_indices": frame_maps[cid] for cid in camera_ids},
    )

    # -- 9b. Time table (time.tsv / time.json) beside the frame mappings ------
    # A failure here must not lose the sync: it is logged and time_table is None
    try:
        clock_name, clock_source = recording_clock(trial_folder)
        columns, meta = build_time_table(
            ideal_times, frame_maps, timestamps, target_fps,
            global_start=global_start, global_end=global_end, grid=grid_info,
            dejitter={"applied": corrected_used, "cameras": corrections} if corrections else None,
            T0_clock_s=trigger_T0(trial_folder), clock_name=clock_name, clock_source=clock_source,
            source_files={"frame_mappings": Path(os.path.relpath(npz_path, trial_folder)).as_posix(),
                          "timestamps": [f"camera_{cid}_timestamps.npy" for cid in camera_ids]},
        )
        time_table_path, _ = write_time_table(out_dir, columns, meta)
        time_table = str(time_table_path)
    except Exception as e:
        log(f"  ⚠ Could not write the time table (time.tsv / time.json): {e}")
        time_table = None

    # -- 10. Verify output videos ----------------------------------------------
    output_check = verify_synced_videos(
        output_paths, expected_frames=num_ideal_frames,
        expected_fps=target_fps, expected_resolution=(width_out, height_out),
    )
    verification = output_check["per_camera"]
    for msg in output_check["problems"]:
        log(f"  ⚠ {msg}")

    log(f"  Videos saved to: {out_dir}")

    return {
        "trial_folder":        str(trial_folder),
        "sync_method":         "ideal_fps",
        "target_fps":          target_fps,
        "frame_count":         num_ideal_frames,
        "resolution":          (width_out, height_out),
        "camera_ids":          camera_ids,
        "ideal_times":         ideal_times,
        "global_start":        global_start,
        "global_end":          global_end,
        "grid":                grid_info,
        "duration":            global_end - global_start,
        "output_dir":          str(out_dir),
        "output_files":        {cid: str(output_paths[cid]) for cid in camera_ids},
        "frame_mappings":      frame_maps,
        "sync_metrics":        sync_metrics,
        "verification":        verification,
        "output_check":        output_check,
        "mapping_file":        str(npz_path),
        "time_table":          time_table,
        # timestamps used for synchronisation (corrected when the correction was applied)
        "timestamps_original": timestamps,
        "timestamps_raw":      timestamps_raw,
        "timestamps_corrected": corrected_used,
        "timestamp_correction": {cid: {k: v for k, v in c.items() if k not in ("corrected",)}
                                 for cid, c in corrections.items()},
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOTTING: SYNC REPORT
# ═══════════════════════════════════════════════════════════════════════════════
#
# One figure (sync_report.png): a PASSED / CAUTION verdict, whether dejittering was
# applied, each camera's time between frames against a perfect clock (raw and
# dejittered), the time between paired frames of each camera pair, lost frames, and
# notes. CAUTION if dejittering failed, inter-camera timing is above 20 ms (median), or
# the written videos don't match (frame count, duration, fps or resolution).

# Pastel camera colours as (line, light) pairs; hues follow camera_check.CAM_COLORS.
_CAM_PASTEL = [("#6F9FD8", "#C9DBF2"), ("#EE9D62", "#F8D6BD"), ("#5DB5A3", "#C3E5DD"),
               ("#A78BD4", "#DDD3F0"), ("#D6B04A", "#F1E1B2"), ("#DD879D", "#F3CDD7")]
_PAIR_PASTEL = ["#7FA3D9", "#E9A273", "#6FBCAB", "#AE97D8", "#D9B95E", "#E295A9"]
_STATUS_COLOURS = {"PASSED": ("#2F7D4F", "#D5EEDC"), "CAUTION": ("#9A5800", "#FBE5BF")}
_DOT = {"ok": "#5FB37C", "warn": "#E6A23C", "off": "#BDBDBD"}
_INK, _MUTED, _GRID = "#262626", "#6B6B6B", "#9E9E9E"

INTERCAM_MEDIAN_MS = 20.0    # CAUTION if paired frames of any camera pair are a median of more than this apart
LOST_PCT_NOTE = 0.1          # list a camera that lost more than this % of its frames (camera_check: lost_pct)
RATE_TOL = 0.005             # list a camera whose rate is more than 0.5 % off the target fps
_LAST_REPORT: Dict[int, plt.Figure] = {}


def _report_rc() -> Dict:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#4D4D4D", "axes.linewidth": 1.1,
        "axes.labelsize": 15, "axes.titlesize": 15, "axes.labelcolor": _INK,
        "xtick.labelsize": 13, "ytick.labelsize": 13,
        "xtick.color": "#4D4D4D", "ytick.color": "#4D4D4D",
        "legend.frameon": False, "legend.fontsize": 13,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    }


def _cam_colours(camera_ids: List[int]) -> Dict[int, Tuple[str, str]]:
    return {cid: _CAM_PASTEL[i % len(_CAM_PASTEL)] for i, cid in enumerate(camera_ids)}


def _summarise_sync(results: Dict) -> Dict:
    """Per-camera timing, lost frames, inter-camera pairing, cautions and the verdict."""
    import itertools

    target = float(results["target_fps"])
    P = 1.0 / target
    cams = list(results["camera_ids"])
    used = results["timestamps_original"]
    raw = results.get("timestamps_raw") or used
    corr = results.get("timestamp_correction") or {}
    used_corrected = bool(results.get("timestamps_corrected"))

    per = {}
    for cid in cams:
        t = np.asarray(raw[cid], dtype=float)
        c = corr.get(cid) or corr.get(str(cid)) or {}
        if c.get("applied"):   # lost frames are the jumps in the dejittered frame numbers
            jumps = np.diff(np.asarray(c["frame_numbers"]))
            idx = np.where(jumps > 1)[0] + 1
            lost = (jumps[idx - 1] - 1).astype(int)
            rate = float(c["rate_hz"])
        else:
            idx, lost = np.array([], dtype=int), np.array([], dtype=int)
            rate = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else float("nan")
        n_lost = int(lost.sum())
        per[cid] = dict(t_raw=t, t_used=np.asarray(used[cid], dtype=float), applied=bool(c.get("applied")),
                        drop_t=t[idx], drop_n=lost, n_lost=n_lost,
                        lost_pct=100.0 * n_lost / max(len(t) + n_lost, 1), rate=float(rate),
                        shift_ms=c.get("typical_shift_ms"), reason=c.get("reason", ""))

    maps = results["frame_mappings"]
    pairs = []
    for a, b in itertools.combinations(cams, 2):
        ta = per[a]["t_used"][np.asarray(maps[a], dtype=int)]
        tb = per[b]["t_used"][np.asarray(maps[b], dtype=int)]
        ms = np.abs(ta - tb) * 1e3
        med = float(np.median(ms))
        lo, hi = np.percentile(ms, [2.5, 97.5])
        out_pct = 100.0 * float(np.mean(ms - med > 2 * np.std(ms))) if np.std(ms) > 0 else 0.0
        pairs.append(dict(a=a, b=b, ms=ms, median=med, lo=float(lo), hi=float(hi), outlier_pct=out_pct))

    # -- dejittering status (one row at the top) --------------------------------
    if not corr:
        dejitter = ("off", "Dejittering switched off: raw timestamps used")
    elif used_corrected:
        typ = np.median([per[c]["shift_ms"] or 0.0 for c in cams])
        dejitter = ("ok", f"Dejittering applied to all cameras: USB delay removed ({typ:.0f} ms typical)")
    else:
        bad = [str(c) for c in cams if not per[c]["applied"]]
        dejitter = ("warn", f"Dejittering not applied (camera {', '.join(bad)}): raw timestamps used")

    # -- things to be cautious about ----------------------------------------------
    cautions: List[str] = []
    for p in pairs:
        if p["median"] > INTERCAM_MEDIAN_MS:
            cautions.append(f"Cameras {p['a']} and {p['b']}: paired frames are {p['median']:.1f} ms apart "
                            f"(median), above {INTERCAM_MEDIAN_MS:g} ms")
    if dejitter[0] == "warn":
        bad = [c for c in cams if not per[c]["applied"]]
        cautions.append(f"Camera {', '.join(map(str, bad))}: timestamps don't fit a steady clock, so they "
                        f"keep up to 1 frame of USB delay and lost frames can't be counted")
    for c in cams:
        if per[c]["lost_pct"] > LOST_PCT_NOTE:
            n_l = per[c]["n_lost"]
            cautions.append(f"Camera {c} lost {n_l} frame{'s' if n_l != 1 else ''} "
                            f"({per[c]['lost_pct']:.2f}%); each is filled with the nearest frame")
    off = [c for c in cams if np.isfinite(per[c]["rate"]) and abs(per[c]["rate"] / target - 1) > RATE_TOL]
    groups: List[List[int]] = []          # cameras at the same rate share one line
    for c in off:
        g = next((g for g in groups if abs(per[g[0]]["rate"] - per[c]["rate"]) < 0.05), None)
        g.append(c) if g else groups.append([c])
    for g in groups:
        r = float(np.mean([per[c]["rate"] for c in g]))
        n_every = max(2, int(round(1.0 / abs(1.0 - r / target))))
        who = f"Camera {g[0]} runs" if len(g) == 1 else f"Cameras {', '.join(map(str, g))} run"
        cautions.append(f"{who} at {r:.2f} Hz, not {target:g} fps: about 1 frame in {n_every} is "
                        f"{'repeated' if r < target else 'skipped'}")
    out_problems: List[str] = []
    oc = results.get("output_check")
    if oc is not None:
        out_problems = list(oc.get("problems", []))
    else:                                   # results saved before output_check existed
        ver = results.get("verification") or {}
        if ver and not all(v.get("matches_ideal", True) for v in ver.values()):
            out_problems = ["Output videos have different frame counts"]
    cautions += out_problems

    caution = (any(p["median"] > INTERCAM_MEDIAN_MS for p in pairs) or dejitter[0] == "warn"
               or bool(out_problems))
    verdict = "CAUTION" if caution else "PASSED"
    return dict(target=target, P=P, cams=cams, per=per, pairs=pairs, dejitter=dejitter,
                cautions=cautions, verdict=verdict, used_corrected=used_corrected)


def _sync_report_figure(results: Dict, title: str, folder: str = "") -> Tuple[plt.Figure, Dict]:
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory

    s = _summarise_sync(results)
    cams, per, P, target = s["cams"], s["per"], s["P"], s["target"]
    n, colours = len(cams), _cam_colours(cams)
    t0 = min(per[c]["t_raw"][0] for c in cams)
    dur = max(per[c]["t_raw"][-1] for c in cams) - t0
    unit, ulab = (60.0, "min") if dur > 180 else (1.0, "s")
    dur_txt = f"{dur / 60:.1f} min" if dur > 180 else f"{dur:.1f} s"
    P_ms = 1000.0 * P

    # -- layout in inches --------------------------------------------------------
    W = 17.0
    xL, xRm = 1.25, 0.55
    wA = W - xL - xRm
    strip_h, strip_gap = 1.45, 0.62
    y_dj = 2.05                                     # dejittering row
    y_sA = 2.85                                     # section A heading
    y_A = y_sA + 0.95                               # top of first camera strip
    y_sB = y_A + n * (strip_h + strip_gap) - strip_gap + 1.55   # section B/C headings
    y_B = y_sB + 0.6
    hB = max(3.3, 0.5 * n + 1.2)
    y_sD = y_B + hB + 1.35                          # notes
    n_notes = max(1, len(s["cautions"]))
    H = y_sD + 0.55 + 0.42 * n_notes + 0.45
    fig = plt.figure(figsize=(W, H))
    fx = lambda v: v / W
    fy = lambda v: 1 - v / H

    def heading(x, y, text):
        fig.text(fx(x), fy(y), text, fontsize=17, fontweight="bold", color=_INK, va="center")

    # -- header ------------------------------------------------------------------
    fg, bg = _STATUS_COLOURS[s["verdict"]]
    fig.text(fx(0.5), fy(0.78), f" {s['verdict']} ", fontsize=30, fontweight="bold", color=fg, va="center",
             bbox=dict(boxstyle="round,pad=0.45", fc=bg, ec="none"))
    fig.text(fx(3.3), fy(0.62), "Synchronisation report", fontsize=22, fontweight="bold", color=_INK, va="center")
    fig.text(fx(3.3), fy(1.0), f"{title}   ·   {n} camera{'s' if n != 1 else ''}   ·   "
             f"{target:g} fps   ·   {dur_txt}", fontsize=14, color=_MUTED, va="center")
    if folder:
        fig.text(fx(3.3), fy(1.33), folder, fontsize=12, color=_MUTED, va="center")
    state, dj_text = s["dejitter"]
    fig.text(fx(0.55), fy(y_dj), "●", fontsize=15, color=_DOT[state], va="center")
    fig.text(fx(0.85), fy(y_dj), dj_text, fontsize=15, color=_INK, va="center")

    # -- A: time between frames vs a perfect clock ------------------------------
    heading(xL - 0.05, y_sA, f"Time between frames vs a perfect {target:g} Hz clock")
    handles = [Line2D([], [], lw=1.4, ls=(0, (4, 3)), color=_GRID, label=f"Perfect clock ({P_ms:.1f} ms)"),
               Line2D([], [], ls="", marker="o", ms=7, color=colours[cams[0]][1], label="Raw")]
    if s["used_corrected"]:
        handles.append(Line2D([], [], lw=2.6, color=colours[cams[0]][0], label="Dejittered"))
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(fx(W - xRm), fy(y_sA)),
               ncol=len(handles), handletextpad=0.5, columnspacing=1.8)

    xmax = dur / unit
    rng = np.random.default_rng(0)
    for i, cid in enumerate(cams):
        pc, (line, light) = per[cid], colours[cid]
        top = y_A + i * (strip_h + strip_gap)
        ax = fig.add_axes([fx(xL), fy(top + strip_h), fx(wA), strip_h / H])
        d_raw = np.diff(pc["t_raw"]) * 1e3
        x_raw = (pc["t_raw"][1:] - t0) / unit
        cap = 4.0 * P_ms
        hi = min(cap, max(2.4 * P_ms, float(np.max(d_raw)) * 1.08 if len(d_raw) else 0.0))
        ax.axhline(P_ms, color=_GRID, lw=1.4, ls=(0, (4, 3)), zorder=1)
        # every long interval is drawn; the ordinary ones are thinned out on long recordings
        big = d_raw > 1.5 * np.median(d_raw)
        keep = big.copy()
        small = np.where(~big)[0]
        if len(small) > 3000:
            small = rng.choice(small, 3000, replace=False)
        keep[small] = True
        inside = keep & (d_raw <= hi)
        ax.scatter(x_raw[inside], d_raw[inside], s=14, lw=0, color=light, zorder=2, rasterized=True)
        over = keep & (d_raw > hi)
        if over.any():
            ax.scatter(x_raw[over], np.full(over.sum(), hi), marker="^", s=40, lw=0, color=light,
                       zorder=2, clip_on=False)
        if s["used_corrected"]:
            d_cor = np.diff(pc["t_used"]) * 1e3
            ax.plot(x_raw, np.minimum(d_cor, hi), color=line, lw=2.4, zorder=3, solid_capstyle="round")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, hi)
        ax.set_ylabel("ms")
        ax.yaxis.grid(True, color="#EEEEEE", lw=1)
        ax.set_axisbelow(True)
        if i < n - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(f"Time ({ulab})")
        ax.set_title(f"Camera {cid}", loc="left", fontweight="bold", color=_INK, pad=6)
        ax.set_title(f"{pc['rate']:.2f} Hz", loc="right", fontsize=13, color=_MUTED, pad=6)

    # -- B: inter-camera timing (boxplot + dots) -------------------------------
    wB = 6.3
    heading(xL - 0.05, y_sB, "Inter-camera timing")
    axr = fig.add_axes([fx(xL), fy(y_B + hB), fx(wB), hB / H])
    pairs = s["pairs"]
    if pairs:
        rng = np.random.default_rng(0)
        shown_max = 0.0
        for j, p in enumerate(pairs):
            col = _PAIR_PASTEL[j % len(_PAIR_PASTEL)]
            v = p["ms"]
            bp = axr.boxplot([v], positions=[j], widths=0.55, whis=(5, 95), showfliers=False,
                             patch_artist=True, medianprops=dict(color=col, lw=2.6),
                             boxprops=dict(facecolor=col, alpha=0.28, edgecolor=col, lw=1.6),
                             whiskerprops=dict(color=col, lw=1.6), capprops=dict(color=col, lw=1.6))
            for b in bp["boxes"]:              # keep the edge opaque, fill transparent
                b.set_edgecolor(col)
                b.set_alpha(None)
                b.set_facecolor(matplotlib.colors.to_rgba(col, 0.22))
            keep = np.abs(v - np.median(v)) <= 2 * np.std(v) if np.std(v) > 0 else np.ones(len(v), bool)
            d = v[keep]
            if len(d) > 1500:
                d = rng.choice(d, 1500, replace=False)
            axr.scatter(j + rng.uniform(-0.2, 0.2, len(d)), d, s=10, lw=0, color=col, alpha=0.55,
                        zorder=3, rasterized=True)
            shown_max = max(shown_max, float(d.max()) if len(d) else 0.0,
                            float(np.percentile(v, 95)))
        # Label style by how much room each box has: 1-3 pairs "median 8.3 ms";
        # 4-6 pairs stacked; 7+ pairs (e.g. 5 cameras = 10 pairs) just the number,
        # with "median, ms" said once beside the heading.
        many = len(pairs) > 3
        compact = len(pairs) > 6
        top_y = max(shown_max * (1.18 if compact else 1.32 if many else 1.22), 5.0)
        for j, p in enumerate(pairs):
            lab = (f"{p['median']:.1f}" if compact else
                   f"median\n{p['median']:.1f} ms" if many else f"median {p['median']:.1f} ms")
            axr.text(j, top_y * 0.985, lab, ha="center", va="top", fontsize=12 if compact else 13,
                     fontweight="bold", color=_INK, linespacing=1.15)
        if compact:
            fig.text(fx(xL + 3.0), fy(y_sB), "numbers above the boxes: median, ms", fontsize=12,
                     color=_MUTED, va="center")
        axr.set_ylim(0, top_y)
        half, mid = max(len(pairs), 3) / 2, (len(pairs) - 1) / 2   # same box width for 1-3 pairs
        axr.set_xlim(mid - half + 0.1, mid + half - 0.1)
        axr.set_xticks(range(len(pairs)))
        if compact:
            axr.set_xticklabels([f"{p['a']}–{p['b']}" for p in pairs], fontsize=12)
            axr.set_xlabel("Camera pair")
        else:
            axr.set_xticklabels([f"Cam {p['a']}–{p['b']}" for p in pairs])
        axr.set_ylabel("Milliseconds")
        axr.yaxis.grid(True, color="#E6E6E6", lw=1)
        axr.set_axisbelow(True)
        axr.tick_params(axis="x", length=0)
    else:
        axr.axis("off")
        axr.text(0.5, 0.5, "Only one camera", ha="center", va="center", fontsize=14, color=_MUTED,
                 transform=axr.transAxes)

    # -- C: lost frames ----------------------------------------------------------
    xC = xL + wB + 1.6
    wC = W - xC - 2.6
    heading(xC - 0.05, y_sB, "Lost frames")
    axd = fig.add_axes([fx(xC + 0.9), fy(y_B + hB), fx(wC - 0.9), hB / H])
    trans = blended_transform_factory(axd.transAxes, axd.transData)
    xmax = dur / unit
    for i, cid in enumerate(cams):
        pc, (line, light) = per[cid], colours[cid]
        y = n - 1 - i
        axd.plot([0, xmax], [y, y], color=light, lw=3, solid_capstyle="round", zorder=1)
        if not pc["applied"]:
            lab, lc = "not counted", _MUTED
        elif pc["n_lost"]:
            sizes = 70 * (1 + np.log2(pc["drop_n"]))
            axd.scatter((pc["drop_t"] - t0) / unit, np.full(len(sizes), y), s=sizes, color=line,
                        edgecolor="white", lw=1.2, zorder=3)
            pct = "<0.01" if pc["lost_pct"] < 0.01 else f"{pc['lost_pct']:.2f}"
            lab, lc = f"{pc['n_lost']} lost ({pct}%)", _INK
        else:
            lab, lc = "none lost", _MUTED
        axd.text(1.02, y, lab, transform=trans, va="center", fontsize=13, color=lc)
    axd.set_xlim(0, xmax)
    axd.set_ylim(-0.6, n - 0.4)
    axd.set_yticks(range(n))
    axd.set_yticklabels([f"Camera {c}" for c in reversed(cams)])
    axd.spines["left"].set_visible(False)
    axd.tick_params(axis="y", length=0)
    axd.xaxis.grid(True, color="#EEEEEE", lw=1)
    axd.set_axisbelow(True)
    axd.set_xlabel(f"Time ({ulab})")

    # -- D: notes ----------------------------------------------------------------
    heading(0.55, y_sD, "Notes")
    if s["cautions"]:
        for i, txt in enumerate(s["cautions"]):
            y = y_sD + 0.55 + 0.42 * i
            fig.text(fx(0.55), fy(y), "●", fontsize=13, color=_DOT["warn"], va="center")
            fig.text(fx(0.85), fy(y), txt, fontsize=14, color=_INK, va="center")
    else:
        fig.text(fx(0.55), fy(y_sD + 0.55), "●", fontsize=13, color=_DOT["ok"], va="center")
        fig.text(fx(0.85), fy(y_sD + 0.55), "Nothing to flag", fontsize=14, color=_INK, va="center")
    return fig, s


def print_sync_summary(results: Dict, png_path: Optional[str] = None) -> None:
    """Print the synchronisation summary (verdict, dejittering, inter-camera timing,
    lost frames and notes) to the terminal. Same content as ``sync_report.png``."""
    s = _summarise_sync(results)
    cams, per = s["cams"], s["per"]
    t0 = min(per[c]["t_raw"][0] for c in cams)
    dur = max(per[c]["t_raw"][-1] for c in cams) - t0
    dur_txt = f"{dur / 60:.1f} min" if dur > 180 else f"{dur:.1f} s"
    folder = Path(results.get("trial_folder", "."))
    rule = "─" * 64
    mark = {"ok": "✓", "warn": "⚠", "off": "·"}

    lines = ["", rule, f"  Synchronisation {s['verdict']}",
             f"  {folder.name}  ·  {len(cams)} cameras  ·  {s['target']:g} fps  ·  {dur_txt}",
             f"  {folder.resolve()}", rule, ""]

    state, text = s["dejitter"]
    lines.append(f"  Dejittering")
    if state == "ok":
        lines.append(f"    {mark[state]} Applied to all cameras. USB delay removed:")
        for c in cams:
            lines.append(f"      Camera {c}   {per[c]['shift_ms']:4.0f} ms typical")
    else:
        lines.append(f"    {mark[state]} {text.replace('Dejittering ', '').capitalize()}")
    lines.append("")

    if s["pairs"]:
        src = "" if s["used_corrected"] else ", raw timestamps"
        lines.append(f"  Inter-camera timing{src} (ms between paired frames)")
        lines.append(f"    {'Pair':<10}{'Median':>8}{'95% interval':>18}{'Outliers':>11}")
        for p in s["pairs"]:
            pair = f"Cam {p['a']}–{p['b']}"
            ci = f"{p['lo']:.1f} – {p['hi']:.1f}"
            lines.append(f"    {pair:<10}{p['median']:>8.1f}{ci:>18}{p['outlier_pct']:>10.1f}%")
        lines.append("")

    lines.append("  Lost frames")
    for c in cams:
        pc = per[c]
        if not pc["applied"]:
            val = "not counted"
        elif pc["n_lost"]:
            when = ", ".join(f"{t - t0:.1f} s" for t in pc["drop_t"][:6]) + (" …" if len(pc["drop_t"]) > 6 else "")
            val = f"{pc['n_lost']:>4}  ({pc['lost_pct']:.2f}%)  at {when}"
        else:
            val = f"{0:>4}"
        lines.append(f"    Camera {c}  {val}")
    lines.append("")

    lines.append("  Notes")
    if s["cautions"]:
        lines += [f"    ⚠ {txt}" for txt in s["cautions"]]
    else:
        lines.append("    ✓ Nothing to flag")
    if png_path:
        lines += ["", f"  Report: {png_path}"]
    lines += [rule, ""]
    print("\n".join(lines))


def plot_sync_results(
    results: Dict,
    trial_folder: str,
    figsize: Optional[Tuple[int, int]] = None,
    save_plots: bool = True,
    show_plots: bool = True,
    verbose: bool = True,
) -> Dict:
    """Make the synchronisation report figure (``sync_report.png``).

    The verdict at the top is **PASSED** or **CAUTION**: CAUTION if dejittering
    could not be applied, the paired frames of any camera pair are a median of
    more than 20 ms apart, or the written videos don't match (frame count,
    duration, fps or resolution; see :func:`verify_synced_videos`). The header shows the trial folder, and a row below says
    whether dejittering was applied.

    Panels: each camera's time between frames vs a perfect clock at ``target_fps``
    (raw and dejittered); time between paired frames of each camera pair
    (boxplot); and when frames were lost, per camera. Notes at the bottom list
    anything to check (dejittering not applied, more than 0.1 % of frames lost, a
    camera rate more than 0.5 % off ``target_fps``, output videos of different
    lengths, or the inter-camera timing above).

    Parameters
    ----------
    results : dict
        Output of :func:`synchronize_videos_to_ideal_fps`.
    trial_folder : str
        Trial directory. The PNG goes to ``qc/`` inside the sync output folder
        (``<trial_folder>/sync/qc/`` by default).
    figsize : ignored
        Kept for backwards compatibility; the size adapts to the number of cameras.
    save_plots, show_plots : bool
        Save the PNG / call ``plt.show()``.
    verbose : bool
        Print the summary to the terminal (default True); see :func:`print_sync_summary`.

    Returns
    -------
    figs : dict
        ``{'main': <Figure>}``. The verdict, dejittering status and cautions are
        also stored in ``results['sync_report']``.
    """
    trial_folder = Path(trial_folder)
    with plt.rc_context(_report_rc()):
        fig, s = _sync_report_figure(results, trial_folder.name, str(trial_folder.resolve()))
        results["sync_report"] = {"verdict": s["verdict"], "dejittered": s["dejitter"][0] == "ok",
                                  "cautions": list(s["cautions"]),
                                  "pairs": [{k: p[k] for k in ("a", "b", "median", "lo", "hi", "outlier_pct")}
                                            for p in s["pairs"]],
                                  "lost_frames": {c: s["per"][c]["n_lost"] if s["per"][c]["applied"] else None
                                                  for c in s["cams"]}}
        _LAST_REPORT.clear()
        _LAST_REPORT[id(results)] = fig

        if save_plots:
            plot_dir = Path(results.get("output_dir", sync_dir(trial_folder))) / QC_DIRNAME
            plot_dir.mkdir(parents=True, exist_ok=True)
            png_path = plot_dir / "sync_report.png"
            fig.savefig(png_path, dpi=150)
            results["sync_report"]["png"] = str(png_path)
        if verbose:
            png = results["sync_report"].get("png")
            print_sync_summary(results, str(Path(png).resolve()) if png else None)
    if show_plots:
        plt.show()
    return {"main": fig}


def plot_sync_summary_stats(
    results: Dict,
    trial_folder: str,
    save_plots: bool = True,
) -> plt.Figure:
    """Deprecated: the summary is now part of :func:`plot_sync_results` (``sync_report.png``).

    Returns that report figure (made without saving if it doesn't exist yet).
    """
    fig = _LAST_REPORT.get(id(results))
    if fig is None:
        fig = plot_sync_results(results, trial_folder, save_plots=False, show_plots=False, verbose=False)["main"]
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  CONVENIENCE WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════

def vid_sync(
    trial_folder: str,
    target_fps: float = 30.0,
    raw_videos_subdir: str = "raw_videos",
    out_subdir: str = SYNC_DIRNAME,
    max_time_diff_ms: float = 100.0,
    progress_callback=None,
    figsize: Tuple[int, int] = (16, 12),
    save_plots: bool = True,
    show_plots: bool = True,
    correct_timestamps: bool = True,
    verbose: bool = True,
    grid_alignment: str = "centre",
) -> Tuple[Dict, Dict]:
    """One-call entry point: synchronise videos **and** generate all plots.

    This simply calls :func:`synchronize_videos_to_ideal_fps` followed by
    :func:`plot_sync_results` (the ``sync_report.png`` figure), returning
    everything in a neat bundle.

    Parameters
    ----------
    trial_folder : str
        Path to the trial directory.
    target_fps : float
        Desired output FPS (default 30).
    raw_videos_subdir, out_subdir, max_time_diff_ms, progress_callback, correct_timestamps, grid_alignment
        Forwarded to :func:`synchronize_videos_to_ideal_fps`.
    figsize, save_plots, show_plots
        Forwarded to :func:`plot_sync_results`.
    verbose : bool
        Print progress and the synchronisation summary (default True).

    Returns
    -------
    results : dict
        Synchronisation results (metrics, paths, mappings, etc.).
    figs : dict
        ``{'main': <Figure>, 'summary': <same Figure>}``; the PASSED / CAUTION
        verdict is in ``results['sync_report']``.

    Example
    -------
    >>> from camkit3d.sync import vid_sync
    >>> results, figs = vid_sync("./recordings/2026-02-04_12-00-00",
    ...                           target_fps=30.0)
    """
    results = synchronize_videos_to_ideal_fps(
        trial_folder=trial_folder,
        target_fps=target_fps,
        raw_videos_subdir=raw_videos_subdir,
        out_subdir=out_subdir,
        max_time_diff_ms=max_time_diff_ms,
        progress_callback=progress_callback,
        correct_timestamps=correct_timestamps,
        verbose=verbose,
        grid_alignment=grid_alignment,
    )

    figs = plot_sync_results(
        results=results,
        trial_folder=trial_folder,
        figsize=figsize,
        save_plots=save_plots,
        show_plots=show_plots,
        verbose=verbose,
    )

    figs["summary"] = figs["main"]          # kept for backwards compatibility

    return results, figs


# ═══════════════════════════════════════════════════════════════════════════════
#  TILED REVIEW VIDEO
# ═══════════════════════════════════════════════════════════════════════════════

def save_synced_videos_tiled(
    trial_folder: str,
    synced_subdir: Optional[str] = None,
    out_name: str = "synchronized_tiled.mp4",
    max_cols: int = 3,
    max_width: int = 1920,
    pad_px: int = 6,
    pad_value: int = 0,
    font_scale: float = 0.9,
    thickness: int = 2,
) -> Path:
    """Tile all synchronised camera feeds into a single side-by-side review video.

    After synchronisation every camera has the same number of frames at the
    same FPS.  This function composites them into a grid layout (up to
    *max_cols* per row, wrapping to new rows as needed) so you can visually
    confirm that all views are in sync.

    Each cell is letterboxed to the largest camera resolution and labelled
    with the camera ID and frame number.  The final grid is optionally
    downscaled so its width does not exceed *max_width*.

    Codec selection tries H.264 (``avc1`` → ``H264``) and falls back to
    ``mp4v`` if neither is available.

    Parameters
    ----------
    trial_folder : str
        Path to the trial directory.
    synced_subdir : str, optional
        Subdirectory containing the synchronised MP4 files. By default
        ``sync/``, or ``synchronized_videos/`` for older trials.
    out_name : str
        Filename for the tiled output video, written to ``qc/`` inside the
        folder the videos came from.
    max_cols : int
        Maximum number of cameras per row in the grid.
    max_width : int
        If the grid is wider than this (in pixels) it will be proportionally
        downscaled.
    pad_px : int
        Padding in pixels between grid cells.
    pad_value : int
        Pixel intensity for padding / letterbox bars (0 = black).
    font_scale, thickness : float, int
        OpenCV ``putText`` parameters for the overlay label.

    Returns
    -------
    out_path : pathlib.Path
        Path to the written tiled video.
    """
    trial_folder = Path(trial_folder)
    synced_dir = find_sync_videos_dir(trial_folder) if synced_subdir is None else trial_folder / synced_subdir
    out_path = synced_dir / QC_DIRNAME / out_name

    videos = sorted(synced_dir.glob("camera_*_synchronized.mp4"))
    if not videos:
        raise FileNotFoundError(f"No synchronized videos found in {synced_dir}")
    out_path.parent.mkdir(exist_ok=True)

    caps = []
    cam_ids = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {v}")
        caps.append(cap)
        cam_ids.append(int(v.stem.split("_")[1]))

    # -- Sanity checks ---------------------------------------------------------
    frame_counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in caps]
    if len(set(frame_counts)) != 1:
        raise ValueError(
            f"Frame count mismatch: {dict(zip(cam_ids, frame_counts))}"
        )

    fps = caps[0].get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = frame_counts[0]

    # -- Grid geometry ---------------------------------------------------------
    cell_w = max(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) for cap in caps)
    cell_h = max(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) for cap in caps)

    n = len(caps)
    cols = min(max_cols, n)
    rows = math.ceil(n / cols)

    grid_w = cols * cell_w + (cols - 1) * pad_px
    grid_h = rows * cell_h + (rows - 1) * pad_px

    scale = 1.0
    if max_width and grid_w > max_width:
        scale = max_width / grid_w

    out_w = int(round(grid_w * scale))
    out_h = int(round(grid_h * scale))

    # -- Codec selection -------------------------------------------------------
    def _make_writer(codec: str) -> cv2.VideoWriter:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        return cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

    writer = _make_writer("avc1")
    if not writer.isOpened():
        writer = _make_writer("H264")
    if not writer.isOpened():
        writer = _make_writer("mp4v")
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")

    print("Writing tiled video:")
    print(f"  cameras: {cam_ids}")
    print(f"  videos:  {n} -> grid {rows}x{cols}")
    print(f"  frames:  {n_frames}")
    print(f"  fps:     {fps:.2f}")
    print(f"  cell:    {cell_w}x{cell_h} px")
    print(f"  output:  {out_path}")

    for cap in caps:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # -- Write frames ----------------------------------------------------------
    for i in range(n_frames):
        canvas = np.full((grid_h, grid_w, 3), pad_value, dtype=np.uint8)

        for idx, (cam_id, cap) in enumerate(zip(cam_ids, caps)):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(
                    f"Failed reading frame {i} from camera {cam_id}"
                )

            # Letterbox into cell
            fh, fw = frame.shape[:2]
            s = min(cell_w / fw, cell_h / fh)
            new_w, new_h = int(round(fw * s)), int(round(fh * s))
            resized = cv2.resize(
                frame, (new_w, new_h), interpolation=cv2.INTER_AREA
            )

            cell = np.full((cell_h, cell_w, 3), pad_value, dtype=np.uint8)
            y0 = (cell_h - new_h) // 2
            x0 = (cell_w - new_w) // 2
            cell[y0 : y0 + new_h, x0 : x0 + new_w] = resized

            cv2.putText(
                cell, f"Cam {cam_id} | frame {i}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0),
                thickness, cv2.LINE_AA,
            )

            r, c = idx // cols, idx % cols
            top  = r * (cell_h + pad_px)
            left = c * (cell_w + pad_px)
            canvas[top : top + cell_h, left : left + cell_w] = cell

        if scale != 1.0:
            canvas = cv2.resize(
                canvas, (out_w, out_h), interpolation=cv2.INTER_AREA
            )

        writer.write(canvas)

    # -- Cleanup ---------------------------------------------------------------
    writer.release()
    for cap in caps:
        cap.release()

    print("Done ✅")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI USAGE
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Change this to your trial folder
    trial_dir = "./recordings/2026-02-04_12-00-00"

    results, figs = vid_sync(
        trial_folder=trial_dir,
        target_fps=30.0,
        max_time_diff_ms=50.0,
    )

    # Print per-camera metrics
    print("\nSynchronization metrics:")
    for cam_id, metrics in results["sync_metrics"].items():
        print(f"\nCamera {cam_id} vs Ideal {results['target_fps']} FPS:")
        print(f"  Mean time difference: {metrics['mean_diff_ms']:.2f} ms")
        print(f"  RMS time difference:  {metrics['rms_diff_ms']:.2f} ms")
        print(f"  Max time difference:  {metrics['max_diff_ms']:.2f} ms")

    # Create tiled review video
    tiled_path = save_synced_videos_tiled(trial_dir)
    print(f"\nTiled video: {tiled_path}")