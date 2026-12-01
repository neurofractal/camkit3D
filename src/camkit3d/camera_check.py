"""Pre-recording check of a multi-camera setup for CamKit3D.

Before a motion-capture session it is worth knowing whether the cameras, USB
connections and computer can deliver what the pipeline assumes: identical
cameras running at a steady, known frame rate, with no lost frames and with
timestamps precise enough to align the views. This module makes a short test
recording at each of several resolutions with the real CamKit3D recorder.

The function prints a terminal summary plus a self-contained interactive HTML 
report (and JSON file) with a verdict per resolution and more general 
recommendations.

Quick-start (command line):

    camkit3d-camera-check --cams 0 1 2
    camkit3d-camera-check --cams 0 1 2 --fps 30.0 --resolutions 1280x720 1024x576
    camkit3d-camera-check --simulate all          # example reports, no cameras needed

or from Python:

    from camkit3d.camera_check import run_camera_test
    report = run_camera_test(cams=[0, 1, 2], fps=30.0)

The test videos are deleted afterwards unless ``--keep-videos`` is given.

Dependencies: numpy, scipy, opencv-python, tqdm

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════════════════════
#  THRESHOLDS AND CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════
# Pass / warning limits per check: (pass if <= first, warning if <= second, else fail).
TH = {
    "rate_deficit_pct": (1.0, 5.0),      # effective rate below nominal: pass <=1 %, warn <=5 %, else fail
    "rate_sd_fps": (0.3, 1.0),           # SD of the 5-s frame rate over time
    "lost_pct": (0.1, 1.0),              # frames really lost (stalls + off-rhythm gaps), % of frames
    "loop_behind_frac": (0.05, 0.20),    # fraction of grab() calls that found a frame already waiting
    "jitter_ms": (5.0, 12.0),            # SD of inter-camera offset (detrended)
    "drift_ms_per_min": (5.0, 30.0),     # how fast two cameras' clocks drift apart
}
GAP_FACTOR, STALL_FACTOR = 1.5, 2.5      # interval / nominal period above which it is a gap / stall
# Camera colours. The first three remain distinguishable under protan, deutan and tritan
# simulation (OKLab dE >= 11) and avoid the accent and status hues.
CAM_COLORS = ["#1d4ed8", "#ea580c", "#0d9488", "#7c3aed", "#ca8a04", "#111827"]           # light mode
CAM_COLORS_DARK = ["#5b8cff", "#fb7a2c", "#2dd4bf", "#a78bfa", "#facc15", "#e5e7eb"]      # dark mode

# Check statuses, most to least severe. "note" is a pass with something worth knowing (shown as an
# amber PASS); "warn" is a problem that may affect the data.
SEVERITY = ("fail", "warn", "note", "pass", "info")


# ═══════════════════════════════════════════════════════════════════════════════
#  TERMINAL OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════
def _supports_color() -> bool:
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return False
    if os.name == "nt":
        os.system("")  # enables ANSI escape handling in Windows 10+ consoles
    return True


_COLOR = _supports_color()
_UTF = (sys.stdout.encoding or "").lower().startswith("utf")
ICON = {"pass": "✔" if _UTF else "OK", "note": "✔" if _UTF else "OK", "warn": "⚠" if _UTF else "!!",
        "fail": "✖" if _UTF else "XX", "info": "ℹ" if _UTF else "i", "tip": "➜" if _UTF else "->"}


def _c(text, code):
    return f"\033[{code}m{text}\033[0m" if _COLOR else str(text)


def say_head(t):
    print("\n" + _c(f"━━ {t} " + "━" * max(3, 70 - len(t)) if _UTF else f"== {t} ==", "1;35"))


def say(status, text):
    code = {"pass": "32", "note": "33", "warn": "33", "fail": "31", "info": "36", "tip": "35"}[status]
    print(f"  {_c(ICON[status], '1;' + code)} {text}")


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class CameraRun:
    cam_id: int
    t: np.ndarray                         # per-frame timestamps (s), one per saved frame
    info: dict                            # backend, width, height, fps_reported, fourcc, name
    video_frames: Optional[int] = None    # frames actually in the video file
    n_queue_full: int = 0                 # frames dropped because the disk writer fell behind
    grab_wait_ms: Optional[np.ndarray] = None


@dataclass
class ResolutionRun:
    width: int
    height: int
    fps: float
    duration_s: float
    cams: List[CameraRun] = field(default_factory=list)
    failed_cams: List[int] = field(default_factory=list)     # could not be opened
    silent_cams: List[int] = field(default_factory=list)     # opened, but delivered no frames

    @property
    def label(self):
        return f"{self.width}x{self.height}"


# ═══════════════════════════════════════════════════════════════════════════════
#  SUPPORTED RESOLUTIONS
# ═══════════════════════════════════════════════════════════════════════════════
CANDIDATE_SIZES = [(3840, 2160), (2560, 1440), (1920, 1080), (1600, 900), (1280, 960), (1280, 720), (1024, 576),
                   (960, 540), (848, 480), (800, 600), (640, 480), (640, 360)]
PREFERRED_SIZES = [(1920, 1080), (1280, 720), (1024, 576), (640, 480)]   # tested when supported


def probe_supported_resolutions(cam: int, candidates=CANDIDATE_SIZES) -> List[Tuple[int, int]]:
    """Return the frame sizes a camera actually delivers.

    OpenCV cannot list a camera's modes portably, but every backend falls back to
    another size when the requested one is unsupported, so each candidate is requested
    and kept only if a frame of that size comes back.

    Parameters
    ----------
    cam : int
        Camera index.
    candidates : list of (int, int)
        (width, height) sizes to try.

    Returns
    -------
    list of (int, int)
        Supported sizes, in the order tried.
    """
    supported = []
    for w, h in tqdm(candidates, desc=f"  Probing camera {cam}", ncols=90, leave=False,
                     bar_format="  {desc}: {n}/{total} sizes"):
        cap = cv2.VideoCapture(cam)
        if not cap.isOpened():
            cap.release()
            break
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        f = None
        for _ in range(4):
            ok, frm = cap.read()
            f = frm if ok else f
        cap.release()
        if f is not None and f.shape[:2] == (h, w):
            supported.append((w, h))
    return supported


def choose_resolutions(supported: List[Tuple[int, int]], max_n: int = 4) -> List[Tuple[int, int]]:
    """Choose up to ``max_n`` sizes to test: common sizes first, then the largest remaining (<= 1080p)."""
    chosen = [r for r in PREFERRED_SIZES if r in supported]
    for r in sorted(supported, key=lambda r: -r[0] * r[1]):
        if len(chosen) >= max(2, min(max_n, len(supported))):
            break
        if r not in chosen and r[0] * r[1] <= 1920 * 1080:
            chosen.append(r)
    return sorted(chosen, key=lambda r: -r[0] * r[1])[:max_n]


def camera_models() -> List[str]:
    """Names of the video devices the operating system reports (best effort; may include built-in cameras).

    Names can't be matched to OpenCV indices reliably (the enumeration order can differ),
    so this is informational; the test checks the listed indices directly.
    """
    import subprocess
    names = []
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["system_profiler", "SPCameraDataType"], capture_output=True, text=True,
                                 timeout=10).stdout
            names = [ln.strip().rstrip(":") for ln in out.splitlines()
                     if ln.startswith("    ") and not ln.startswith("     ") and ln.strip().endswith(":")]
        elif os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "Get-PnpDevice -Class Camera,Image -PresentOnly | "
                                  "Select-Object -ExpandProperty FriendlyName"],
                                 capture_output=True, text=True, timeout=10).stdout
            names = [ln.strip() for ln in out.splitlines() if ln.strip()]
        else:
            for p in sorted(Path("/sys/class/video4linux").glob("video*/name")):
                names.append(p.read_text().strip())
            names = list(dict.fromkeys(names))  # each camera usually exposes two nodes
    except Exception:
        pass
    return names


def _summarise_models(names: List[str]) -> str:
    if not names:
        return "not available"
    counts = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    return ", ".join(f"{n} x{c}" if c > 1 else n for n, c in counts.items())


# ═══════════════════════════════════════════════════════════════════════════════
#  TEST RECORDING
# ═══════════════════════════════════════════════════════════════════════════════
def record_resolution(cams: Sequence[int], width: int, height: int, fps: float, duration: float,
                      workdir: Path, warmup: float = 3.0) -> ResolutionRun:
    """Record all cameras at one resolution with MultiCamRecorder and load the saved timestamps.

    Parameters
    ----------
    cams : sequence of int
        Camera indices.
    width, height : int
        Requested frame size.
    fps : float
        Requested frame rate (also written into the test videos).
    duration : float
        Recording length in seconds.
    workdir : Path
        Folder for the test recording.
    warmup : float
        Seconds of capture discarded first, to let auto-exposure settle.

    Returns
    -------
    ResolutionRun
        Per-camera timestamps and settings; cameras that failed to open or sent no
        frames are listed in ``failed_cams`` / ``silent_cams``.
    """
    from camkit3d.recorder import MultiCamRecorder

    rec_logger = logging.getLogger("camkit3d.recorder")
    old_level = rec_logger.level
    rec_logger.setLevel(logging.ERROR)  # keep the terminal readable
    rr = ResolutionRun(width, height, fps, duration)
    rec = MultiCamRecorder(camera_ids=list(cams), fps=fps, width=width, height=height,
                           base_output_dir=str(workdir), use_datapixx=False)
    trial = f"test_{width}x{height}"
    try:
        print(f"  Connecting {len(cams)} camera(s) at {width}x{height} @ {fps:g} fps ...")
        ok = rec.connect_cameras()
        for c, good in ok.items():
            if good:
                ci = rec.cameras[c].capture_info
                same = (ci.get("width"), ci.get("height")) == (width, height)
                say("pass" if same else "warn",
                    f"camera {c}: {ci.get('width')}x{ci.get('height')} @ {ci.get('fps_reported', 0):.2f} fps, "
                    f"format {ci.get('fourcc')}, backend {ci.get('backend')}"
                    + ("" if same else _c("  (not the requested size!)", "33")))
            else:
                say("fail", f"camera {c}: could not be opened")
                rr.failed_cams.append(c)
        live = [c for c, good in ok.items() if good]
        if not live:
            return rr
        print(f"  Warming up for {warmup:g} s (exposure settles) ...")
        time.sleep(warmup)
        rec.start_recording(trial)
        last = {c: (time.perf_counter(), rec.cameras[c].frame_count) for c in live}
        bar_fmt = "  {l_bar}{bar}| {n:.0f}/{total:.0f} s {postfix}"
        t_end = time.perf_counter() + duration
        with tqdm(total=duration, bar_format=bar_fmt, desc="  Recording", ncols=100, leave=True) as bar:
            done = 0.0
            while (now := time.perf_counter()) < t_end:
                time.sleep(0.5)
                step = min(0.5, duration - done)
                done += step
                bar.update(step)
                rates = []
                for c in live:
                    t0, n0 = last[c]
                    n1, t1 = rec.cameras[c].frame_count, time.perf_counter()
                    rates.append(f"cam{c} {(n1 - n0) / max(t1 - t0, 1e-6):4.1f}fps")
                    if t1 - t0 > 2.0:
                        last[c] = (t1, n1)
                bar.set_postfix_str(" ".join(rates))
        rec.stop_recording()
    finally:
        rec.disconnect_cameras()
        rec_logger.setLevel(old_level)

    d = workdir / trial
    timing = {}
    try:
        timing = json.loads((d / "recording_timing.json").read_text())
    except Exception:
        pass
    for c in live:
        f_ts = d / f"camera_{c}_timestamps.npy"
        if not f_ts.exists():
            rr.silent_cams.append(c)
            continue
        t = np.load(f_ts)
        wait = None
        f_npz = d / f"camera_{c}_frame_timing.npz"
        if f_npz.exists():
            z = np.load(f_npz)
            wait = (z["t_grab_ns"] - z["t_grab_call_ns"]) / 1e6
        cap = cv2.VideoCapture(str(d / "raw_videos" / f"camera_{c}.avi"))
        nvid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
        info = dict(timing.get("cameras", {}).get(str(c), rec.cameras.get(c).capture_info if c in rec.cameras else {}))
        rr.cams.append(CameraRun(c, t, info, nvid, int(info.get("n_queue_full", 0)), wait))
    return rr


# ═══════════════════════════════════════════════════════════════════════════════
#  TIMING ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def _grade(value, key, higher_is_bad=True):
    lo, hi = TH[key]
    if value is None or not np.isfinite(value):
        return "info"
    if not higher_is_bad:
        value = -value
    return "pass" if value <= lo else ("warn" if value <= hi else "fail")


def _worst(statuses):
    for s in SEVERITY[:-1]:
        if s in statuses:
            return s
    return "info"


def windowed_rate(t: np.ndarray, win: float = 5.0, step: float = 1.0):
    """Frame rate in sliding windows of ``win`` s; returns (window centres from start, rate in Hz)."""
    if len(t) < 3:
        return np.array([]), np.array([])
    t = t - t[0]
    centres = np.arange(win / 2, t[-1] - win / 2 + 1e-9, step)
    rates = []
    for c in centres:
        i0, i1 = np.searchsorted(t, [c - win / 2, c + win / 2])
        n = i1 - i0
        rates.append((n - 1) / (t[i1 - 1] - t[i0]) if n > 2 and t[i1 - 1] > t[i0] else np.nan)
    return centres, np.array(rates)


def classify_gaps(gap_t: np.ndarray, P: float):
    """Separate periodic single-frame gaps (delivery pattern) from irregular ones (lost frames).

    A mismatch between the capture clock and the delivery tick produces single-frame
    gaps at a fixed interval. The gaps are taken as periodic when >= 70 % of the
    spacings between them are multiples of the median spacing (within 2.5 frames); a
    gap then counts as a loss only if the spacings on both sides break the rhythm.

    Returns
    -------
    periodic : bool
    period_s : float
        Median spacing between gaps.
    off_rhythm : ndarray of bool
        True for gaps that break the rhythm.
    """
    n = len(gap_t)
    if n < 4:
        return False, float("nan"), np.ones(n, bool)
    sp = np.diff(gap_t)
    per = float(np.median(sp))
    tol = 2.5 * P
    fits = np.array([abs(x - max(1, round(x / per)) * per) <= tol for x in sp])
    if fits.mean() < 0.7:
        return False, per, np.ones(n, bool)
    off = np.array([not ((i > 0 and fits[i - 1]) or (i < len(sp) and fits[i])) for i in range(n)])
    return True, per, off


def analyse_camera(cr: CameraRun, nominal_fps: float) -> dict:
    """Per-camera timing metrics: effective rate, intervals, gaps, stalls and lost frames.

    Intervals longer than ``GAP_FACTOR`` frame periods are gaps and longer than
    ``STALL_FACTOR`` are stalls. Lost frames are estimated from stalls and from gaps
    off the regular rhythm (refined later by sync.py's correction when available).
    """
    t = cr.t
    P = 1.0 / nominal_fps
    out = {"cam": cr.cam_id, "frames": int(len(t)), "info": cr.info, "video_frames": cr.video_frames,
           "n_queue_full": cr.n_queue_full}
    if len(t) < 10:
        out["error"] = "too few frames"
        return out
    d = np.diff(t)
    dur = t[-1] - t[0]
    gaps = d > GAP_FACTOR * P
    stalls = d > STALL_FACTOR * P
    single = gaps & ~stalls
    gap_t = t[1:][single]
    periodic, gap_period, off_rhythm = classify_gaps(gap_t, P)
    missing = int(np.sum(np.round(d[gaps] / P) - 1))
    real_drop_events = int(stalls.sum() + off_rhythm.sum())
    lost_frames = int(np.sum(np.round(d[stalls] / P) - 1) + np.sum(np.round(d[single][off_rhythm] / P) - 1))
    wc, wr = windowed_rate(t)
    out.update(
        duration_s=float(dur),
        eff_rate_hz=float((len(t) - 1) / dur),
        deficit_pct=float(100 * (1 - (len(t) - 1) / dur / nominal_fps)),
        median_dt_ms=float(np.median(d) * 1e3),
        sd_dt_ms=float(np.std(d) * 1e3),
        p99_dt_ms=float(np.percentile(d, 99) * 1e3),
        max_dt_ms=float(d.max() * 1e3),
        n_gaps=int(single.sum()),
        n_stalls=int(stalls.sum()),
        gaps_periodic=bool(periodic),
        gaps_on_rhythm=int((~off_rhythm).sum()) if periodic else 0,
        gap_period_s=gap_period,
        frames_missing_vs_nominal=missing,
        real_drop_events=real_drop_events,
        drops_per_min=float(real_drop_events / dur * 60),
        lost_frames=lost_frames,
        lost_pct=float(100 * lost_frames / (len(t) + lost_frames)),
        rate_win_t=wc.tolist(), rate_win=[None if not np.isfinite(x) else float(x) for x in wr],
        rate_sd=float(np.nanstd(wr)) if len(wr) else float("nan"),
        rate_min=float(np.nanmin(wr)) if len(wr) else float("nan"),
        rate_max=float(np.nanmax(wr)) if len(wr) else float("nan"),
        nonmonotonic=int(np.sum(d <= 0)),
    )
    if cr.grab_wait_ms is not None and len(cr.grab_wait_ms):
        out["loop_behind_frac"] = float(np.mean(cr.grab_wait_ms < 2.0))
    return out


def _track_offset(off: np.ndarray, P: float) -> np.ndarray:
    """Unwrap a nearest-frame offset series that is only defined modulo one frame period.

    Steps are taken modulo the period ``P``; steps larger than P/4 are treated as
    outliers (e.g. a pairing next to a gap) and set to NaN.
    """
    wrap = lambda v: (v + P / 2) % P - P / 2
    head = off[:30]
    prev = head[np.argmin([np.sum(np.abs(wrap(head - h))) for h in head])]
    out = np.full(len(off), np.nan)
    for i, o in enumerate(off):
        d = wrap(o - prev)
        if abs(d) <= P / 4:
            prev = prev + d
            out[i] = prev
    return out


def analyse_pair(a: CameraRun, b: CameraRun, nominal_fps: float) -> dict:
    """Inter-camera timing between two cameras.

    For each frame of ``a`` the offset to the nearest frame of ``b`` is unwrapped
    over time (frames next to gaps excluded). Drift is the linear trend of that
    offset; jitter is its deviation from a 5-s rolling median, i.e. how precisely
    frames from the two cameras can be paired.
    """
    P = 1.0 / nominal_fps
    ta, tb = a.t, b.t
    if len(ta) < 20 or len(tb) < 20:
        return {"pair": f"{a.cam_id}-{b.cam_id}", "error": "too few frames"}
    da, db = np.diff(ta), np.diff(tb)
    near_gap_a = np.zeros(len(ta), bool)
    near_gap_a[1:] |= da > GAP_FACTOR * P
    near_gap_a[:-1] |= da > GAP_FACTOR * P
    near_gap_b = np.zeros(len(tb), bool)
    near_gap_b[1:] |= db > GAP_FACTOR * P
    near_gap_b[:-1] |= db > GAP_FACTOR * P
    sel = (ta > tb[0]) & (ta < tb[-1])
    idx = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
    nn = np.where(np.abs(tb[idx - 1] - ta) <= np.abs(tb[idx] - ta), idx - 1, idx)
    keep = sel & ~near_gap_a & ~near_gap_b[nn]
    if keep.sum() < 20:
        return {"pair": f"{a.cam_id}-{b.cam_id}", "error": "too few clean frames"}
    off = (tb[nn] - ta)[keep]
    x = ta[keep] - ta[0]
    Pm = np.median(da)
    off_u = _track_offset(off, Pm)                                   # follow the phase without wrapping
    ok = np.isfinite(off_u)
    if ok.sum() < 20:
        return {"pair": f"{a.cam_id}-{b.cam_id}", "error": "offset could not be tracked"}
    x, off_u = x[ok], off_u[ok]
    slope, _ = np.polyfit(x, off_u, 1)                               # overall drift
    # Jitter relative to a 5-s rolling median: removes drift and slowly wandering rates,
    # keeps frame-to-frame timing error.
    from scipy.ndimage import median_filter
    n_win = max(5, int(round(5.0 / Pm)) | 1)
    resid = off_u - median_filter(off_u, size=min(n_win, len(off_u) - (1 - len(off_u) % 2)), mode="nearest")
    return {
        "pair": f"{a.cam_id}-{b.cam_id}",
        "cams": [a.cam_id, b.cam_id],
        "n_used": int(keep.sum()),
        "jitter_ms": float(np.std(resid) * 1e3),
        "jitter_p95_ms": float(np.percentile(np.abs(resid), 95) * 1e3),
        "drift_ms_per_min": float(abs(slope) * 60e3),
        "mean_offset_ms": float(np.mean(np.abs(off)) * 1e3),
        "frame_count_diff": int(len(tb) - len(ta)),
        "resid_t": x.tolist(), "resid_ms": (resid * 1e3).tolist(),
    }


def _same(values):
    vals = [v for v in values if v is not None]
    return len(set(vals)) <= 1


def remove_gap_pattern(t: np.ndarray, corr: dict, window_frames: int = 40) -> Optional[dict]:
    """Remove the regular-gap delivery pattern from timestamps, keeping all other timing error.

    Frames handed over on a fixed delivery tick T that is slightly shorter than the
    capture period P each wait 0-1 tick for delivery; the wait ramps down and wraps
    every T / (P - T) frames, producing the regular double-length interval. The tick is
    estimated as the period on which arrival times are most concentrated (circular
    mean resultant length). Given the steady capture clock fitted by sync.py, each
    frame is assigned the tick it should have arrived on, and only its deviation from
    that tick is kept. Unlike sync.py's corrected timestamps (frames placed exactly on
    the fitted clock), delivery jitter, late frames and stalls therefore remain.

    Parameters
    ----------
    t : ndarray
        Recorded timestamps (s) of one camera.
    corr : dict
        Output of ``camkit3d.sync.correct_frame_timestamps`` for ``t``.
    window_frames : int
        Half-width of the sliding window used to track the slowly drifting phase
        between capture clock and delivery tick.

    Returns
    -------
    dict or None
        ``timestamps`` (pattern removed), ``tick_ms``, ``concentration`` (0-1) and
        ``agreement`` (fraction of frames within T/4 of their tick); None if no clear
        delivery tick is found.
    """
    t = np.asarray(t, float)
    line = np.asarray(corr["corrected"], float)
    if len(t) < 3 * window_frames or not corr.get("rate_hz"):
        return None
    P = 1.0 / corr["rate_hz"]
    tt, ll = t - t[0], line - t[0]
    dt = np.diff(tt)
    normal = dt[(dt > 0.5 * P) & (dt < 1.5 * P)]
    if len(normal) < 10:
        return None

    def concentration(Ts):
        # mean resultant length of arrival phases for each candidate period
        return np.array([abs(np.exp(2j * np.pi * tt / T).mean()) for T in Ts])

    T0 = float(np.median(normal))
    Ts = np.linspace(0.97 * T0, 1.03 * T0, 601)
    T = Ts[int(np.argmax(concentration(Ts)))]
    Ts = np.linspace(T - 1e-4 * T0, T + 1e-4 * T0, 201)
    R = concentration(Ts)
    T, R = float(Ts[int(np.argmax(R))]), float(R.max())
    if R < 0.6 or abs(T - P) < 0.002 * P:           # no tick, or tick == capture clock (no pattern)
        return None
    ph = np.angle(np.exp(2j * np.pi * tt / T).mean()) / (2 * np.pi) * T
    m = np.round((tt - ph) / T)                     # tick each frame was actually handed over on
    x = (ll - ph) / T                               # steady capture clock, in ticks
    # Expected tick = ceil(x + s). The offset s drifts slowly, so it is estimated per frame as the
    # centre of the range of s that best explains the observed ticks in a sliding window.
    ss = np.linspace(0, 1, 200, endpoint=False)
    N = len(tt)
    lo = np.clip(np.arange(N) - window_frames, 0, N)
    hi = np.clip(np.arange(N) + window_frames + 1, 0, N)
    loc = np.empty((len(ss), N))
    for j, s in enumerate(ss):
        c = np.concatenate([[0.0], np.cumsum(m == np.ceil(x + s))])
        loc[j] = (c[hi] - c[lo]) / (hi - lo)
    plateau = loc >= loc.max(0) - 1e-9
    s_k = (np.angle((plateau * np.exp(2j * np.pi * ss[:, None])).sum(0)) / (2 * np.pi)) % 1
    extra = tt - (ph + np.ceil(x + s_k) * T)
    # Arriving > T/2 before the expected tick is impossible: a mis-assigned tick at the wrap.
    extra = np.where(extra < -0.5 * T, extra + T, extra)
    agree = float(np.mean(np.abs(extra) < 0.25 * T))
    if agree < 0.85:
        return None
    return {"timestamps": line + extra, "tick_ms": T * 1e3, "concentration": R, "agreement": agree}


def _with_timestamps(rr: ResolutionRun, ts: Dict[int, np.ndarray]) -> ResolutionRun:
    """Copy of a run with every camera's timestamps replaced."""
    out = ResolutionRun(rr.width, rr.height, rr.fps, rr.duration_s,
                        failed_cams=list(rr.failed_cams), silent_cams=list(rr.silent_cams))
    for c in rr.cams:
        out.cams.append(CameraRun(c.cam_id, np.asarray(ts[c.cam_id]), c.info, c.video_frames,
                                  c.n_queue_full, c.grab_wait_ms))
    return out


def analyse_resolution(rr: ResolutionRun, with_correction: bool = True) -> dict:
    """Run every check on one resolution's test recording.

    Parameters
    ----------
    rr : ResolutionRun
        Timestamps and settings of all cameras at one resolution.
    with_correction : bool
        Also run sync.py's timestamp correction (used to count lost frames exactly and
        to build the pattern-removed view of the charts).

    Returns
    -------
    dict
        Per-camera and per-pair metrics, the list of checks (status, value, detail),
        the overall verdict and a suitability summary.
    """
    nominal = rr.fps
    cams = {c.cam_id: analyse_camera(c, nominal) for c in rr.cams}
    good = [c for c in rr.cams if "error" not in cams[c.cam_id]]
    pairs = [analyse_pair(a, b, nominal) for i, a in enumerate(good) for b in good[i + 1:]]
    pairs_ok = [p for p in pairs if "error" not in p]
    checks = []

    def add(cid, name, status, value, detail, tip):
        checks.append(dict(id=cid, name=name, status=status, value=value, detail=detail, tip=tip))

    # 1 all cameras opened and delivered frames
    n_all = len(rr.cams) + len(rr.failed_cams) + len(rr.silent_cams)
    if rr.failed_cams or rr.silent_cams:
        why = []
        if rr.failed_cams:
            why.append(f"camera(s) {rr.failed_cams} could not be opened")
        if rr.silent_cams:
            why.append(f"camera(s) {rr.silent_cams} opened but sent no frames (often USB bandwidth at high resolution)")
        add("opened", "All cameras recorded", "fail", f"{len(rr.cams)}/{n_all}", "; ".join(why),
            "Every camera index you listed must open and deliver frames. A camera that opens but sends "
            "nothing usually means the USB connection can't carry all the video at this resolution.")
    else:
        add("opened", "All cameras recorded", "pass", f"{len(rr.cams)}/{len(rr.cams)}", "all cameras delivered frames",
            "Every camera index you listed must open and deliver frames.")
    # 2 identical settings
    fields = {"size": [f"{c.info.get('width')}x{c.info.get('height')}" for c in rr.cams],
              "fps": [round(float(c.info.get("fps_reported", 0) or 0), 2) for c in rr.cams],
              "format": [c.info.get("fourcc") for c in rr.cams],
              "backend": [c.info.get("backend") for c in rr.cams]}
    models = [c.info.get("model") for c in rr.cams if c.info.get("model")]
    if not models:   # Windows: names detected by the recorder (generic "Camera N" names are ignored)
        models = [c.info.get("name") for c in rr.cams
                  if c.info.get("name") and not str(c.info.get("name")).startswith("Camera ")]
    if models:
        fields["model"] = models
    diff = [k for k, v in fields.items() if not _same(v)]
    add("identical", "Cameras are identical", "fail" if diff else "pass",
        "differ: " + ", ".join(diff) if diff else "identical",
        "; ".join(f"{k}: " + ", ".join(f"cam{c.cam_id}={v}" for c, v in zip(rr.cams, vals))
                  for k, vals in fields.items() if k in diff) or "same size, frame rate, pixel format and backend",
        "For 3D reconstruction all cameras should be the same model running the same mode (resolution, "
        "frame rate, pixel format, capture backend). Mixed cameras run on different clocks and deliver "
        "frames with different delays, which makes synchronisation worse.")
    # 3 requested resolution delivered
    wrong = [c.cam_id for c in rr.cams if (c.info.get("width"), c.info.get("height")) != (rr.width, rr.height)]
    add("size", "Requested resolution delivered", "fail" if wrong else "pass",
        "no" if wrong else "yes", f"camera(s) {wrong} delivered a different size" if wrong else rr.label,
        "If a camera cannot provide the requested size it silently picks another one. The recorder then "
        "writes frames of the wrong size, and those frames may be missing from the video.")
    # 4 frames reached the file
    lost = [c.cam_id for c in rr.cams if (c.video_frames is not None and c.video_frames != len(c.t)) or c.n_queue_full]
    add("saved", "Every frame saved to video", "fail" if lost else "pass",
        "no" if lost else "yes",
        ("camera(s) " + ", ".join(f"{c.cam_id} (video {c.video_frames} vs {len(c.t)} timestamps, "
                                   f"{c.n_queue_full} dropped by full write queue)" for c in rr.cams if c.cam_id in lost))
        if lost else "video frame counts match the timestamps",
        "Compares the number of frames in each video file with the number of timestamps, and counts frames "
        "thrown away because the disk could not keep up (write queue full).")
    cm = [cams[c.cam_id] for c in good]
    correction = {}
    if with_correction and good:
        from camkit3d.sync import correct_frame_timestamps
        correction = {c.cam_id: correct_frame_timestamps(c.t) for c in good}
        if all(x["applied"] for x in correction.values()):
            # A permanent one-frame step in the fitted clock identifies lost frames more reliably
            # than the gap rhythm, so use it whenever the correction applies to every camera.
            for m in cm:
                x = correction[m["cam"]]
                m["lost_frames"] = int(x["n_dropped"])
                m["lost_pct"] = float(100 * x["n_dropped"] / (m["frames"] + x["n_dropped"]))
                m["real_drop_events"] = len(x["dropped_at_s"])
                m["drops_per_min"] = float(len(x["dropped_at_s"]) / m["duration_s"] * 60)
                m["lost_at_s"] = x["dropped_at_s"]
    if cm:
        worst_def = max(m["deficit_pct"] for m in cm)
        reported = [float(m["info"].get("fps_reported") or 0) for m in cm]
        add("rate", "Delivers the requested frame rate", _grade(worst_def, "rate_deficit_pct"),
            f"{min(m['eff_rate_hz'] for m in cm):.2f} Hz (asked {nominal:g})",
            f"requested {nominal:g} fps · cameras report {', '.join(sorted({f'{r:.2f}' for r in reported}))} fps · "
            "measured " + ", ".join(f"cam{m['cam']} {m['eff_rate_hz']:.2f} Hz" for m in cm),
            f"Effective frame rate = frames recorded / time. Pass: within {TH['rate_deficit_pct'][0]:g} % of the "
            f"nominal {nominal:g} Hz; warning up to {TH['rate_deficit_pct'][1]:g} % below. A camera slightly below "
            "nominal with regular gaps is running on a slow clock (no frames lost); far below usually means "
            "auto-exposure is lengthening frames in dim light, or frames are being dropped.")
        worst_sd = max(m["rate_sd"] for m in cm)
        add("stable", "Frame rate steady over time", _grade(worst_sd, "rate_sd_fps"), f"±{worst_sd:.2f} fps",
            ", ".join(f"cam{m['cam']} {m['rate_min']:.1f}–{m['rate_max']:.1f} fps" for m in cm),
            "Frame rate measured in sliding 5-second windows. Pass: varies by less than "
            f"{TH['rate_sd_fps'][0]:g} fps (SD). A drifting rate usually means auto-exposure is changing "
            "the frame time as the light changes.")
        worst_lost = max(m["lost_pct"] for m in cm)
        add("drops", "No real frame drops", _grade(worst_lost, "lost_pct"), f"{worst_lost:.2f} % lost",
            ", ".join(f"cam{m['cam']} {m['lost_frames']} frames"
                      + (f" at {', '.join(f'{v:.1f} s' for v in m['lost_at_s'][:4])}" if m.get("lost_at_s") else "")
                      for m in cm)
            + (" (checked with sync.py's timestamp correction)" if all(m.get("lost_at_s") is not None for m in cm)
               else f" ({sum(m['n_stalls'] for m in cm)} stalls)"),
            "Frames really lost: stalls (an interval longer than 2.5 frames) plus single-frame gaps that break "
            f"the regular rhythm. Pass: at most {TH['lost_pct'][0]:g} % of frames; warning up to "
            f"{TH['lost_pct'][1]:g} %. Causes: USB bandwidth, CPU, disk, or the operating system pausing.")
        lb = [m for m in cm if "loop_behind_frac" in m]
        if lb:
            worst_lb = max(m["loop_behind_frac"] for m in lb)
            add("loop", "Computer keeps up with capture", _grade(worst_lb, "loop_behind_frac"),
                f"{100 * worst_lb:.0f} % behind",
                ", ".join(f"cam{m['cam']} {100 * m['loop_behind_frac']:.0f} %" for m in lb),
                "How often the capture loop found a frame already waiting, i.e. it was running behind the "
                "camera. Pass: under 5 % of frames. Higher means the CPU is too busy (other programs, high "
                "resolution decoding).")
        # Stalls that overlap in time on every camera point to the host (CPU, OS, disk); stalls on
        # single cameras point to that camera's USB link.
        ivs = []
        for c in good:
            j = np.where(np.diff(c.t) > STALL_FACTOR / nominal)[0]
            ivs.append(list(zip(c.t[j], c.t[j + 1])))
        moments = []                                       # merge overlapping intervals of all cameras
        for a0, a1 in sorted(iv for cam_iv in ivs for iv in cam_iv):
            if moments and a0 <= moments[-1][1]:
                moments[-1][1] = max(moments[-1][1], a1)
            else:
                moments.append([a0, a1])
        shared = sum(all(any(a0 < m1 and a1 > m0 for a0, a1 in cam_iv) for cam_iv in ivs)
                     for m0, m1 in moments) if len(good) > 1 else 0
        stall_summary = {"moments": len(moments), "shared_by_all": int(shared)}
        if moments:
            add("stall_sync", "Stalls hit all cameras together?", "info",
                f"{shared}/{len(moments)}",
                "stalls happen on all cameras at the same moment: the computer paused, not the cameras"
                if shared >= max(1, len(moments) // 2) else "stalls happen on individual cameras: cable/USB/camera issue",
                "Compares the moments of stalls (intervals over 2.5 frames) across cameras. Stalls shared by all "
                "cameras point to the computer (CPU, other programs, power saving, disk); stalls on single "
                "cameras point to that camera's cable, USB port or the camera itself.")
    if pairs_ok:
        worst_j = max(p["jitter_ms"] for p in pairs_ok)
        add("jitter", "Inter-camera timing jitter", _grade(worst_j, "jitter_ms"), f"{worst_j:.1f} ms",
            ", ".join(f"cam{p['pair']}: {p['jitter_ms']:.1f} ms" for p in pairs_ok),
            "How much the time offset between two cameras' frames wobbles (SD around its 5-second rolling "
            "median, ignoring frames next to gaps). This is how precisely frames from "
            f"different cameras can be lined up. Pass: under {TH['jitter_ms'][0]:g} ms; warning up to "
            f"{TH['jitter_ms'][1]:g} ms. Rule of thumb: a hand moving at 1 m/s travels 1 mm per ms of timing "
            "error, so 10 ms gives ~1 cm of mismatch between views. Measured from the timestamps: a delay that "
            "happens before frames are timestamped can't be seen here (that needs an external reference such as "
            "an LED or a DataPixx trigger in view of all cameras).")
        worst_dr = max(p["drift_ms_per_min"] for p in pairs_ok)
        add("drift", "Camera clocks run together", _grade(worst_dr, "drift_ms_per_min"),
            f"{worst_dr:.1f} ms/min",
            ", ".join(f"cam{p['pair']}: {p['drift_ms_per_min']:.1f} ms/min" for p in pairs_ok),
            "How fast two cameras drift apart because their clocks run at slightly different speeds. Small "
            "drift is normal for free-running webcams and is handled by timestamp-based synchronisation; "
            "large drift means the cameras run at different frame rates.")
    if not cm:
        stall_summary = {"moments": 0, "shared_by_all": 0}

    # Timestamp correction as sync.py will apply it
    corrected_view = None
    if correction:
        ok_all = all(x["applied"] for x in correction.values())
        flagged = [cid for cid, x in correction.items() if x["regular_gaps"] or x["n_dropped"]]
        lost = {cid: x for cid, x in correction.items() if x["n_dropped"]}
        if ok_all:
            detail = []
            if flagged:
                reg = [cid for cid, x in correction.items() if x["regular_gaps"]]
                if reg:
                    detail.append(f"regular timestamp gaps on camera(s) {reg} (no frames lost) will be corrected")
                for cid, x in lost.items():
                    detail.append(f"camera {cid}: {x['n_dropped']} lost frame(s) located at "
                                  + ", ".join(f"{v:.1f} s" for v in x["dropped_at_s"][:5]))
            else:
                detail.append("timestamps already consistent with a steady camera clock")
            detail.append("true rates " + ", ".join(f"cam{cid} {x['rate_hz']:.3f} Hz" for cid, x in correction.items()))
            per = [m for m in cm if m.get("gaps_periodic")]
            if per:
                detail[0] = (f"regular gaps every {np.median([m['gap_period_s'] for m in per]):.2f} s on camera(s) "
                             f"{[m['cam'] for m in per]}: frames handed over on a slightly faster tick than the "
                             "camera captures; nothing lost, sync.py corrects this automatically")
            add("correction", "Timestamps ready for synchronisation", "note" if flagged else "pass",
                "corrected automatically" if flagged else "nothing to correct", "; ".join(detail),
                "sync.py fits each camera's steady capture clock to its timestamps before synchronising. This "
                "removes the regular-gap pattern (frames handed over on a slightly faster tick than the camera "
                "captures; nothing lost) and accounts for genuinely lost frames, which show up as a permanent "
                "one-frame step. In tests against true capture times the corrected timestamps were within ~1 ms. "
                "The charts can show the timing with only the regular-gap pattern removed (real jitter, late "
                "frames and stalls kept) or as recorded; use the toggle above them.")
            reg = [cid for cid, x in correction.items() if x["regular_gaps"]]
            if reg:
                ts, failed = {}, []
                for c in rr.cams:
                    if c.cam_id in reg:
                        pr = remove_gap_pattern(c.t, correction[c.cam_id])
                        if pr is None:
                            failed.append(c.cam_id)
                        else:
                            ts[c.cam_id] = pr["timestamps"]
                    else:
                        ts[c.cam_id] = c.t
                if failed:
                    checks[-1]["detail"] += (f"; the regular-gap pattern on camera(s) {failed} could not be "
                                             "separated from the rest of the timing, so only the recorded timing is shown")
                else:
                    corrected_view = analyse_resolution(_with_timestamps(rr, ts), with_correction=False)
        else:
            bad = {cid: x["reason"] for cid, x in correction.items() if not x["applied"]}
            add("correction", "Timestamps ready for synchronisation", "warn", "not corrected",
                "; ".join(f"camera {cid}: {why}" for cid, why in bad.items())
                + ". sync.py will use the recorded timestamps for all cameras.",
                "sync.py fits each camera's steady capture clock to its timestamps before synchronising. It only "
                "does so when the fit is consistent for every camera; otherwise it keeps the recorded timestamps "
                "(e.g. when the frame rate changes during the recording, or lost frames can't be located).")
    st = {c["id"]: c for c in checks}
    located = bool(correction) and all(x["applied"] for x in correction.values())
    if st.get("drops", {}).get("status") == "warn" and located:
        st["drops"]["status"] = "note"
        st["drops"]["detail"] += " · located exactly, so sync.py accounts for them (see Recommendations)"
    if (st.get("rate", {}).get("status") == "warn" and st.get("stable", {}).get("status") == "pass"
            and st.get("drops", {}).get("status") in ("pass", "note")):
        st["rate"]["status"] = "note"
        st["rate"]["detail"] += (" · steady with nothing lost, so this is the cameras' real frame rate "
                                 "(see Recommendations)")
    verdict = _worst([c["status"] for c in checks])
    jit = max((p["jitter_p95_ms"] for p in pairs_ok), default=float("nan"))
    rate = min((m["eff_rate_hz"] for m in cm), default=float("nan"))
    if verdict in ("pass", "note"):
        suit = ("Good for markerless motion capture",
                f"All cameras deliver a steady {rate:.1f} Hz with no lost frames, and the timing between cameras is "
                f"stable to within {jit:.1f} ms (95 %), so the timestamps line frames up precisely."
                + (" Pass, but see the amber items." if verdict == "note" else ""))
    elif verdict == "warn":
        suit = ("Usable for motion capture, with care",
                f"Effective rate {rate:.1f} Hz; the timing between cameras is stable to within ~{jit:.1f} ms (95 %), i.e. about "
                f"{jit:.1f} mm of mismatch for a hand moving at 1 m/s and {3 * jit:.1f} mm at 3 m/s. Fine for "
                "normal-speed movement (walking, reaching, gestures) with timestamp-based synchronisation; "
                "check the warnings before recording fast movements.")
    else:
        failed = [c["name"] for c in checks if c["status"] == "fail"]
        suit = ("Not ready for motion capture at this resolution",
                "Fix first: " + "; ".join(failed) + ".")
    return {"label": rr.label, "width": rr.width, "height": rr.height, "fps": nominal,
            "failed_cams": list(rr.failed_cams), "silent_cams": list(rr.silent_cams),
            "correction": {cid: {k: v for k, v in x.items() if k not in ("corrected", "frame_numbers")}
                           for cid, x in correction.items()},
            "corrected_view": corrected_view,
            "duration_s": rr.duration_s, "cams": cams, "pairs": pairs, "checks": checks,
            "verdict": verdict, "suitability": suit,
            "kpi": {"rate_hz": rate, "deficit_pct": max((m["deficit_pct"] for m in cm), default=float("nan")),
                    "drops_per_min": max((m["drops_per_min"] for m in cm), default=float("nan")),
                    "lost_pct": max((m["lost_pct"] for m in cm), default=float("nan")),
                    "lost_frames": max((m["lost_frames"] for m in cm), default=None),
                    "frames": min((m["frames"] for m in cm), default=None),
                    "jitter_ms": max((p["jitter_ms"] for p in pairs_ok), default=float("nan")),
                    "jitter_p95_ms": jit, "stalls": stall_summary},
            "intervals": {c.cam_id: {"t": (c.t[1:] - c.t[0]).tolist(), "dt_ms": (np.diff(c.t) * 1e3).tolist()}
                          for c in good}}


def recommendations(results: List[dict]) -> List[Tuple[str, str, str]]:
    """Practical advice from the results of all resolutions, most important first.

    Returns
    -------
    list of (status, title, text)
        Status is "fail" or "warn" (fix this), "pass" (recommended resolution),
        "note" (handled automatically or worth knowing) or "tip".
    """
    recs = []
    good_res = [r for r in results if r["verdict"] in ("pass", "note")]
    warn_res = [r for r in results if r["verdict"] == "warn"]
    best = (good_res or warn_res)
    best = max(best, key=lambda r: r["width"] * r["height"]) if best else None
    byid = lambda r, cid: next((c for c in r["checks"] if c["id"] == cid), None)
    status = lambda r, cid: (byid(r, cid) or {}).get("status")
    nan0 = lambda v: v if v is not None and np.isfinite(v) else 1e9

    if best:
        recs.append(("pass", f"Record at {best['label']}",
                     f"Highest resolution that "
                     f"{'passed' if best['verdict'] in ('pass', 'note') else 'had no failures'}."))
    else:
        usable = [r for r in results if not r.get("silent_cams") and not r.get("failed_cams")] or results
        least = min(usable, key=lambda r: (sum(c["status"] == "fail" for c in r["checks"]),
                                           nan0(r["kpi"]["lost_pct"]), -r["width"] * r["height"]))
        recs.append(("fail", "No tested resolution is ready",
                     f"Fix the items below and re-run. Closest: {least['label']}."))
    silent = [r for r in results if r.get("silent_cams")]
    if silent:
        fine = [r for r in results if not r.get("silent_cams") and not r.get("failed_cams")]
        txt = "; ".join(f"Camera {', '.join(map(str, r['silent_cams']))} at {r['label']}" for r in silent)
        if fine and max(r["width"] * r["height"] for r in silent) > min(r["width"] * r["height"] for r in fine):
            txt += (": not enough USB bandwidth. Use a separate USB port per camera, or a lower resolution.")
        else:
            txt += ": check the cable and port, and that no other program is using the camera."
        recs.append(("fail", "A camera sent no video", txt))
    if any(status(r, "identical") == "fail" for r in results):
        recs.append(("fail", "Use identical cameras and settings",
                     "Use the same camera model on the same settings; mixed cameras sync poorly."))
    if any(status(r, "size") == "fail" for r in results):
        bad = [r["label"] for r in results if status(r, "size") == "fail"]
        recs.append(("fail", "Avoid unsupported resolutions",
                     f"Not every camera supports {', '.join(bad)}."))
    hi = [r for r in results if nan0(r["kpi"]["lost_pct"]) > TH["lost_pct"][0] and np.isfinite(r["kpi"]["lost_pct"])]
    if hi:
        msg = ("Lost at " + ", ".join(f"{r['label']} ({r['kpi']['lost_pct']:.2f} %)" for r in hi) + ". ")
        shared = sum(r["kpi"]["stalls"]["shared_by_all"] for r in hi)
        total = sum(r["kpi"]["stalls"]["moments"] for r in hi)
        if total and shared >= 0.75 * total:
            msg += ("All cameras paused together, so the computer is busy: close other programs and keep a "
                    "laptop on power.")
        else:
            clean = [r for r in results if np.isfinite(r["kpi"]["lost_pct"]) and r["kpi"]["lost_pct"] <= TH["lost_pct"][0]]
            msg += "Likely USB bandwidth: use a separate USB port per camera."
            if clean:
                msg += f" No losses at {', '.join(r['label'] for r in clean)}."
        if all(status(r, "drops") == "note" for r in hi):
            recs.append(("note", "A few frames were lost",
                         msg + " Solved by running sync.py, which locates them."))
        else:
            recs.append(("fail" if max(r["kpi"]["lost_pct"] for r in hi) > TH["lost_pct"][1] else "warn",
                         "Stop the frame drops", msg))
    if any(status(r, "saved") == "fail" for r in results):
        recs.append(("fail", "Make sure every frame reaches the disk",
                     "Frames were missing from the videos. Record to a fast internal SSD."))
    unstable = [r for r in results if status(r, "stable") not in (None, "pass")
                and status(r, "drops") in ("pass", "note")]   # wobble not explained by drops
    if unstable:
        recs.append(("warn", "Improve lighting / fix exposure",
                     "The frame rate wanders, usually auto-exposure in dim light. Light the scene brightly, or "
                     "turn off low-light compensation."))
    if any(status(r, "loop") not in (None, "pass") for r in results):
        recs.append(("warn", "Reduce computer load",
                     "Capture fell behind. Close other programs or lower the resolution."))
    if any(status(r, "correction") == "warn" for r in results):
        bad = [r["label"] for r in results if status(r, "correction") == "warn"]
        recs.append(("warn", "sync.py will use the recorded timestamps",
                     f"At {', '.join(bad)} timestamps can't be corrected, so frames may be up to one frame out "
                     "of step. Fix lost frames or an unsteady frame rate first."))
    jit = [r["kpi"]["jitter_ms"] for r in results if np.isfinite(r["kpi"]["jitter_ms"])]
    if jit and min(jit) > TH["jitter_ms"][1]:
        recs.append(("fail", "Frames from different cameras don't line up",
                     f"Timing between cameras varies by ~{min(jit):.0f} ms or more; usually mixed models or "
                     "auto-exposure in dim light."))
    elif jit and min(jit) > TH["jitter_ms"][0]:
        recs.append(("warn", "Expect ~{:.0f} ms timing mismatch between cameras".format(min(jit)),
                     "Fine for normal movement; too coarse for fast movements (sport, impacts)."))

    # Handled automatically, or worth knowing
    def true_rate(rs):   # the camera clock fitted by sync.py when available, else frames / time
        v = [x["rate_hz"] for r in rs for x in r.get("correction", {}).values() if x.get("applied")]
        return float(np.median(v)) if v else float(np.median(
            [m["eff_rate_hz"] for r in rs for m in r["cams"].values() if "eff_rate_hz" in m]))

    steady = [r for r in results if status(r, "stable") == "pass" and status(r, "drops") in ("pass", "note")
              and any("eff_rate_hz" in m for m in r["cams"].values())]
    periodic_res = [r for r in results if any(m.get("gaps_periodic") for m in r["cams"].values())]
    if steady:
        nom = steady[0]["fps"]
        true = true_rate(steady)
        rep = float(np.median([float(m["info"].get("fps_reported") or 0) for r in steady
                               for m in r["cams"].values()]))
        if any(status(r, "rate") in ("note", "warn") for r in steady):
            claim = (f", even though they report {rep:.2f} fps" if rep > 0 and abs(rep / true - 1) > 0.005 else "")
            recs.append(("note", f"Record at {true:.1f} fps, not {nom:g}",
                         f"The cameras really run at {true:.2f} Hz{claim}. Use fps={true:.1f} when recording "
                         f"and target_fps={true:.1f} in sync.py."))
        else:
            recs.append(("tip", f"Synchronise at {nom:g} Hz",
                         f"Use fps={nom:g} when recording and target_fps={nom:g} in sync.py."))
    if periodic_res:
        r0 = periodic_res[0]
        rate = true_rate([r0])
        period = np.median([m["gap_period_s"] for m in r0["cams"].values()
                            if m.get("gaps_periodic") and np.isfinite(m.get("gap_period_s", np.nan))])
        recs.append(("note", "Regular timestamp gaps",
                     f"Frames reach the computer on a tick slightly faster than the cameras capture "
                     f"({rate:.2f} Hz), leaving a gap every ~{period:.2f} s. No frames are lost. "
                     "Solved by running sync.py, which corrects the timestamps."))
    shared = [r for r in good_res if r["kpi"]["stalls"]["moments"]]
    if shared and not hi:
        n = sum(r["kpi"]["stalls"]["moments"] for r in shared)
        recs.append(("note", "Occasional short pauses",
                     f"{n} brief pause(s), too few to matter. If they increase, close other programs."))

    # Getting the best out of this setup
    if best and np.isfinite(best["kpi"].get("jitter_p95_ms", np.nan)) and best["kpi"]["jitter_ms"] <= TH["jitter_ms"][0]:
        j = best["kpi"]["jitter_p95_ms"]
        recs.append(("tip", f"Cameras line up to within {j:.1f} ms",
                     f"About {j:.1f} mm of mismatch at 1 m/s: fine for walking, reaching and gestures."))
    recs.append(("tip", "Re-run this test when anything changes",
                 "New cameras, cables, computer or lighting can change the result."))
    order = {"fail": 0, "warn": 1, "pass": 2, "note": 3, "tip": 4}
    head = [x for x in recs if x[1].startswith("Record at")]
    return head + sorted([x for x in recs if x not in head], key=lambda x: order[x[0]])


# ═══════════════════════════════════════════════════════════════════════════════
#  HTML REPORT
# ═══════════════════════════════════════════════════════════════════════════════
def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _ticks(lo, hi, n=5):
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = np.ceil(lo / step) * step
    return [round(v, 10) for v in np.arange(start, hi + step * 1e-6, step)]


def svg_chart(series, xlab, ylab, ylim=None, xlim=None, refs=(), w=1100, h=400, band=None, cats=None):
    """Inline SVG scatter/line chart; each series is a dict with name, color, x, y, tips, line, r."""
    ml, mr, mt, mb = 78, 24, 18, 58
    pw, ph = w - ml - mr, h - mt - mb
    num = lambda v: np.array([np.nan if a is None else a for a in v], float)
    series = [dict(s, x=num(s["x"]), y=num(s["y"])) for s in series if len(s["x"])]
    if not series:
        return "<p>No data.</p>"
    xs = np.concatenate([s["x"] for s in series])
    ys = np.concatenate([s["y"] for s in series])
    ys = ys[np.isfinite(ys)] if np.isfinite(ys).any() else np.array([0.0, 1.0])
    x0, x1 = xlim or (float(np.nanmin(xs)), float(np.nanmax(xs)))
    y0, y1 = ylim or (float(np.nanmin(ys)), float(np.nanmax(ys)))
    if x1 <= x0:
        x1 = x0 + 1
    if y1 <= y0:
        y1 = y0 + 1
    pad = (y1 - y0) * 0.06
    if not ylim:
        y0, y1 = y0 - pad, y1 + pad
    X = lambda v: ml + (v - x0) / (x1 - x0) * pw
    Y = lambda v: mt + ph - (min(max(v, y0), y1) - y0) / (y1 - y0) * ph
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{_esc(ylab)} vs {_esc(xlab)}">']
    if band:
        o.append(f'<rect x="{ml}" y="{Y(band[1]):.1f}" width="{pw}" height="{Y(band[0]) - Y(band[1]):.1f}" class="band"/>')
    for v in _ticks(y0, y1):
        o.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                 f'<text x="{ml - 10}" y="{Y(v) + 5:.1f}" class="tick" text-anchor="end">{v:g}</text>')
    if cats:
        for i, c in enumerate(cats):
            o.append(f'<text x="{X(i):.1f}" y="{mt + ph + 30}" class="tick" text-anchor="middle">{_esc(c)}</text>')
    else:
        for v in _ticks(x0, x1, 8):
            o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{mt + ph}" y2="{mt + ph + 6}" class="axis"/>'
                     f'<text x="{X(v):.1f}" y="{mt + ph + 26}" class="tick" text-anchor="middle">{v:g}</text>')
    o.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}" class="axis"/>')
    for yv, lab in refs:
        if y0 <= yv <= y1:
            o.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" class="ref"/>'
                     f'<text x="{ml + pw - 6}" y="{Y(yv) - 8:.1f}" class="reflab" text-anchor="end">{_esc(lab)}</text>')
    for s in series:
        x, y = s["x"], s["y"]
        if s.get("line") and len(x) > 1:
            pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(x, y) if np.isfinite(b))
            o.append(f'<polyline points="{pts}" fill="none" style="stroke:{s["color"]}" stroke-width="3" '
                     f'stroke-linejoin="round" class="series" data-s="{_esc(s["name"])}"/>')
        rr = s.get("r", 4)
        for i, (a, b) in enumerate(zip(x, y)):
            if not np.isfinite(b):
                continue
            r = rr[i] if isinstance(rr, (list, np.ndarray)) else rr
            if r <= 0:
                continue
            tip = s["tips"][i] if s.get("tips") else f"{s['name']}: {b:.2f}"
            o.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="{r}" style="fill:{s["color"]}" class="pt" '
                     f'data-s="{_esc(s["name"])}" data-tip="{_esc(tip)}"/>')
    o.append(f'<text x="{ml + pw / 2}" y="{h - 8}" class="axlab" text-anchor="middle">{_esc(xlab)}</text>'
             f'<text transform="translate(20,{mt + ph / 2}) rotate(-90)" class="axlab" text-anchor="middle">{_esc(ylab)}</text>')
    o.append("</svg>")
    return "".join(o)


def _legend(names_colors):
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{c}"></i>{_esc(n)}</span>' for n, c in names_colors) + "</div>"


def _info(text):
    return f'<span class="ii" tabindex="0" data-tip="{_esc(text)}">i</span>'


def _fmt(v, f="{:.2f}"):
    try:
        return f.format(v) if v is not None and np.isfinite(v) else "–"
    except (TypeError, ValueError):
        return str(v)


STATUS_WORD = {"pass": "PASS", "note": "PASS", "warn": "WARNING", "fail": "FAIL", "info": "INFO"}
CHECK_GROUPS = [("Cameras and settings", ("opened", "identical", "size", "saved")),
                ("Frame timing", ("rate", "stable", "drops", "loop", "stall_sync")),
                ("Between cameras", ("jitter", "drift")),
                ("Synchronisation", ("correction",))]


def _charts_html(r: dict, color: dict, corrected: bool = False) -> str:
    """The three per-resolution charts and the camera-pair table, for one set of timestamps."""
    P = 1000 / r["fps"]
    # frame rate over time
    ser_rate = []
    for c, m in sorted(r["cams"].items()):
        if "rate_win_t" not in m:
            continue
        ser_rate.append(dict(name=f"camera {c}", color=color[c], x=m["rate_win_t"], y=m["rate_win"], line=True, r=4,
                             tips=[f"camera {c}\n{t:.0f} s: {v:.2f} fps" if v is not None else ""
                                   for t, v in zip(m["rate_win_t"], m["rate_win"])]))
    rv = [v for s in ser_rate for v in s["y"] if v is not None] + [r["fps"]]
    rate_chart = svg_chart(ser_rate, "time (s)", "fps (5-s window)",
                           ylim=(min(min(rv) - 0.5, r["fps"] - 1.5), max(rv) + 0.5),
                           refs=[(r["fps"], f"nominal {r['fps']:g} fps")]) if ser_rate else "<p>No data.</p>"
    # frame intervals
    ser_dt = []
    for c, iv in sorted(r["intervals"].items()):
        dts = np.asarray(iv["dt_ms"])
        ser_dt.append(dict(name=f"camera {c}", color=color[c], x=iv["t"], y=iv["dt_ms"],
                           r=[7 if v > GAP_FACTOR * P else 3.4 for v in dts],
                           tips=[f"camera {c}, frame {k + 1}\nt = {t:.2f} s\ninterval {v:.1f} ms"
                                 + (" (gap)" if v > GAP_FACTOR * P else "")
                                 for k, (t, v) in enumerate(zip(iv["t"], iv["dt_ms"]))]))
    alldt = [v for s in ser_dt for v in s["y"]]
    dt_chart = svg_chart(ser_dt, "time (s)", "frame interval (ms)",
                         ylim=(0, min(max(alldt + [3 * P]) * 1.05, 1000)),
                         refs=[(P, f"1/{r['fps']:g} s = {P:.1f} ms"), (GAP_FACTOR * P, "gap threshold")],
                         h=420) if ser_dt else "<p>No data.</p>"
    # inter-camera offset
    ser_off = []
    for k, p in enumerate([p for p in r["pairs"] if "resid_t" in p]):
        ser_off.append(dict(name=f"camera {p['pair'].replace('-', ' vs ')}", color=f"var(--pair{k % 6})",
                            x=p["resid_t"], y=p["resid_ms"], r=3.4,
                            tips=[f"camera {p['pair'].replace('-', ' vs ')}\nt = {t:.2f} s\noffset change {v:+.1f} ms"
                                  for t, v in zip(p["resid_t"], p["resid_ms"])]))
    offs = [abs(v) for s in ser_off for v in s["y"]] or [1]
    lim = max(8.0, float(np.percentile(offs, 99.5)) * 1.2)
    off_chart = svg_chart(ser_off, "time (s)", "offset change (ms)", ylim=(-lim, lim),
                          band=(-TH["jitter_ms"][0], TH["jitter_ms"][0]), refs=[(0, "")]) if ser_off else \
        "<p>Needs at least two cameras.</p>"
    pair_rows = "".join(
        f'<tr><td>camera {p["pair"].replace("-", " vs ")}</td><td class="num">{_fmt(p.get("jitter_ms"), "{:.1f}")}</td>'
        f'<td class="num">{_fmt(p.get("jitter_p95_ms"), "{:.1f}")}</td><td class="num">{_fmt(p.get("drift_ms_per_min"), "{:.1f}")}</td>'
        f'<td class="num">{p.get("frame_count_diff", "–")}</td></tr>' for p in r["pairs"] if "error" not in p)
    note = (" (regular-gap pattern removed)" if corrected else "")
    return f"""
  <h3>Frame rate over time{note} {_info('Frame rate in a sliding 5-second window. Flat lines on the dashed nominal rate are ideal. Lines that sag or wander mean auto-exposure or dropped frames.')}</h3>
  {_legend([(f'camera {c}', color[c]) for c in sorted(r['cams'])])}
  {rate_chart}
  <h3>Every frame interval{note} {_info('Time between consecutive frames. Small dots should sit on the 1/fps line. Large dots are gaps: if they appear at a perfectly regular rhythm the frames were only handed over late (no frames lost); irregular gaps and very tall dots (stalls) are real losses.')}</h3>
  {_legend([(f'camera {c}', color[c]) for c in sorted(r['intervals'])])}
  {dt_chart}
  <h3>Frames between cameras{note} {_info('For each frame of the first camera, the time to the nearest frame of the second, relative to its 5-second rolling median (slow drift removed), ignoring frames next to gaps. The grey band is ±5 ms (good). A wide cloud means frames from different cameras cannot be lined up precisely.')}</h3>
  {_legend([(s['name'], s['color']) for s in ser_off])}
  {off_chart}
  <div class="scroll"><table class="pairs"><thead><tr><th>camera pair</th>
    <th class="num">jitter SD ms {_info(f"Standard deviation of the offset change shown above. Good: under {TH['jitter_ms'][0]:g} ms. Above {TH['jitter_ms'][1]:g} ms frames cannot be lined up precisely.")}</th>
    <th class="num">95 % within ms {_info(f"95 % of frames line up within this many ms (at 1 m/s, the same number of mm of mismatch). Good: under 10 ms. It must stay below half a frame ({P / 2:.1f} ms), or frames may be paired with the wrong partner.")}</th>
    <th class="num">drift ms/min {_info(f"How fast the two cameras drift apart because their clocks differ. Good: under {TH['drift_ms_per_min'][0]:g} ms/min (corrected by sync.py). Above {TH['drift_ms_per_min'][1]:g} ms/min the cameras run at different frame rates.")}</th>
    <th class="num">frame count difference {_info("Difference in the number of frames recorded. Good: 0 or 1 (cameras start a fraction of a frame apart). More means one camera lost frames.")}</th></tr></thead>
    <tbody>{pair_rows}</tbody></table></div>"""


def _tag(status, word=None, cls=""):
    word = word or STATUS_WORD.get(status, status.upper())
    return f'<strong class="tag {status} {cls}">{word}</strong>'


def build_report(results: List[dict], recs, meta: dict) -> str:
    """Self-contained HTML report (inline SVG charts, CSS and a little JS)."""
    cam_ids = sorted({c for r in results for c in r["cams"]})
    color = {c: f"var(--cam{i % len(CAM_COLORS)})" for i, c in enumerate(cam_ids)}
    best = next((rec for rec in recs if rec[1].startswith("Record at")), None)
    best_res = next((r for r in results if best and best[1] == f"Record at {r['label']}"), None)
    overall = ("pass" if best_res["verdict"] == "note" else best_res["verdict"]) if best_res else "fail"
    parts = []
    # header band and summary of the test
    sim = (f'<div class="phase"><div class="wrap">{_tag("tip", "SIMULATED")} {_esc(meta["simulated"])}. '
           f'Not a real measurement.</div></div>') if meta.get("simulated") else ""
    facts = [("Date", _esc(meta["when"])), ("System", _esc(meta["system"])),
             ("Cameras", ", ".join(map(str, cam_ids))),
             ("Recording", f'{meta["duration"]:g} s per resolution at nominal {meta["fps"]:g} fps')]
    if meta.get("models"):
        facts.append(("Video devices", _esc(meta["models"]) + " " + _info(
            "As reported by the operating system (may include built-in cameras). Names cannot be matched to "
            "camera indices reliably; the checks below test the listed cameras directly.")))
    if meta.get("supported"):
        facts.append((f"Sizes camera {cam_ids[0]} delivers", _esc(", ".join(meta["supported"])) + " " + _info(
            "Found by requesting each common size and keeping the ones the camera actually delivered.")))
    head = f"""
<header class="top"><div class="wrap"><span class="logo">CamKit3D</span><span class="service">Camera setup test</span></div></header>
{sim}"""
    parts.append(f"""
<div class="panel {overall}"><strong class="panel-word">{STATUS_WORD[overall]}</strong>
  <div class="panel-body"><b>{_esc(best[1] if best else recs[0][1])}</b><span>{_esc(best[2] if best else recs[0][2])}</span></div></div>
<dl class="facts">{''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in facts)}</dl>""")
    # results per resolution, one row each
    rows = "".join(f"""
    <tr><th scope="row">{r['label']}</th><td>{_tag(r['verdict'])}</td>
      <td class="num">{_fmt(r['kpi']['rate_hz'], '{:.2f}')}</td>
      <td class="num">{r['kpi'].get('lost_frames') if r['kpi'].get('lost_frames') is not None else '–'}
        <span class="sub">of {r['kpi'].get('frames') or '–'}</span></td>
      <td class="num">{_fmt(r['kpi']['jitter_ms'], '{:.1f}')}</td>
      <td>{_esc(r['suitability'][0])}</td></tr>""" for r in results)
    parts.append('<section><h2>Results by resolution ' + _info(
        "Each resolution was recorded separately with all cameras at once, using the real CamKit3D recorder "
        "(including writing the video to disk).") + f"""</h2>
<div class="scroll"><table class="results"><thead><tr><th>Resolution</th><th>Result</th>
  <th class="num">Effective Hz {_info('Lowest effective frame rate of any camera: frames recorded divided by recording time.')}</th>
  <th class="num">Frames lost {_info('Frames the camera captured that never reached the recording, worst camera, out of the frames recorded. Counted from the steady camera clock that sync.py fits: a lost frame leaves a permanent one-frame step. Regular timestamp gaps are not losses: those ticks simply had no new frame to hand over, because the camera captures slightly slower than it delivers.')}</th>
  <th class="num">Jitter ms {_info('Inter-camera timing jitter: how much the time offset between cameras wobbles (SD), worst pair. Under 5 ms is good.')}</th>
  <th>Summary</th></tr></thead><tbody>{rows}</tbody></table></div></section>""")
    # recommendations
    # recommendations: plain bullets; a red (fail) or amber (warning) "!" marks what needs fixing
    fix = {"fail": "Needs fixing", "warn": "Worth fixing"}
    parts.append('<section><h2>Recommendations ' + _info("Practical advice, most important first, based on every "
                 "check across all resolutions. A red ! needs fixing before recording; an amber ! is worth fixing.")
                 + '</h2><ul class="recs">' + "".join(
        f'<li class="{s if s in fix else ""}">'
        + (f'<span class="ex" role="img" aria-label="{fix[s]}" title="{fix[s]}">!</span>' if s in fix else "")
        + f'<b>{_esc(t)}.</b> {_esc(x)}</li>' for s, t, x in recs) + "</ul></section>")
    # comparison chart
    cats = [r["label"] for r in results]
    ser = []
    for j, c in enumerate(cam_ids):
        xs, ys, tips = [], [], []
        for i, r in enumerate(results):
            m = r["cams"].get(c)
            if m and "eff_rate_hz" in m:
                xs.append(i + (j - (len(cam_ids) - 1) / 2) * 0.08)
                ys.append(m["eff_rate_hz"])
                tips.append(f"camera {c} at {r['label']}\neffective {m['eff_rate_hz']:.3f} Hz\n"
                            f"frames lost: {m['lost_frames']} ({m['lost_pct']:.2f} %)\n"
                            f"timestamp gaps: {m['n_gaps']}{' (regular)' if m['gaps_periodic'] else ''}")
        ser.append(dict(name=f"camera {c}", color=color[c], x=xs, y=ys, tips=tips, r=9))
    allr = [y for s in ser for y in s["y"]] + [meta["fps"]]
    parts.append('<section><h2>Frame rate at each resolution ' + _info(
        "Effective frame rate of every camera at every resolution. Dots should sit on the dashed nominal line "
        "and on top of each other (identical cameras).") + "</h2>"
        + _legend([(f"camera {c}", color[c]) for c in cam_ids])
        + svg_chart(ser, "resolution", "frame rate (Hz)", xlim=(-0.5, len(cats) - 0.5),
                    ylim=(min(allr) - 0.6, max(allr) + 0.4), refs=[(meta["fps"], f"nominal {meta['fps']:g} Hz")],
                    cats=cats, h=360) + "</section>")
    # tabs per resolution
    tabs = "".join(f'<button class="tab{" on" if i == 0 else ""}" data-tab="r{i}" role="tab">{r["label"]}'
                   f'{_tag(r["verdict"], cls="sm")}</button>' for i, r in enumerate(results))
    panes = []
    for i, r in enumerate(results):
        row = lambda c: (f'<tr><td>{_tag(c["status"])}</td>'
                         f'<td><b>{_esc(c["name"])}</b> {_info(c["tip"])}</td><td class="num">{_esc(c["value"])}</td>'
                         f'<td class="det">{_esc(c["detail"])}</td></tr>')
        rows, used = "", set()
        for gname, ids in CHECK_GROUPS + [("Other", tuple(c["id"] for c in r["checks"]))]:
            grp = [c for c in r["checks"] if c["id"] in ids and c["id"] not in used]
            if grp:
                used.update(c["id"] for c in grp)
                rows += f'<tr class="grp"><th colspan="4">{_esc(gname)}</th></tr>' + "".join(map(row, grp))
        cam_rows = "".join(
            f'<tr><td><i class="sw" style="background:{color[c]}"></i>camera {c}</td>'
            f'<td>{_esc(m["info"].get("width"))}x{_esc(m["info"].get("height"))}</td>'
            f'<td>{_fmt(m["info"].get("fps_reported"))}</td><td>{_esc(m["info"].get("fourcc"))}</td>'
            f'<td>{_esc(m["info"].get("backend"))}</td><td class="num">{m["frames"]}</td>'
            f'<td class="num">{_fmt(m.get("eff_rate_hz"), "{:.3f}")}</td>'
            f'<td class="num">{_fmt(m.get("median_dt_ms"))}</td><td class="num">{m.get("n_gaps", "–")}'
            f'{" (regular)" if m.get("gaps_periodic") else ""}</td>'
            f'<td class="num">{m.get("n_stalls", "–")}</td><td class="num">{_fmt(m.get("max_dt_ms"), "{:.0f}")}</td></tr>'
            for c, m in sorted(r["cams"].items()) if "eff_rate_hz" in m)
        charts_raw = _charts_html(r, color)
        cv = r.get("corrected_view")
        if cv:
            charts_block = (
                '<div class="viewbar"><span>Timing shown:</span>'
                '<button class="vt on" data-v="cor">Regular-gap pattern removed</button>'
                '<button class="vt" data-v="raw">As recorded</button> '
                + _info("The recorded timestamps contain a regular-gap pattern: frames are handed over on a "
                        "delivery tick slightly faster than the camera captures, so every ~1.25 s one interval "
                        "is doubled although no frame is lost. 'Regular-gap pattern removed' takes out only that "
                        "predictable delivery delay; real jitter, late frames, stalls and lost frames are still "
                        "shown. 'As recorded' shows the raw timestamps. (sync.py goes one step further and puts "
                        "every frame on the fitted capture clock.)")
                + '</div><div class="view" data-v="cor">' + _charts_html(cv, color, corrected=True) + '</div>'
                '<div class="view" data-v="raw" style="display:none">' + charts_raw + '</div>')
        else:
            charts_block = charts_raw
        panes.append(f"""
<div class="pane" id="r{i}" role="tabpanel" style="display:{'block' if i == 0 else 'none'}">
  <div class="inset {r['verdict']}">{_tag(r['verdict'])}<div><b>{_esc(r['suitability'][0])}</b>
    <p>{_esc(r['suitability'][1])}</p></div></div>
  <h3>Checks {_info('Each line is one test. Hover the (i) icons for what it measures and the pass/warning limits.')}</h3>
  <table class="checks"><tbody>{rows}</tbody></table>
  <h3>Cameras {_info('What each camera actually delivered. All rows should be identical apart from small differences in frame counts.')}</h3>
  <div class="scroll"><table class="cams"><thead><tr><th>camera</th><th>size</th><th>reported fps</th><th>format</th><th>backend</th>
    <th>frames</th><th>effective Hz</th><th>median interval ms</th><th>gaps</th><th>stalls</th><th>longest ms</th></tr></thead>
    <tbody>{cam_rows}</tbody></table></div>
  {charts_block}
</div>""")
    parts.append('<section><h2>Details per resolution ' + _info("Choose a resolution to see every check and chart.")
                 + f'</h2><div class="tabs" role="tablist">{tabs}</div>{"".join(panes)}</section>')
    foot = f"""<footer><div class="wrap">CamKit3D camera test · {_esc(meta['when'])} · OpenCV {_esc(meta['opencv'])} ·
    thresholds: frame rate within {TH['rate_deficit_pct'][0]:g}/{TH['rate_deficit_pct'][1]:g} %, jitter {TH['jitter_ms'][0]:g}/{TH['jitter_ms'][1]:g} ms (pass/warning)</div></footer>"""
    title = "Camera setup test" + (" (simulated)" if meta.get("simulated") else "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>{CSS}</style></head><body>{head}<main>{''.join(parts)}</main>{foot}<div id="tip" role="tooltip"></div>
<script>{JS}</script></body></html>"""


# Layout after the NHS design system: Arial/Frutiger, square corners, flat white
# panels on a grey page, rectangular status tags, inset text and joined tabs.
_LIGHT = ("--bg:#f7f5f7;--card:#fff;--fg:#17141a;--muted:#5d5866;--line:#d9d4dd;--grid:#ebe7ee;--axis:#9c96a3;"
          "--accent:#c2185b;--accent-2:#e91e63;--accent-dk:#880e4f;--accent-bg:#fce4ec;--head:#c2185b;"
          "--pass:#0a7d35;--pass-bg:#e3f5e9;--note:#a86200;--note-bg:#fff3d6;--warn:#c2410c;--warn-bg:#ffe6d5;"
          "--fail:#c62828;--fail-bg:#fde4e4;--info:#c2185b;--on-c:#fff;--tip-c:#9c4a6e;--tip-bg:#fdf4f8;--tip-line:#f5d6e4;--band:#0a7d3514;"
          "--cam0:#1d4ed8;--cam1:#ea580c;--cam2:#0d9488;--cam3:#7c3aed;--cam4:#ca8a04;--cam5:#111827;"
          "--pair0:#374151;--pair1:#7c3aed;--pair2:#0e7490;--pair3:#a16207;--pair4:#9f1239;--pair5:#166534")
_DARK = ("--bg:#121014;--card:#1c1a20;--fg:#f1eef4;--muted:#aaa3b3;--line:#3a3540;--grid:#2d2932;--axis:#5e5866;"
         "--accent:#f06292;--accent-2:#f48fb1;--accent-dk:#f8bbd0;--accent-bg:#3a1526;--head:#880e4f;"
         "--pass:#3fcf73;--pass-bg:#133222;--note:#f2b445;--note-bg:#3a2c10;--warn:#ff8a4c;--warn-bg:#3d1f10;"
         "--fail:#ff6b6b;--fail-bg:#3a1717;--info:#f06292;--on-c:#121014;--tip-c:#f3c1d6;--tip-bg:#241820;--tip-line:#4a2e3b;--band:#3fcf7322;"
         "--cam0:#5b8cff;--cam1:#fb7a2c;--cam2:#2dd4bf;--cam3:#a78bfa;--cam4:#facc15;--cam5:#e5e7eb;"
         "--pair0:#d1d5db;--pair1:#a78bfa;--pair2:#22d3ee;--pair3:#fbbf24;--pair4:#fb7185;--pair5:#4ade80")
CSS = f"""
:root{{{_LIGHT}}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{{_DARK}}}}}
:root[data-theme="dark"]{{{_DARK}}}
""" + """
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 Frutiger,"Frutiger Linotype",Arial,Helvetica,sans-serif}
.wrap,main{max-width:1180px;margin:0 auto;padding:0 16px}main{padding-bottom:32px}
.top{background:var(--head);color:#fff;padding:14px 0}.top .wrap{display:flex;align-items:center;gap:16px}
.logo{background:#fff;color:#c2185b;font-weight:700;font-size:20px;line-height:1;padding:6px 10px;letter-spacing:.3px}
.service{font-size:20px;font-weight:600}
.phase{background:var(--card);border-bottom:1px solid var(--line);padding:8px 0;font-size:15px}
h2{font-size:24px;line-height:1.25;margin:32px 0 12px;color:var(--accent)}
h3{font-size:19px;margin:24px 0 8px}
.facts{display:flex;flex-wrap:wrap;gap:0 32px;margin:16px 0;padding:6px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.facts>div{display:flex;gap:8px;padding:3px 0}
.facts dt{font-weight:700}.facts dd{margin:0;color:var(--muted)}
.pass{--c:var(--pass);--cb:var(--pass-bg)}.note{--c:var(--note);--cb:var(--note-bg)}.warn{--c:var(--warn);--cb:var(--warn-bg)}
.fail{--c:var(--fail);--cb:var(--fail-bg)}.tip{--c:var(--tip-c);--cb:var(--tip-bg)}.info{--c:var(--muted);--cb:transparent}
.panel{display:flex;width:fit-content;max-width:100%;margin:16px 0 0;background:var(--card);border:2px solid var(--c)}
.panel-word{background:var(--c);color:var(--on-c);font-size:18px;padding:8px 14px;display:flex;align-items:center}
.panel-body{padding:6px 14px;display:flex;flex-direction:column;line-height:1.35}.panel-body b{font-size:16px}.panel-body span{font-size:14px;color:var(--muted)}
.tag{display:inline-block;font-size:13px;font-weight:700;letter-spacing:.4px;line-height:1;padding:5px 8px;
  background:var(--cb);color:var(--c);border:1px solid var(--c);white-space:nowrap;text-align:center;min-width:64px}
.tag.tip{border-color:var(--tip-line)}
.tag.sm{font-size:11px;padding:3px 5px;min-width:0;margin-left:8px;vertical-align:1px}
table{border-collapse:collapse;width:100%;background:var(--card)}
td,th{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
thead th{font-size:14px;font-weight:700;border-bottom:2px solid var(--fg);vertical-align:bottom}
.num{font-variant-numeric:tabular-nums;font-weight:700;text-align:right}.det{color:var(--muted);font-size:15px}
.sub{font-weight:400;color:var(--muted);font-size:13px}
.results th[scope=row]{font-size:17px;white-space:nowrap}.results td:nth-child(2){width:90px}
.recs{margin:0;padding-left:28px}.recs li{margin:0 0 6px;padding-left:4px}.recs li::marker{color:var(--muted)}
.recs li.fail,.recs li.warn{list-style:none;position:relative}
.ex{position:absolute;left:-26px;top:2px;display:inline-flex;align-items:center;justify-content:center;width:19px;height:19px;border-radius:50%;background:var(--c);color:var(--on-c);font-weight:800;font-size:13px;line-height:1}
.recs li.warn .ex{background:var(--note)}
.tabs{display:flex;gap:4px;flex-wrap:wrap;margin-bottom:-1px;position:relative}
.tab{font:inherit;font-size:17px;font-weight:600;padding:9px 16px;border:1px solid var(--line);border-bottom:0;background:var(--grid);color:var(--fg);cursor:pointer}
.tab:hover{text-decoration:underline}.tab.on{background:var(--card);padding-bottom:10px;box-shadow:inset 0 4px 0 var(--accent)}
.pane{background:var(--card);border:1px solid var(--line);padding:16px 20px}
.inset{display:flex;gap:14px;align-items:flex-start;border-left:8px solid var(--c);padding:4px 0 4px 16px;margin:4px 0 8px}
.inset b{font-size:18px}.inset p{margin:2px 0 0}
tr.grp th{background:var(--accent-bg);color:var(--accent-dk);font-size:14px;text-transform:uppercase;letter-spacing:.8px;padding:5px 10px}
.checks .tag{border-radius:999px}.checks td:first-child{width:96px}.checks td:nth-child(2){width:320px}.checks td:nth-child(3){width:170px;text-align:left}
.pairs{width:auto;margin:14px 0 0;font-size:17px}.pairs td,.pairs th{padding:5px 16px}.pairs thead th{font-size:16px}
.cams td:first-child{white-space:nowrap}.scroll{overflow-x:auto}.sw{display:inline-block;width:12px;height:12px;margin-right:8px;vertical-align:-1px}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin:4px 0;font-weight:600;font-size:15px}.legend i{display:inline-block;width:14px;height:14px;margin-right:6px;vertical-align:-2px}
.chart{width:100%;height:auto;background:var(--card);border:1px solid var(--line)}.pane .chart{border:0}.chart .grid{stroke:var(--grid)}.chart .axis{stroke:var(--axis)}
.chart .tick{fill:var(--muted);font-size:15px}.chart .axlab{fill:var(--fg);font-size:16px;font-weight:600}
.chart .ref{stroke:var(--axis);stroke-dasharray:6 5;stroke-width:1.5}.chart .reflab{fill:var(--muted);font-size:14px;paint-order:stroke;stroke:var(--card);stroke-width:5px;stroke-linejoin:round}.chart .band{fill:var(--band)}
.chart .pt{stroke:var(--card);stroke-width:.8}.chart .pt:hover{stroke:var(--fg);stroke-width:2.5}
.ii{display:inline-flex;align-items:center;justify-content:center;width:19px;height:19px;border-radius:50%;background:var(--accent);color:#fff;font:700 12px Georgia,serif;font-style:italic;cursor:help;vertical-align:1px;margin-left:3px}
.ii:focus{outline:3px solid #ffeb3b;outline-offset:1px}
#tip{position:fixed;pointer-events:none;max-width:380px;background:#17141aee;border:1px solid #ffffff40;color:#fff;padding:8px 12px;font-size:15px;line-height:1.4;white-space:pre-line;display:none;z-index:9}
.viewbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:20px 0 4px;font-weight:700}
.vt{font:inherit;font-size:15px;font-weight:600;padding:6px 12px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
.vt.on{border-color:var(--accent);background:var(--accent);color:#fff}
footer{background:var(--card);border-top:4px solid var(--head);color:var(--muted);font-size:14px;padding:14px 0}
@media (max-width:640px){.pane{padding:12px}}
"""

JS = """
const tip=document.getElementById('tip');
function show(e,t){tip.textContent=t;tip.style.display='block';move(e)}
function move(e){const x=e.clientX||0,y=e.clientY||0,w=tip.offsetWidth,h=tip.offsetHeight;
 tip.style.left=Math.min(x+16,innerWidth-w-8)+'px';tip.style.top=(y+h+24>innerHeight?y-h-14:y+18)+'px'}
document.addEventListener('mouseover',e=>{const el=e.target.closest('[data-tip]');if(el&&el.dataset.tip)show(e,el.dataset.tip)});
document.addEventListener('mousemove',e=>{if(tip.style.display==='block')move(e)});
document.addEventListener('mouseout',e=>{if(e.target.closest('[data-tip]'))tip.style.display='none'});
document.addEventListener('focusin',e=>{const el=e.target.closest('.ii');if(el){const r=el.getBoundingClientRect();show({clientX:r.left,clientY:r.bottom},el.dataset.tip)}});
document.addEventListener('focusout',()=>tip.style.display='none');
document.querySelectorAll('.vt').forEach(b=>b.addEventListener('click',()=>{
 const pane=b.closest('.pane');
 pane.querySelectorAll('.vt').forEach(x=>x.classList.toggle('on',x===b));
 pane.querySelectorAll('.view').forEach(v=>v.style.display=v.dataset.v===b.dataset.v?'block':'none')}));
document.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>{
 document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x===b));
 document.querySelectorAll('.pane').forEach(p=>p.style.display=p.id===b.dataset.tab?'block':'none')}));
"""


# ═══════════════════════════════════════════════════════════════════════════════
#  SIMULATED SETUPS
# ═══════════════════════════════════════════════════════════════════════════════
SCENARIOS = {
    "ideal": "three identical cameras, steady 30 Hz, no drops, well aligned",
    "mismatched": "camera 2 is a different model (other size, 25 Hz, other pixel format)",
    "usb_bandwidth": "too many cameras on one USB controller: drops rise with resolution",
    "low_light": "dim room: auto-exposure lengthens frames, frame rate sags and wanders",
    "host_stalls": "busy computer: all cameras stall together and the disk writer falls behind",
    "delivery_tick": "cameras capture at 29.5 Hz but frames are handed over on a 33.0 ms tick (regular "
                     "gaps); one camera silent at 1920x1080; two brief computer pauses, one losing a frame",
}


def _info_dict(w, h, fps, fourcc="MJPG", backend="MSMF", name=None):
    return {"backend": backend, "width": w, "height": h, "fps_reported": fps, "fourcc": fourcc, "name": name}


def _simulate_delivery_tick(rr: ResolutionRun, cams, rng) -> ResolutionRun:
    """Capture every 33.9 ms (29.5 Hz), delivery on a fixed 33.0 ms tick ~38 ms after capture.

    The last camera is silent at 1920x1080 (USB bandwidth) and two brief pauses hit all
    cameras together, the second losing one frame.
    """
    if rr.width * rr.height >= 1920 * 1080:
        rr.silent_cams = [cams[-1]]
        cams = cams[:-1]
    T = 0.033
    pauses = [(8.05, 0.030, False), (19.6, 0.070, True)]      # start (s), length (s), loses a frame
    for c in cams:
        P = 1 / 29.502 * (1 + rng.normal(0, 3e-5))
        t0 = 100 + rng.uniform(0, P)
        n = int(rr.duration_s / P)
        cap = t0 + np.arange(n) * P + rng.normal(0, 0.15e-3, n)
        ph = 100 + rng.uniform(0, T)
        t = ph + np.ceil((cap + 0.038 - ph) / T) * T + rng.normal(0, 0.45e-3, n)
        keep = np.ones(n, bool)
        for st, d, lose in pauses:
            m = np.where((t - t0 > st) & (t - t0 < st + d))[0]
            if len(m):
                t[m] = t0 + st + d + np.arange(len(m)) * 0.002     # released in a burst after the pause
                if lose:
                    keep[m[0]] = False
        t = np.maximum.accumulate(t[keep] + np.arange(keep.sum()) * 1e-9)
        wait = np.full(len(t), 25.0) + rng.normal(0, 3, len(t))
        rr.cams.append(CameraRun(c, t, _info_dict(rr.width, rr.height, 30.0, "n/a", "AVFOUNDATION"),
                                 video_frames=len(t), n_queue_full=0, grab_wait_ms=wait))
    return rr


def simulate(scenario: str, cams=(0, 1, 2), resolutions=((1920, 1080), (1280, 720), (640, 480)),
             fps=30.0, duration=30.0, seed=0) -> List[ResolutionRun]:
    """Synthetic test recordings of a typical good or faulty setup (see ``SCENARIOS``)."""
    rng = np.random.default_rng(seed)
    if scenario == "delivery_tick":
        resolutions = ((1920, 1080), (1280, 720), (1024, 576), (640, 480))
    runs = []
    for (w, h) in resolutions:
        rr = ResolutionRun(w, h, fps, duration)
        pix = w * h / (1920 * 1080)
        if scenario == "delivery_tick":
            runs.append(_simulate_delivery_tick(rr, cams, rng))
            continue
        stall_times = sorted(rng.uniform(2, duration - 2, int(duration / 7))) if scenario == "host_stalls" else []
        stall_durs = rng.uniform(0.15, 0.45, len(stall_times))
        for c in cams:
            rate, jit, info = fps * (1 + rng.normal(0, 2e-5)), 0.4e-3, _info_dict(w, h, fps)
            t0 = 100 + rng.uniform(0, 1 / fps)
            n_q = 0
            if scenario == "mismatched" and c == cams[-1]:
                rate, info = 25.0, _info_dict(min(w, 1280), min(h, 720), 25.0, "YUY2", "MSMF", "Other Webcam HD")
            if scenario == "low_light":
                # frame period = max(1/fps, exposure); exposure wanders with light level
                tt, t = [], t0
                while t < t0 + duration:
                    tt.append(t)
                    expo = 0.028 + 0.016 * (0.5 + 0.5 * np.sin(2 * np.pi * (t - t0) / (18 + 4 * c) + c))
                    t += max(1 / fps, expo + 0.0035) + rng.normal(0, 0.3e-3)
                t = np.array(tt)
            else:
                t = t0 + np.arange(int(duration * rate)) / rate + rng.normal(0, jit, int(duration * rate))
                t.sort()
            keep = np.ones(len(t), bool)
            if scenario == "usb_bandwidth":
                p_drop = 0.06 if pix > 0.9 else (0.006 if pix > 0.4 else 0.0)
                i = 0
                while i < len(t):
                    if rng.random() < p_drop:
                        k = rng.integers(1, 4)
                        keep[i:i + k] = False
                        i += k
                    i += 1
            if scenario == "host_stalls":
                for st, dur in zip(stall_times, stall_durs):
                    keep &= ~((t - t0 > st) & (t - t0 < st + dur))
                if pix > 0.9:
                    n_q = int(rng.integers(5, 25))
            t = t[keep]
            if scenario == "host_stalls" and len(t):
                for st in stall_times:  # frames released in a burst after each stall
                    j = np.searchsorted(t - t0, st)
                    t[j:j + 3] = t[j] + np.array([0, 0.004, 0.008])[:len(t[j:j + 3])]
                t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-9)
            wait = np.full(len(t), 1000 / fps * 0.95) + rng.normal(0, 1, len(t))
            if scenario == "host_stalls":
                wait[rng.random(len(t)) < 0.12] = 0.3
            rr.cams.append(CameraRun(c, t, info, video_frames=len(t) - (n_q if scenario == "host_stalls" else 0),
                                     n_queue_full=n_q, grab_wait_ms=wait))
        runs.append(rr)
    return runs


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINTS
# ═══════════════════════════════════════════════════════════════════════════════
def print_results(r: dict):
    say_head(f"Results at {r['label']}")
    for c in r["checks"]:
        say(c["status"] if c["status"] != "info" else "info",
            f"{c['name']}: {_c(c['value'], '1')}  " + _c(f"({c['detail']})", "2"))
    s = r["verdict"]
    print("\n  " + _c(f" {STATUS_WORD[s]} ", {"pass": "1;42;30", "note": "1;43;30", "warn": "1;43;30", "fail": "1;41;37"}.get(s, "1"))
          + "  " + _c(r["suitability"][0], "1") + "\n     " + r["suitability"][1])


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if k not in ("intervals",)}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _runs_to_raw(runs: List[ResolutionRun]) -> list:
    return [{"width": rr.width, "height": rr.height, "fps": rr.fps, "duration_s": rr.duration_s,
             "failed_cams": rr.failed_cams, "silent_cams": rr.silent_cams,
             "cams": [{"cam_id": c.cam_id, "t": np.round(c.t, 7).tolist(), "info": c.info,
                       "video_frames": c.video_frames, "n_queue_full": c.n_queue_full,
                       "grab_wait_ms": None if c.grab_wait_ms is None else np.round(c.grab_wait_ms, 3).tolist()}
                      for c in rr.cams]} for rr in runs]


def _raw_to_runs(raw: list) -> List[ResolutionRun]:
    runs = []
    for r in raw:
        rr = ResolutionRun(r["width"], r["height"], r["fps"], r["duration_s"],
                           failed_cams=list(r.get("failed_cams", [])), silent_cams=list(r.get("silent_cams", [])))
        for c in r["cams"]:
            rr.cams.append(CameraRun(c["cam_id"], np.asarray(c["t"], float), c["info"], c.get("video_frames"),
                                     int(c.get("n_queue_full", 0)),
                                     None if c.get("grab_wait_ms") is None else np.asarray(c["grab_wait_ms"], float)))
        runs.append(rr)
    return runs


def write_outputs(results, recs, meta, out_dir: Path, stem: str, runs: Optional[List[ResolutionRun]] = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_html = out_dir / f"{stem}.html"
    p_html.write_text(build_report(results, recs, meta), encoding="utf-8")
    slim = []
    for r in results:
        r2 = dict(r)
        r2.pop("corrected_view", None)
        r2["pairs"] = [{k: v for k, v in p.items() if k not in ("resid_t", "resid_ms")} for p in r["pairs"]]
        r2["cams"] = {c: {k: v for k, v in m.items() if k not in ("rate_win_t", "rate_win")} for c, m in r["cams"].items()}
        slim.append(r2)
    (out_dir / f"{stem}.json").write_text(json.dumps(_jsonable(
        {"meta": meta, "thresholds": TH, "results": slim, "recommendations": recs,
         "raw_runs": _runs_to_raw(runs) if runs else None})))
    return p_html


def run_camera_test(cams: Sequence[int] = (0, 1, 2), resolutions="auto",
                    fps: float = 30.0, duration: float = 30.0, out_dir="camera_tests", keep_videos: bool = False,
                    warmup: float = 3.0) -> Path:
    """Record and analyse a camera setup, and write the report.

    Parameters
    ----------
    cams : sequence of int
        Camera indices to test.
    resolutions : list of (int, int) or "auto"
        Sizes to test; "auto" probes the sizes the first camera supports and tests a
        representative set.
    fps : float
        Requested frame rate, also the rate results are judged against. Cameras with
        fixed modes ignore the request.
    duration : float
        Seconds recorded per resolution.
    out_dir : str or Path
        Folder for the HTML and JSON report.
    keep_videos : bool
        Keep the test recordings instead of deleting them.
    warmup : float
        Seconds discarded before each recording while exposure settles.

    Returns
    -------
    Path
        The HTML report.
    """
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    out_dir = Path(out_dir)
    stamp = datetime.now()
    work = out_dir / f"camera_test_{stamp:%Y%m%d_%H%M%S}_recordings"
    say_head("CamKit3D camera setup test")
    print(f"  {stamp:%A %d %B %Y, %H:%M:%S}")
    print(f"  {platform.platform()} · Python {platform.python_version()} · OpenCV {cv2.__version__}")
    models = camera_models()
    print(f"  Video devices reported by the system: {_summarise_models(models)}")
    supported = None
    if isinstance(resolutions, str) and resolutions == "auto":
        say_head("Finding supported resolutions")
        supported = probe_supported_resolutions(cams[0])
        if supported:
            say("pass", f"camera {cams[0]} delivers: " + ", ".join(f"{w}x{h}" for w, h in supported))
            resolutions = choose_resolutions(supported)
        else:
            say("warn", f"camera {cams[0]} delivered none of the common sizes; using its default size")
            cap = cv2.VideoCapture(cams[0])
            ok, f = cap.read()
            cap.release()
            resolutions = [(f.shape[1], f.shape[0])] if ok else [(1280, 720)]
        print("  Testing: " + ", ".join(f"{w}x{h}" for w, h in resolutions)
              + _c("   (choose your own with --resolutions WxH ...)", "2"))
    print(f"  Cameras {list(cams)} · resolutions {', '.join(f'{w}x{h}' for w, h in resolutions)} · "
          f"{duration:g} s each at {fps:g} fps")
    print("  Keep the scene lit as it will be for real recordings; movement in view is fine.")
    results, runs = [], []
    for (w, h) in resolutions:
        say_head(f"Recording at {w}x{h}")
        rr = record_resolution(cams, w, h, fps, duration, work, warmup)
        runs.append(rr)
        print("  Analysing ...")
        r = analyse_resolution(rr)
        results.append(r)
        print_results(r)
    recs = recommendations(results)
    say_head("Recommendations")
    for s, title, text in recs:
        say(s, _c(title, "1") + "\n     " + text)
    meta = {"when": f"{stamp:%A %d %B %Y, %H:%M:%S}", "system": f"{platform.system()} {platform.release()} · "
            f"Python {platform.python_version()}", "opencv": cv2.__version__, "fps": fps, "duration": duration,
            "cams": list(cams), "simulated": None, "models": _summarise_models(models),
            "supported": None if supported is None else [f"{w}x{h}" for w, h in supported]}
    path = write_outputs(results, recs, meta, out_dir, f"camera_test_{stamp:%Y%m%d_%H%M%S}", runs)
    if not keep_videos:
        shutil.rmtree(work, ignore_errors=True)
    else:
        print(f"\n  Test recordings kept in {work}")
    say_head("Report")
    print(f"  {_c(str(path.resolve()), '1;4')}\n  (open in a web browser; hover the (i) icons and data points)")
    return path


def run_simulation(scenario: str, out_dir="camera_tests", fps=30.0, duration=30.0) -> Path:
    """Write an example report from simulated data (no cameras needed); returns the HTML path."""
    stamp = datetime.now()
    runs = simulate(scenario, fps=fps, duration=duration)
    results = [analyse_resolution(rr) for rr in runs]
    recs = recommendations(results)
    meta = {"when": f"{stamp:%A %d %B %Y, %H:%M:%S}", "system": "simulated data", "opencv": cv2.__version__,
            "fps": fps, "duration": duration, "cams": [0, 1, 2],
            "simulated": f"{scenario}: {SCENARIOS[scenario]}"}
    say_head(f"SIMULATED: {scenario} ({SCENARIOS[scenario]})")
    for r in results:
        say(r["verdict"], f"{r['label']}: {r['suitability'][0]}")
    return write_outputs(results, recs, meta, Path(out_dir), f"camera_test_SIMULATED_{scenario}_{stamp:%Y%m%d_%H%M%S}", runs)


def reanalyse(json_path, out_dir=None) -> Path:
    """Re-run the analysis on a previous test's JSON (stored timestamps) and write a new report."""
    j = json.loads(Path(json_path).read_text())
    if not j.get("raw_runs"):
        raise SystemExit("This JSON has no raw timestamps (made by an older version); re-run the test.")
    runs = _raw_to_runs(j["raw_runs"])
    results = [analyse_resolution(rr) for rr in runs]
    for r in results:
        print_results(r)
    recs = recommendations(results)
    say_head("Recommendations")
    for s_, title, text in recs:
        say(s_, _c(title, "1") + "\n     " + text)
    out = Path(out_dir) if out_dir else Path(json_path).parent
    stem = Path(json_path).stem + "_reanalysed"
    p = write_outputs(results, recs, j["meta"], out, stem, runs)
    print(f"\n  {_c(str(p.resolve()), '1;4')}")
    return p


def _parse_res(s: str):
    if s.lower() == "auto":
        return "auto"
    w, h = s.lower().split("x")
    return int(w), int(h)


def main(argv=None):
    """Command-line entry point (``camkit3d-camera-check``)."""
    ap = argparse.ArgumentParser(prog="camkit3d-camera-check",
                                 description="Test a multi-camera setup with a short recording and write an HTML report.")
    ap.add_argument("--cams", type=int, nargs="+", default=[0, 1, 2], help="camera indices (default 0 1 2)")
    ap.add_argument("--resolutions", type=_parse_res, nargs="+", default=["auto"],
                    help="resolutions to test, e.g. 1920x1080 1024x576, or 'auto' (default): probe which sizes "
                         "the cameras support and test a representative set")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="frame rate to request and judge against, e.g. 29.5 (default 30). Cameras with fixed "
                         "modes ignore the request, but results and video files use this rate")
    ap.add_argument("--duration", type=float, default=30.0, help="seconds recorded per resolution (default 30)")
    ap.add_argument("--warmup", type=float, default=3.0, help="seconds to let exposure settle before recording")
    ap.add_argument("--out", default="camera_tests", help="output folder for the report (default ./camera_tests)")
    ap.add_argument("--keep-videos", action="store_true", help="keep the test recordings")
    ap.add_argument("--simulate", choices=list(SCENARIOS) + ["all"],
                    help="write example reports from simulated data instead of recording")
    ap.add_argument("--reanalyse", metavar="JSON", help="rebuild the report from a previous test's .json file")
    a = ap.parse_args(argv)
    if a.reanalyse:
        reanalyse(a.reanalyse, None if a.out == "camera_tests" else a.out)
        return
    if a.simulate:
        for s in (SCENARIOS if a.simulate == "all" else [a.simulate]):
            p = run_simulation(s, a.out, a.fps, a.duration)
            print(f"  -> {p.resolve()}")
        return
    res = "auto" if "auto" in a.resolutions else a.resolutions
    run_camera_test(a.cams, res, a.fps, a.duration, a.out, a.keep_videos, a.warmup)


if __name__ == "__main__":
    main()
