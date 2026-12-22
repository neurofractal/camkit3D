"""Synchronized multi-camera video recorder for CamKit3D.

Records video from several USB webcams at once for markerless 3D motion
capture. The design emphasises time-locking so that webcam data can be
aligned with wearable brain imaging (OPM-MEG, EEG), eye-tracking or 
physiology. It also separates webcam connecting from recording, which is 
useful for experiments with multiple trials.

Key features:

- Staged workflow. ``connect_cameras()`` → ``preview_cameras()`` →
  ``start_recording()`` / ``stop_recording()`` (once per trial) →
  ``disconnect_cameras()``. The cameras keep running between trials.
- Precise time-locking. Starting and stopping recording is split into 
  opening/closing the files (slow), then all cameras are switched on 
  or off together, within microseconds of each other. Every frame is 
  timestamped on a steady clock the instant it arrives.
- Phase-aligned start. The cameras' capture clocks barely drift apart
  (< 0.1 ms/min), but each one's capture timing is fixed by the moment it is
  opened. ``connect_cameras()`` (``start_mode="sequential"``, the default)
  opens each camera at the instant that puts its captures in step with the
  first camera: worst camera pair typically 4-10 ms across 5 cameras (in
  dejittered capture time), instead of ~16-29 ms. Connecting takes ~10.5 s,
  or ~15.5 s when a camera is restarted. ``start_mode="sequential_classic"``
  keeps the original start (~6 s). Start delays are learned at every
  phase-aligned connect. For a camera set or order with nothing learned yet,
  the recorder falls back to the classic start; learn the delays with
  ``scripts/learn_camera_delays.py`` (8 connects, ~2 min).
- Hardware triggers. Optional DataPixx digital triggers are sent the moment
  recording starts and stops, giving a shared t = 0 with external recordings.
  The send times are logged on the same clock as the frames.
- Easy connections. Each camera is opened independently, with a backend
  fallback on Windows; a camera that fails is reported and the others carry
  on.
- No dropped frames from disk delays. A separate writer thread saves frames,
  so pauses while the computer writes to disk never hold up capture.
- Simple output. Each camera's video is written to its own ``.avi`` file as
  MJPEG (Motion JPEG), with pure OpenCV and no FFmpeg dependency.
- Adjustable settings. Choose the cameras (``camera_ids``), resolution
  (``width``, ``height``), frame rate (``fps``), output folder
  (``base_output_dir``) and DataPixx trigger (``use_datapixx``, ``trigger``).

Quick-start::

    from camkit3d.recorder import MultiCamRecorder

    recorder = MultiCamRecorder(camera_ids=[0, 1, 2], width=1280, height=720, fps=30,
                                base_output_dir="./recordings")

    # Stage 1: connect to the webcams
    recorder.connect_cameras()

    # Stage 2: check the views (press q to close the window)
    recorder.preview_cameras(duration=60)

    # Stage 3: record a trial, and stop when you want (repeat for each trial)
    recorder.start_recording("trial_01")
    # ... run the trial ...
    recorder.stop_recording()

    recorder.start_recording("trial_02")
    # ... run the trial ...
    recorder.stop_recording()

    # Stage 4: disconnect at the end (releases the cameras and the DataPixx)
    recorder.disconnect_cameras()

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import cv2
import numpy as np
import threading
import queue
import time
import json
import collections
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def clock_anchor(n: int = 25) -> dict:
    """Pair time.perf_counter_ns() (frame-timestamp clock) with wall-clock time.

    Keeps the tightest of ``n`` bracketed readings. Wall time for any
    perf_counter timestamp t_ns is then
    ``time_ns + (t_ns - perf_counter_ns)``.
    """
    best = None
    for _ in range(n):
        p0 = time.perf_counter_ns()
        w = time.time_ns()
        p1 = time.perf_counter_ns()
        if best is None or (p1 - p0) < best[2]:
            best = (p0, w, p1 - p0, p1)
    p0, w, unc, p1 = best
    return {"perf_counter_ns": (p0 + p1) // 2, "time_ns": w, "uncertainty_ns": unc,
            "iso": datetime.fromtimestamp(w / 1e9).isoformat()}


def decode_fourcc(value) -> str:
    """Turn a CAP_PROP_FOURCC value into its four-character code (e.g. 'MJPG')."""
    v = int(value)
    if v <= 0:
        return "n/a"  # backend does not report it (e.g. AVFoundation)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() else str(v)


def _interval_summary(timestamps: List[float]) -> dict:
    """Effective rate, median interval and count of long intervals (>1.5x median)."""
    t = np.asarray(timestamps, dtype=float)
    d = np.diff(t)
    med = float(np.median(d))
    dur = float(t[-1] - t[0])
    return {"duration_s": dur, "rate_hz": (len(t) - 1) / dur if dur > 0 else float("nan"),
            "median_dt_ms": med * 1e3, "n_gaps": int(np.sum(d > 1.5 * med)),
            "n_nonpositive": int(np.sum(d <= 0))}


# ---------------------------------------------------------------------------
# DataPixx trigger helpers (only used when use_datapixx=True)
# ---------------------------------------------------------------------------
_dpx_available = False
try:
    from pypixxlib import _libdpx as dp
    _dpx_available = True
except ImportError:
    logger.info("pypixxlib not available — DataPixx triggers disabled")


def _dpx_send_trigger(trig: int):
    """Send a trigger value via DataPixx digital outputs.

    Args:
        trig: Trigger number (0 = all off, 1/2/3/... = specific trigger line)
    """
    if not _dpx_available:
        return

    if trig == 0:
        val = 0
    else:
        val = 1 << (2 * trig)  # trig 1 → bit 2, trig 2 → bit 4, etc.

    bit_mask = 0xFFFFFF
    dp.DPxSetDoutValue(val, bit_mask)
    dp.DPxWriteRegCache()


def _dpx_open():
    """Open DataPixx connection and ensure triggers start at 0."""
    if not _dpx_available:
        logger.info("DataPixx not available — skipping open")
        return

    dp.DPxOpen()
    if not dp.DPxIsReady():
        logger.warning("DataPixx not ready")
    _dpx_send_trigger(0)
    time.sleep(0.1)
    logger.info("DataPixx connection opened, triggers reset to 0")


def _dpx_close():
    """Ensure triggers are off and close DataPixx connection."""
    if not _dpx_available:
        return

    _dpx_send_trigger(0)
    dp.DPxClose()
    logger.info("DataPixx connection closed")


# ---------------------------------------------------------------------------
# Phase-aligned start helpers
# ---------------------------------------------------------------------------
#
# Two clocks are involved (measured on 5 x EMEET C960, macOS):
#
# - Capture: each camera takes a picture every 33.895 ms (29.50 Hz), whatever
#   frame rate is requested. Verified against a millisecond clock filmed on
#   screen: what a frame shows matches its dejittered time in sync.py.
# - Hand-over: finished pictures are sent to the computer only on a fixed
#   33.0 ms USB tick, so each waits 0-33 ms; that wait is what sync.py's
#   dejittering removes (and the regular gap every ~1.25 s).
#
# Capture clocks of cameras on one computer drift apart by < 0.1 ms/min, so
# the gap between two cameras' capture times is effectively fixed when each
# stream starts. It is decided by the moment ``cv2.VideoCapture()`` is called:
# pictures are taken at ``t_open + L (mod period)``, where ``L`` (the "start
# latency") is reproducible for a given camera and open order to about
# +-2 ms (one of the two cameras sharing a USB bus is less steady, +-4 ms).
# It changes with the open order, by up to half a frame. The
# phase-aligned start measures the reference camera's capture phase, then
# opens every other camera at the instant that puts its captures in step with
# the reference. Each camera's ``L`` is learned from past starts (per open
# order, and separately for restarts) and kept in a small cache file, so the
# alignment improves after the first session. If 3 starts in a row land well
# away from the learned value (> 6 ms, agreeing), the setup has changed and
# the old history is dropped (see ``_add_start``).
#
# Capture phase is read from arrival times: within each ~1.25 s cycle of the
# hand-over wait, one frame waits almost nothing, so the earliest-arriving
# frame (after removing k x period) marks the capture phase to within ~1 ms.

DEFAULT_FRAME_PERIOD_S = 0.0338953  # capture period (29.50 Hz), measured over 10 min
DEFAULT_START_LATENCY_S = 0.022     # typical capture L before any learning
DEFAULT_RESTART_LATENCY_S = 0.001   # typical L when reopening while others stream
_LATENCY_HISTORY = 30               # starts kept per camera in the cache
_PHASE_WINDOW_S = 1.5               # > one ~1.25 s hand-over cycle
DEFAULT_LATENCY_CACHE = Path.home() / ".camkit3d" / "camera_capture_latency.json"


def _wait_until(t: float) -> None:
    """Sleep until ``time.perf_counter() >= t`` (sub-ms; spins the last 2 ms)."""
    while True:
        d = t - time.perf_counter()
        if d <= 0:
            return
        if d > 0.003:
            time.sleep(d - 0.002)


def _wrap(x: float, period: float) -> float:
    """Wrap a time difference into [-period/2, period/2)."""
    return (x + period / 2) % period - period / 2


def _capture_phase(ts, period: float) -> Optional[float]:
    """Capture phase (s, in [0, period)) from arrival times ``ts`` covering at
    least one hand-over cycle (~1.25 s): the earliest arrival after removing
    k x period, i.e. the frame that waited least. A dropped frame only shifts
    later values by one period, which the modulo absorbs; late deliveries
    (busy computer) only raise values, so they do not move the minimum."""
    ts = np.asarray(ts, dtype=np.float64)
    if ts.size < 20:
        return None
    r = ts - np.arange(ts.size) * period
    return float(np.min(r) % period)


def _robust_phase(ts, period: float) -> Optional[float]:
    """Frame phase (s, in [0, period)) of timestamps ``ts``: circular mean,
    then refined by the median residual, so frames delivered late by a busy
    computer do not pull the estimate."""
    ts = np.asarray(ts, dtype=np.float64)
    if ts.size < 3:
        return None
    ang = 2 * np.pi * (ts % period) / period
    ph = (np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi) * period) % period
    for _ in range(2):
        r = (ts - ph + period / 2) % period - period / 2
        ph = (ph + np.median(r)) % period
    return float(ph)


def _prefix_key(opened_before) -> str:
    """Cache context for a camera opened straight after ``opened_before``
    (camera ids, in open order). A camera's start latency depends on what was
    opened before it, so camera sets that share the leading cameras (e.g.
    [0,1,2,3] and [0,1,2,3,4]) share what was learned."""
    return "prefix=" + ",".join(str(c) for c in opened_before)


def _load_latency_cache(path: Path) -> dict:
    data = {"cameras": {}}
    try:
        with open(path) as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            data = loaded
    except Exception:
        pass
    data.setdefault("cameras", {})
    ctx = data.setdefault("contexts", {})
    # Older caches keyed latencies by the full open order: move them to
    # per-prefix keys.
    for key in [k for k in ctx if k.startswith("order=")]:
        order = key[len("order="):].split(",")
        for i, cid in enumerate(order):
            obs = ctx[key].get(cid)
            if obs and i > 0:
                dst = ctx.setdefault(_prefix_key(order[:i]), {}).setdefault(cid, [])
                dst[:0] = obs
                del dst[:-_LATENCY_HISTORY]
        del ctx[key]
    return data


def _save_latency_cache(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.warning(f"Could not save camera start-latency cache {path}: {e}")


_MIN_LEARNED = 3   # starts needed before a camera's latency counts as learned
_CHANGE_MS = 6.0   # a start this far from the learned latency is "off"
_CHANGE_RUN = 3    # this many off starts in a row, agreeing, = the setup changed


def _add_start(obs: list, value: float, period: float, detect: bool = True) -> bool:
    """Append one observed start latency (s) to ``obs`` (kept to the last
    ``_LATENCY_HISTORY``). If the last ``_CHANGE_RUN`` starts, this one
    included, all land more than ``_CHANGE_MS`` from what was learned before
    them, on the same side and within ``2 * _CHANGE_MS`` of each other,
    something changed (e.g. a camera moved port): the older history is
    dropped so the new latency is used straight away. Returns True then."""
    obs.append(float(value % period))
    del obs[:-_LATENCY_HISTORY]
    k = _CHANGE_RUN
    if not detect or len(obs) < k + _MIN_LEARNED:
        return False
    before = _latency_estimate(obs[:-k], period)
    d = (np.asarray(obs[-k:]) - before + period / 2) % period - period / 2
    lim = _CHANGE_MS / 1e3
    if np.all(np.abs(d) > lim) and (np.all(d > 0) or np.all(d < 0)) and np.ptp(d) < 2 * lim:
        del obs[:-k]
        return True
    return False


def learned_start_latencies(camera_ids, latency_cache=None) -> Dict[int, Optional[dict]]:
    """What the phase-aligned start has learned for this camera order.

    Returns ``{camera_id: info}`` for every camera after the first (the
    reference, which needs no latency). ``info`` is ``None`` when nothing is
    learned yet, else a dict with ``latency_ms`` (learned start latency),
    ``n`` (starts recorded), ``sd_ms`` (circular SD of those starts),
    ``observations_ms`` and ``learned`` (``n >= 3``).
    """
    cache = _load_latency_cache(Path(latency_cache) if latency_cache else DEFAULT_LATENCY_CACHE)
    P = float(cache.get("period_s", DEFAULT_FRAME_PERIOD_S))
    ids = list(camera_ids)
    out: Dict[int, Optional[dict]] = {}
    for i, cid in enumerate(ids[1:], start=1):
        obs = cache["contexts"].get(_prefix_key(ids[:i]), {}).get(str(cid), [])
        if not obs:
            out[cid] = None
            continue
        L = _latency_estimate(obs, P)
        r = (np.asarray(obs) - L + P / 2) % P - P / 2
        out[cid] = {"latency_ms": L * 1e3, "n": len(obs), "sd_ms": float(np.std(r)) * 1e3,
                    "observations_ms": [round(o * 1e3, 2) for o in obs],
                    "learned": len(obs) >= _MIN_LEARNED}
    return out


def forget_start_latencies(camera_ids, latency_cache=None) -> None:
    """Delete what was learned for this camera order (and its restarts)."""
    path = Path(latency_cache) if latency_cache else DEFAULT_LATENCY_CACHE
    cache = _load_latency_cache(path)
    ids = list(camera_ids)
    for i, cid in enumerate(ids[1:], start=1):
        cache["contexts"].get(_prefix_key(ids[:i]), {}).pop(str(cid), None)
        cache["contexts"].get("restart", {}).pop(str(cid), None)
    cache["contexts"] = {k: v for k, v in cache["contexts"].items() if v}
    _save_latency_cache(path, cache)


def _latency_estimate(observations, period: float) -> Optional[float]:
    """Robust circular centre of past start latencies (s)."""
    if not observations:
        return None
    obs = np.asarray(observations[-_LATENCY_HISTORY:], dtype=np.float64)
    if obs.size < 3:   # too few for the robust estimate: plain circular mean
        ang = 2 * np.pi * (obs % period) / period
        return float((np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi) * period) % period)
    return _robust_phase(obs, period)


class CameraThread(threading.Thread):
    """Thread for capturing frames from a single camera"""
    
    def __init__(self, camera_id: int, width: int = 1280, height: int = 720, fps: float = 30):
        super().__init__()
        self.daemon = True  # Daemon thread for automatic cleanup
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        
        self.cap = None
        self.running = False
        self.recording = False
        self.is_connected = False
        
        # Recording
        self.video_writer = None
        self.frame_count = 0
        # Frame timestamps, seconds on time.perf_counter() (monotonic), taken
        # the instant grab() returns. Kept as a float list for sync.py.
        self.timestamps = []
        # Full per-frame timing, one tuple per written frame:
        # (t_grab_ns, t_grab_call_ns, t_retrieve_ns, driver_pos_msec)
        self.frame_timing = []
        self.n_queue_full = 0  # frames lost because the write queue was full
        self.capture_info = {}  # negotiated backend / format / fps
        self._lock = threading.Lock()  # Thread-safe operations
        self._stop_event = threading.Event()  # Clean shutdown signal
        
        # Write queue: decouples capture from disk I/O so that periodic
        # OS write-buffer flushes (~every 40 frames with MJPG at 720p)
        # cannot stall the capture thread and cause frame drops.
        self._write_queue = queue.Queue(maxsize=120)  # ~4s buffer at 30fps
        self._writer_thread = None
        self._writer_stop = threading.Event()
        
        # Keep last valid frame to avoid black flashes
        self.last_frame = None
        self.last_timestamp = None
        
        # Camera name
        self.camera_name = None

        # Recent grab() times (perf_counter seconds), kept whether or not we
        # are recording. Used by the phase-aligned start to measure each
        # camera's frame phase.
        self.grab_times = collections.deque(maxlen=600)
        # perf_counter time (s) at which cv2.VideoCapture() was called
        self.t_open = None
        
    def connect(self, at: Optional[float] = None) -> bool:
        """Connect to the camera.

        Args:
            at: optional ``time.perf_counter()`` time (s) at which to call
                ``cv2.VideoCapture()``. The camera's frame phase is set by
                the moment it is opened, so the phase-aligned start uses this
                to land each camera in step with the reference camera.
        """
        try:
            if at is not None:
                _wait_until(at)
            self.t_open = time.perf_counter()
            # Use default backend (MSMF on Windows) - DirectShow has frame drop issues
            self.cap = cv2.VideoCapture(self.camera_id)
            
            if not self.cap.isOpened():
                # Fallback to DirectShow
                self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
            
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera {self.camera_id}")
                return False
            
            # Try to get camera name
            self._detect_camera_name()
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            # NOTE: Do NOT set CAP_PROP_BUFFERSIZE=1, it causes the driver to
            # discard frames when the app can't read fast enough
            
            # Read actual (negotiated) properties. FPS is kept as a float:
            # int() would hide e.g. 29.97 or 29.5.
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
            self.capture_info = {
                "backend": self.cap.getBackendName(),
                "width": actual_width,
                "height": actual_height,
                "fps_reported": actual_fps,
                "fourcc": decode_fourcc(self.cap.get(cv2.CAP_PROP_FOURCC)),
                "auto_exposure": float(self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)),
                "exposure": float(self.cap.get(cv2.CAP_PROP_EXPOSURE)),
                "name": self.camera_name,
            }

            camera_info = f"Camera {self.camera_id}"
            if self.camera_name:
                camera_info += f" ({self.camera_name})"
            camera_info += (f": {actual_width}x{actual_height} @ {actual_fps:.3f}fps, "
                            f"{self.capture_info['fourcc']}, backend {self.capture_info['backend']}")
            logger.info(camera_info)
            
            self.is_connected = True
            return True
            
        except Exception as e:
            logger.error(f"Error connecting to camera {self.camera_id}: {e}")
            if self.cap:
                try:
                    self.cap.release()
                except:
                    pass
            return False
    
    def _detect_camera_name(self):
        """Try to detect camera name (Windows only)"""
        try:
            import platform
            if platform.system() == 'Windows':
                import subprocess
                # Use Windows PowerShell to get camera names
                result = subprocess.run(
                    ['powershell', '-Command', 
                     'Get-PnpDevice -Class Camera | Select-Object FriendlyName | Format-Table -HideTableHeaders'],
                    capture_output=True,
                    text=True,
                    timeout=2
                )
                if result.returncode == 0:
                    lines = [line.strip() for line in result.stdout.split('\n') if line.strip()]
                    if self.camera_id < len(lines):
                        self.camera_name = lines[self.camera_id]
                        return
        except Exception as e:
            logger.debug(f"Could not detect camera name: {e}")
        
        # Fallback: generic name
        self.camera_name = f"Camera {self.camera_id}"
    
    def _writer_loop(self):
        """Dedicated disk-writing thread. Drains the write queue and writes
        frames to the VideoWriter. This runs on its own thread so that
        periodic OS write-buffer flushes (which block for ~10-30ms) never
        stall the capture thread."""
        while not self._writer_stop.is_set():
            try:
                frame, timing = self._write_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if self.video_writer and self.video_writer.isOpened():
                    self.video_writer.write(frame)
                    self.frame_count += 1
                    self.timestamps.append(timing[0] / 1e9)
                    self.frame_timing.append(timing)
            except Exception as e:
                logger.error(f"Writer thread error for camera {self.camera_id}: {e}")
    
    def prepare_recording(self, output_path: Path) -> bool:
        """Phase 1 of starting a recording: do ALL the slow work (open the
        VideoWriter, reset counters, start the writer thread) but DO NOT begin
        capturing frames yet. self.recording stays False until arm_recording().

        Splitting prepare/arm lets MultiCamRecorder open every camera's writer
        first, then flip them all live near-simultaneously, so the cameras
        start within microseconds of each other instead of being staggered by
        the (~100 ms) cost of opening each writer in sequence.
        """
        # Reset the per-trial counters FIRST, before anything that can fail.
        # If prepare fails, stop_recording() still finalizes this camera, and
        # _save_metadata() would otherwise save the previous trial's timestamps
        # into this trial's folder.
        with self._lock:
            self.frame_count = 0
            self.timestamps = []
            self.frame_timing = []
            self.n_queue_full = 0

        if not self.is_connected:
            logger.error(f"Camera {self.camera_id} not connected")
            return False

        with self._lock:
            try:
                # Use MJPEG codec - most stable for OpenCV
                fourcc = cv2.VideoWriter_fourcc(*'MJPG')

                # Force .avi extension for MJPEG
                if output_path.suffix.lower() != '.avi':
                    output_path = output_path.with_suffix('.avi')

                self.video_writer = cv2.VideoWriter(
                    str(output_path),
                    fourcc,
                    self.fps,
                    (self.width, self.height)
                )

                if not self.video_writer or not self.video_writer.isOpened():
                    logger.error(f"Failed to open video writer for camera {self.camera_id}")
                    if self.video_writer:
                        try:
                            self.video_writer.release()
                        except:
                            pass
                    self.video_writer = None
                    return False

                # Clear the write queue (counters were reset above)
                while not self._write_queue.empty():
                    try:
                        self._write_queue.get_nowait()
                    except queue.Empty:
                        break

                # Start the dedicated writer thread. It will sit idle (the
                # capture loop only enqueues frames once self.recording is True),
                # so starting it here costs nothing but removes it from the
                # critical arm path.
                self._writer_stop.clear()
                self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
                self._writer_thread.start()

                logger.info(f"Camera {self.camera_id} prepared, writing to {output_path}")
                return True

            except Exception as e:
                logger.error(f"Error preparing recording on camera {self.camera_id}: {e}")
                if self.video_writer:
                    try:
                        self.video_writer.release()
                    except:
                        pass
                    self.video_writer = None
                return False

    def arm_recording(self) -> None:
        """Phase 2: flip the recording flag live. This is the ONLY thing that
        decides which frames land in the file, and it is a single attribute
        write, so calling it back-to-back across cameras starts them all within
        microseconds. Must be preceded by a successful prepare_recording()."""
        self.recording = True

    def start_recording(self, output_path: Path) -> bool:
        """Convenience: prepare + arm in one call (single-camera use).
        MultiCamRecorder does NOT use this; it calls prepare_recording() on
        every camera first, then arm_recording() on every camera, so the starts
        are simultaneous. Kept for backward compatibility / standalone use."""
        if not self.prepare_recording(output_path):
            return False
        self.arm_recording()
        logger.info(f"Camera {self.camera_id} recording")
        return True
    
    def disarm_recording(self) -> None:
        """Phase 1 of stopping: flip the recording flag off. This is the moment
        frame capture into the file actually ceases. A single attribute write,
        so MultiCamRecorder can disarm all cameras within microseconds of each
        other and fire the stop trigger immediately, BEFORE the slow teardown."""
        self.recording = False

    def finalize_recording(self) -> Tuple[int, List[float]]:
        """Phase 2 of stopping: the slow teardown (join writer thread, drain the
        queue, release the VideoWriter / finalise the .avi). Returns
        (frame_count, timestamps). Safe to call after disarm_recording(); also
        safe if disarm was never called (it just sets recording False again)."""
        with self._lock:
            self.recording = False

            # Signal writer thread to stop and wait for it to drain the queue
            self._writer_stop.set()
            if self._writer_thread and self._writer_thread.is_alive():
                self._writer_thread.join(timeout=5.0)

            # Drain any remaining frames in the write queue
            while not self._write_queue.empty():
                try:
                    frame, timing = self._write_queue.get_nowait()
                    if self.video_writer and self.video_writer.isOpened():
                        self.video_writer.write(frame)
                        self.frame_count += 1
                        self.timestamps.append(timing[0] / 1e9)
                        self.frame_timing.append(timing)
                except queue.Empty:
                    break
                except Exception as e:
                    logger.warning(f"Error draining write queue for camera {self.camera_id}: {e}")

            # Save stats before cleanup
            frame_count = self.frame_count
            timestamps = self.timestamps.copy()

            # Release video writer SAFELY
            if self.video_writer:
                try:
                    time.sleep(0.05)
                    if self.video_writer.isOpened():
                        self.video_writer.release()
                except Exception as e:
                    logger.warning(f"Error releasing video writer for camera {self.camera_id}: {e}")
                finally:
                    self.video_writer = None

            logger.info(f"Camera {self.camera_id} stopped recording: {frame_count} frames")

            return frame_count, timestamps

    def stop_recording(self) -> Tuple[int, List[float]]:
        """Convenience: disarm + finalize in one call (single-camera use).
        MultiCamRecorder does NOT use this; it disarms every camera first,
        fires the stop trigger, then finalizes each. Kept for compatibility."""
        self.disarm_recording()
        return self.finalize_recording()
    
    def run(self):
        """Main camera capture loop - capture thread never touches disk I/O"""
        self.running = True
        consecutive_failures = 0
        max_consecutive_failures = 10
        
        while self.running and not self._stop_event.is_set():
            if not self.is_connected:
                time.sleep(0.1)
                continue
            
            try:
                # grab() blocks until the backend hands over the next frame.
                # Timestamp it the instant grab() returns, on the monotonic
                # perf_counter clock (time.time() can jump/slew with NTP and
                # would also include retrieve()'s decode/convert time).
                t_call = time.perf_counter_ns()
                grabbed = self.cap.grab()
                t_grab = time.perf_counter_ns()

                if not grabbed:
                    consecutive_failures += 1
                    logger.warning(f"Failed to grab frame from camera {self.camera_id} ({consecutive_failures})")
                    
                    if consecutive_failures >= max_consecutive_failures:
                        logger.error(f"Camera {self.camera_id} has too many failures, stopping")
                        self.running = False
                        break
                    
                    time.sleep(0.01)
                    continue
                
                # Reset failure counter on success
                consecutive_failures = 0

                # Driver/backend sample time for this frame (ms), if the
                # backend provides one (0 on AVFoundation). Logged so it can
                # be compared with the host timestamp.
                driver_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)

                # retrieve() converts/decodes the grabbed frame
                ret, frame = self.cap.retrieve()
                t_retrieve = time.perf_counter_ns()
                if not ret or frame is None:
                    continue

                timing = (t_grab, t_call, t_retrieve, driver_ms)
                self.grab_times.append(t_grab / 1e9)

                # If recording, enqueue frame for the writer thread.
                # The writer thread handles all disk I/O on its own thread,
                # so periodic OS write-buffer flushes cannot stall us here.
                if self.recording:
                    try:
                        self._write_queue.put_nowait((frame, timing))
                    except queue.Full:
                        self.n_queue_full += 1
                        logger.warning(f"Camera {self.camera_id} write queue full - disk too slow")

                # Update latest frame for preview (atomic reference swap)
                self.last_frame = frame
                self.last_timestamp = t_grab / 1e9
                        
            except Exception as e:
                logger.error(f"Error in camera {self.camera_id} loop: {e}")
                time.sleep(0.05)
    
    def get_frame(self) -> Optional[Tuple[np.ndarray, float]]:
        """Get the latest frame (non-blocking) - returns most recent frame"""
        frame = self.last_frame
        ts = self.last_timestamp
        if frame is not None:
            return (frame, ts)
        return None
    
    def stop(self):
        """Stop the camera thread"""
        logger.info(f"Stopping camera {self.camera_id}...")
        
        # Signal thread to stop
        self.running = False
        self._stop_event.set()
        
        # Stop recording if active
        self.recording = False
        
        # Stop writer thread
        self._writer_stop.set()
        if self._writer_thread and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=3.0)
        
        # Give capture thread time to finish the process
        time.sleep(0.2)
        
        # Clean up video writer (writer thread is already stopped)
        if self.video_writer:
            try:
                if self.video_writer.isOpened():
                    self.video_writer.release()
            except Exception as e:
                logger.warning(f"Error releasing video writer for camera {self.camera_id}: {e}")
            finally:
                self.video_writer = None
        
        # Clean up camera capture
        if self.cap:
            try:
                if self.cap.isOpened():
                    self.cap.release()
            except Exception as e:
                logger.warning(f"Error releasing camera {self.camera_id}: {e}")
            finally:
                self.cap = None
        
        self.is_connected = False
        logger.info(f"Camera {self.camera_id} stopped successfully")


class MultiCamRecorder:
    """
    Multi-camera recorder with synchronized recording capability
    
    Features:
    - Pure OpenCV (no FFmpeg dependency for recording)
    - Enhanced error handling
    - Thread-safe operations
    - Graceful cleanup
    
    Workflow:
    1. Connect to cameras
    2. Record multiple trials
    3. Synchronize offline
    """
    
    def __init__(self, 
                 camera_ids: List[int] = None,
                 width: int = 1280,
                 height: int = 720,
                 fps: float = 30,
                 base_output_dir: str = "./recordings",
                 use_datapixx: bool = None,
                 trigger: int = 1,
                 start_mode: str = "sequential",
                 align_tolerance_ms: float = 6.0,
                 align_retries: int = 2,
                 latency_cache: Optional[str] = None,
                 require_learned: bool = True):
        """
        Initialize MultiCamRecorder
        
        Args:
            camera_ids: List of camera IDs to use (e.g., [0, 1, 2])
            width: Frame width
            height: Frame height
            fps: Frames per second
            base_output_dir: Base directory for recordings
            use_datapixx: If True, send DataPixx digital triggers on
                          recording start/stop (requires pypixxlib).
                          If None (default), auto-enables when trigger
                          is passed and pypixxlib is available.
            trigger: DataPixx trigger number (1, 2, 3, etc.)
            start_mode: how ``connect_cameras()`` starts the cameras.
                ``"sequential"`` (default): phase-aligned start. Cameras are
                opened one after another, each at the instant that puts its
                captures in step with the first camera, then checked; the
                worst camera pair is typically 4-10 ms apart in capture time
                (~10.5 s to connect, ~15.5 s if a camera is restarted).
                ``"sequential_classic"``: the original start (open one after
                another with a 0.2 s pause), which leaves cameras ~16-29 ms
                apart.
            align_tolerance_ms: in ``"sequential"`` mode, a camera further
                than this from the group's median phase is restarted (up to
                ``align_retries`` rounds, ~5 s each).
            align_retries: maximum restart rounds for out-of-step cameras.
            latency_cache: JSON file in which each camera's learned start
                latency is kept between sessions, per open order (default
                ``~/.camkit3d/camera_capture_latency.json``). Keep
                ``camera_ids`` in the same order between sessions: the start
                latency depends on what was opened before. A camera set that
                keeps the same leading cameras (e.g. [0, 1, 2, 3] after
                [0, 1, 2, 3, 4]) reuses what was learned.
            require_learned: in ``"sequential"`` mode, if any camera has no
                learned start latency for this camera order (fewer than 3
                past starts), connect with ``"sequential_classic"`` instead
                and log a warning. Learn them with
                ``scripts/learn_camera_delays.py``, or pass ``False`` to run
                the phase-aligned start anyway; every phase-aligned connect
                adds to what is learned.
        """
        self.camera_ids = camera_ids or [0]
        self.width = width
        self.height = height
        self.fps = fps
        self.base_output_dir = Path(base_output_dir)
        self.trigger = trigger
        if start_mode not in ("sequential", "sequential_classic"):
            raise ValueError("start_mode must be 'sequential' or 'sequential_classic'")
        self.start_mode = start_mode
        self.align_tolerance_ms = float(align_tolerance_ms)
        self.align_retries = int(align_retries)
        self.latency_cache = Path(latency_cache) if latency_cache else DEFAULT_LATENCY_CACHE
        self.require_learned = bool(require_learned)
        # Result of the last phase-aligned start (saved with each recording)
        self.start_alignment: Optional[dict] = None
        
        # Auto-detect: if use_datapixx not explicitly set, enable when
        # pypixxlib is available (user passing trigger= implies intent)
        if use_datapixx is None:
            self.use_datapixx = _dpx_available
        else:
            self.use_datapixx = use_datapixx
        
        self.cameras: Dict[int, CameraThread] = {}
        self.is_recording = False
        self.current_trial_name = None
        self.current_trial_dir = None
        # Recording-level timing events, all on time.perf_counter_ns(), plus
        # (perf_counter, wall-clock) anchors so wall time can be recovered.
        self._timing_events: Dict[str, object] = {}
        
        # Open DataPixx connection if enabled
        if self.use_datapixx:
            _dpx_open()
        
        logger.info(f"MultiCamRecorder initialized with cameras: {self.camera_ids}"
                     + (f", DataPixx trigger: {self.trigger}" if self.use_datapixx else ""))
    
    def connect_cameras(self) -> Dict[int, bool]:
        """
        Connect to all cameras, using ``self.start_mode``
        (``"sequential"`` = phase-aligned, ``"sequential_classic"`` = original).
        
        Returns:
            Dictionary of camera_id -> connection success
        """
        fallback = None
        if self.start_mode == "sequential" and len(self.camera_ids) > 1 and self.require_learned:
            info = learned_start_latencies(self.camera_ids, self.latency_cache)
            unlearned = [c for c, v in info.items() if not (v and v["learned"])]
            if unlearned:
                fallback = {"requested_start_mode": "sequential", "unlearned_cameras": unlearned}
                logger.warning(
                    f"No learned start latency for camera(s) {unlearned} with camera order "
                    f"{list(self.camera_ids)}: using start_mode='sequential_classic'. "
                    "Run scripts/learn_camera_delays.py to learn them.")
        if self.start_mode == "sequential" and fallback is None:
            results = self._connect_phase_aligned()
        else:
            results = self._connect_classic()
            if fallback:
                self.start_alignment.update(fallback)
        return self._reopen_silent_cameras(results)

    def _reopen_silent_cameras(self, results: Dict[int, bool]) -> Dict[int, bool]:
        """Reopen (once) any connected camera that has stopped delivering
        frames. Now and then a webcam opens and then fails every grab; its
        thread gives up after 10 failures and the camera would be missing
        from the recording."""
        def silent(cid):
            cam = self.cameras.get(cid)
            if cam is None or not cam.is_alive() or not cam.grab_times:
                return True
            return time.perf_counter() - cam.grab_times[-1] > 0.5

        time.sleep(0.3)
        bad = [c for c, ok in results.items() if ok and silent(c)]
        if not bad:
            return results
        logger.warning(f"Camera(s) {bad} connected but give no frames; reopening")
        for cid in bad:
            cam = self.cameras.pop(cid, None)
            if cam is not None:
                try:
                    cam.stop()
                    cam.join(timeout=3.0)
                except Exception as e:
                    logger.warning(f"Error stopping camera {cid}: {e}")
        time.sleep(1.0)
        for cid in bad:
            camera = CameraThread(cid, self.width, self.height, self.fps)
            results[cid] = bool(camera.connect())
            if results[cid]:
                self.cameras[cid] = camera
                camera.start()
        time.sleep(1.0)
        for cid in bad:
            if results[cid] and silent(cid):
                results[cid] = False
            if results[cid]:
                logger.warning(f"Camera {cid} reopened; its start phase was not aligned")
            else:
                logger.error(f"Camera {cid} still gives no frames")
        if isinstance(self.start_alignment, dict):
            self.start_alignment["reopened_silent"] = bad
        return results

    def _connect_classic(self) -> Dict[int, bool]:
        """Original start: open cameras one after another, 0.2 s apart."""
        self.start_alignment = {"start_mode": "sequential_classic"}
        results = {}
        
        for cam_id in self.camera_ids:
            logger.info(f"Connecting to camera {cam_id}...")
            
            camera = CameraThread(cam_id, self.width, self.height, self.fps)
            success = camera.connect()
            
            if success:
                self.cameras[cam_id] = camera
                camera.start()  # Start thread
                time.sleep(0.2)  # Small delay between camera starts
            
            results[cam_id] = success
        
        connected = sum(results.values())
        logger.info(f"Connected to {connected}/{len(self.camera_ids)} cameras")
        
        return results
    
    # ------------------------------------------------------------------
    # Phase-aligned start (start_mode="sequential")
    # ------------------------------------------------------------------
    def _measure_phases(self, cam_ids, settle: float = 1.0,
                        window: float = _PHASE_WINDOW_S) -> Dict[int, Optional[float]]:
        """Wait ``settle`` s (opening a camera briefly delays every camera's
        frame delivery), then measure each camera's capture phase over
        ``window`` s."""
        time.sleep(settle)
        t_a = time.perf_counter()
        time.sleep(window)
        t_b = time.perf_counter()
        out = {}
        for cid in cam_ids:
            ts = np.array(self.cameras[cid].grab_times)
            ts = ts[(ts >= t_a) & (ts < t_b)]
            out[cid] = _capture_phase(ts, self._period)
        return out

    def _open_at_phase(self, cam_id: int, target_phase: float, latency: float) -> Optional["CameraThread"]:
        """Open ``cam_id`` at the next instant t with t + latency == target_phase
        (mod period), start its capture thread and return it."""
        P = self._period
        now = time.perf_counter() + 0.003
        t = target_phase - latency
        at = t + np.ceil((now - t) / P) * P
        camera = CameraThread(cam_id, self.width, self.height, self.fps)
        if not camera.connect(at=at):
            return None
        self.cameras[cam_id] = camera
        camera.start()
        return camera

    def _connect_phase_aligned(self) -> Dict[int, bool]:
        """Phase-aligned start. See the "Phase-aligned start helpers" note
        near the top of this module for the reasoning."""
        t_start = time.perf_counter()
        cache = _load_latency_cache(self.latency_cache)
        self._period = float(cache.get("period_s", DEFAULT_FRAME_PERIOD_S))
        P = self._period
        results: Dict[int, bool] = {}

        # A camera's start latency depends on what was opened before it (it
        # moves by up to half a frame with the open order), so it is learned
        # per set of cameras opened before it, and separately for restarts.
        # Fallback: the camera's history in any context, then the default.
        def latency_for(cid, context):
            if context == "restart":
                # A restart starts much sooner than a first open (~0-3 ms mod a
                # frame for every camera measured), so a camera that was never
                # restarted borrows the other cameras' restart latencies.
                own = cache["contexts"].get("restart", {}).get(str(cid), [])
                pooled = [o for v in cache["contexts"].get("restart", {}).values() for o in v]
                for obs in (own, pooled):
                    L = _latency_estimate(obs, P)
                    if L is not None:
                        return L
                return DEFAULT_RESTART_LATENCY_S
            for obs in (cache["contexts"].get(context, {}).get(str(cid), []),
                        cache["cameras"].get(str(cid), [])):
                L = _latency_estimate(obs, P)
                if L is not None:
                    return L
            return DEFAULT_START_LATENCY_S

        def learn(cid, value, context):
            obs = cache["contexts"].setdefault(context, {}).setdefault(str(cid), [])
            if _add_start(obs, value, P):
                logger.warning(f"Camera {cid}'s start latency has changed (last {_CHANGE_RUN} starts "
                               f"near {_latency_estimate(obs, P) * 1e3:.1f} ms); relearning from those")
            _add_start(cache["cameras"].setdefault(str(cid), []), value, P, detect=False)

        # 1) Reference camera: the first one that opens.
        ref = None
        for cid in self.camera_ids:
            logger.info(f"Connecting to camera {cid} (reference)...")
            camera = CameraThread(cid, self.width, self.height, self.fps)
            if camera.connect():
                self.cameras[cid] = camera
                camera.start()
                results[cid] = True
                ref = cid
                break
            results[cid] = False
        if ref is None:
            logger.error("No camera could be opened")
            return results

        # 2) Measure the reference capture phase. Capture clocks barely drift
        #    (< 0.1 ms/min), so this phase holds for the session.
        target = self._measure_phases([ref], settle=1.0)[ref]
        if target is None:
            logger.warning("Reference camera gives no frames; falling back to classic start")
            target = 0.0

        # 3) Open the others one at a time, each at its scheduled instant.
        #    (Opening them in parallel makes the start latency unpredictable.)
        others = [c for c in self.camera_ids if c not in results]
        opened, context_of = [ref], {}
        for cid in others:
            context_of[cid] = _prefix_key(opened)
            L = latency_for(cid, context_of[cid])
            logger.info(f"Connecting to camera {cid} (scheduled, start latency {L*1e3:.1f} ms)...")
            results[cid] = self._open_at_phase(cid, target, L) is not None
            if results[cid]:
                opened.append(cid)

        # 4) Check, and learn each camera's start latency for next time.
        #    Once all cameras stream, the reference camera's frames arrive a
        #    few ms later than when it streamed alone. The latency is stored
        #    relative to where the reference ends up, which cancels that shift.
        live = [c for c in self.camera_ids if results.get(c)]
        ph = self._measure_phases(live)
        first_offsets = {}
        ref_shift = _wrap(ph[ref] - target, P) if ph.get(ref) is not None else 0.0
        for cid in live:
            if ph[cid] is None or ph.get(ref) is None:
                continue
            first_offsets[cid] = _wrap(ph[cid] - ph[ref], P) * 1e3
            if cid != ref:
                learn(cid, ph[cid] - self.cameras[cid].t_open - ref_shift, context_of[cid])

        # 5) Restart any camera clearly out of step with the group (rare once
        #    latencies are learned), aiming it at the group's median phase.
        #    The reference camera is restarted too when it is the odd one out
        #    (e.g. its phase moved while the others opened). At least two
        #    in-step cameras must stay running to aim at.
        restarted = []
        for _ in range(max(0, self.align_retries)):
            if ph.get(ref) is None:
                break
            offs = {c: _wrap(ph[c] - ph[ref], P) for c in live if ph.get(c) is not None}
            centre = float(np.median(list(offs.values())))
            bad = [c for c, o in offs.items() if abs(o - centre) * 1e3 > self.align_tolerance_ms]
            good = [c for c in offs if c not in bad]
            if not bad or len(good) < 2 or len(bad) >= len(good):   # only ever restart a minority
                break
            # an in-step camera to aim at, and to measure the shift against
            anchor = min(good, key=lambda c: abs(offs[c] - centre))
            target_now = (ph[anchor] + centre - offs[anchor]) % P
            logger.info(f"Restarting out-of-step camera(s) {bad}")
            for cid in bad:
                try:
                    self.cameras[cid].stop()
                    self.cameras[cid].join(timeout=3.0)
                except Exception as e:
                    logger.warning(f"Error stopping camera {cid}: {e}")
                self.cameras.pop(cid, None)
            time.sleep(1.0)  # a camera reopened straight after release starts unpredictably
            for cid in bad:
                if self._open_at_phase(cid, target_now, latency_for(cid, "restart")) is None:
                    results[cid] = False
                    live.remove(cid)
            restarted += bad
            if ref not in live:          # reference failed to reopen: measure against the anchor
                ref = anchor
            anchor_before = ph[anchor]
            ph = self._measure_phases(live)
            if ph.get(anchor) is None or ph.get(ref) is None:
                break
            shift = _wrap(ph[anchor] - anchor_before, P)
            for cid in bad:
                if cid in live and ph.get(cid) is not None:
                    learn(cid, ph[cid] - self.cameras[cid].t_open - shift, "restart")

        _save_latency_cache(self.latency_cache, cache)

        offsets = {c: _wrap(ph[c] - ph[ref], P) * 1e3 for c in live
                   if ph.get(c) is not None and ph.get(ref) is not None}
        spread = (max(offsets.values()) - min(offsets.values())) if offsets else float("nan")
        elapsed = time.perf_counter() - t_start
        self.start_alignment = {
            "start_mode": "sequential",
            "reference_camera": ref,
            "frame_period_ms": P * 1e3,
            "offsets_first_pass_ms": {str(c): round(v, 2) for c, v in first_offsets.items()},
            "offsets_ms": {str(c): round(v, 2) for c, v in offsets.items()},
            "spread_ms": round(spread, 2),
            "restarted": restarted,
            "connect_time_s": round(elapsed, 2),
        }
        logger.info("Phase offsets vs camera %s: %s ms (spread %.1f ms, %d restart(s), %.1f s)",
                    ref, ", ".join(f"cam{c} {v:+.1f}" for c, v in offsets.items()),
                    spread, len(restarted), elapsed)
        logger.info(f"Connected to {len(live)}/{len(self.camera_ids)} cameras")
        return results

    def start_recording(self, trial_name: Optional[str] = None) -> bool:
        """
        Start recording on all cameras
        
        Args:
            trial_name: Name for this trial (auto-generated if None)
            
        Returns:
            True if recording started successfully
        """
        if self.is_recording:
            logger.warning("Already recording!")
            return False
        
        if not self.cameras:
            logger.error("No cameras connected!")
            return False
        
        # Generate trial name
        if trial_name is None:
            trial_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        self.current_trial_name = trial_name
        self.current_trial_dir = self.base_output_dir / trial_name / "raw_videos"
        self.current_trial_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting recording: {trial_name}")
        
        # --- Phase 1: PREPARE every camera (slow: opens VideoWriters etc.) ---
        # Done sequentially, but no frames are captured yet, so the time taken
        # here does NOT stagger the recordings.
        prepared = []
        for cam_id, camera in self.cameras.items():
            output_path = self.current_trial_dir / f"camera_{cam_id}.avi"  # .avi for MJPEG
            if camera.prepare_recording(output_path):
                prepared.append(camera)
            else:
                logger.error(f"Camera {cam_id} failed to prepare; it will not record this trial")

        if not prepared:
            logger.error("Failed to prepare recording on any camera")
            return False

        # Pair perf_counter with wall-clock time (cheap, ~25 µs) BEFORE arming
        # so it does not sit between arming and the trigger.
        self._timing_events = {"anchor_start": clock_anchor()}

        # --- Phase 2: ARM every prepared camera as close to simultaneously as
        # possible. arm_recording() is a single attribute write, so this loop
        # flips all cameras live within microseconds of each other. ---
        for camera in prepared:
            camera.arm_recording()
        self._timing_events["armed_ns"] = time.perf_counter_ns()

        self.is_recording = True

        # --- Trigger fires IMMEDIATELY after all cameras are live, so the OPM
        # start trigger marks t=0 for the (now simultaneous) recordings.
        # The send is bracketed on perf_counter so the trigger edge can later
        # be placed on the same clock as the frame timestamps. ---
        if self.use_datapixx:
            t0 = time.perf_counter_ns()
            _dpx_send_trigger(self.trigger)
            t1 = time.perf_counter_ns()
            self._timing_events["trigger_start_ns"] = [t0, t1]
            threading.Timer(0.1, _dpx_send_trigger, args=(0,)).start()
            logger.info(f"Sent DataPixx trigger {self.trigger} pulse (start)")

        logger.info(f"Recording started on {len(prepared)} cameras")
        return True
    
    def stop_recording(self) -> Dict[int, Tuple[int, List[float]]]:
        """
        Stop recording on all cameras
        
        Returns:
            Dictionary of camera_id -> (frame_count, timestamps)
        """
        if not self.is_recording:
            logger.warning("Not currently recording!")
            return {}
        
        logger.info("Stopping recording...")

        # --- Phase 1: DISARM every camera near-simultaneously. This is the
        # moment capture into the files actually stops. Single attribute writes,
        # so all cameras cease within microseconds of each other. ---
        for cam_id, camera in self.cameras.items():
            camera.disarm_recording()
        self._timing_events["disarmed_ns"] = time.perf_counter_ns()

        self.is_recording = False

        # --- Trigger fires IMMEDIATELY, right after capture stops, BEFORE the
        # slow teardown, so the OPM stop edge marks when recording truly ended,
        # not when the files finished closing. ---
        if self.use_datapixx:
            t0 = time.perf_counter_ns()
            _dpx_send_trigger(self.trigger)
            t1 = time.perf_counter_ns()
            self._timing_events["trigger_stop_ns"] = [t0, t1]
            threading.Timer(0.1, _dpx_send_trigger, args=(0,)).start()
            logger.info(f"Sent DataPixx trigger {self.trigger} pulse (stop)")
        self._timing_events["anchor_stop"] = clock_anchor()

        # --- Phase 2: FINALIZE every camera (slow: join writer thread, drain
        # queue, release/finalise the .avi). Happens AFTER the trigger, so its
        # duration no longer inflates the trigger-to-trigger interval. ---
        results = {}
        for cam_id, camera in self.cameras.items():
            try:
                frame_count, timestamps = camera.finalize_recording()
                results[cam_id] = (frame_count, timestamps)
            except Exception as e:
                logger.error(f"Error finalizing recording for camera {cam_id}: {e}")
                results[cam_id] = (0, [])

        # Save metadata
        try:
            self._save_metadata(results)
        except Exception as e:
            logger.error(f"Error saving metadata: {e}")

        logger.info(f"Recording stopped: {self.current_trial_name}")

        return results
    
    def _save_metadata(self, recording_stats: Dict[int, Tuple[int, List[float]]]):
        """Save recording metadata and per-frame timing.

        Files written to the trial folder:

        - ``metadata.txt``: human-readable summary, including per-camera
          effective frame rate and timestamp-gap count.
        - ``camera_<id>_timestamps.npy``: one float64 per written frame,
          seconds on ``time.perf_counter()`` at the moment ``grab()``
          returned. Only differences are meaningful; use the anchors in
          ``recording_timing.json`` to convert to Unix time. (Recordings
          made before this change stored ``time.time()`` taken after
          ``retrieve()``.)
        - ``camera_<id>_frame_timing.npz``: ``t_grab_ns``,
          ``t_grab_call_ns``, ``t_retrieve_ns`` (int64 perf_counter ns) and
          ``driver_ms`` (backend ``CAP_PROP_POS_MSEC``), one per frame.
        - ``recording_timing.json``: clock anchors, arm/disarm times,
          DataPixx trigger send brackets and each camera's negotiated format.
        """
        trial_root = self.base_output_dir / self.current_trial_name
        metadata_path = trial_root / "metadata.txt"

        try:
            with open(metadata_path, 'w') as f:
                f.write(f"Trial: {self.current_trial_name}\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                f.write(f"Resolution: {self.width}x{self.height}\n")
                f.write(f"FPS: {self.fps}\n")
                f.write(f"Codec: MJPEG (.avi)\n")
                f.write("Timestamp clock: time.perf_counter (s) at grab(); "
                        "see recording_timing.json for wall-clock anchors\n\n")

                for cam_id, (frame_count, timestamps) in recording_stats.items():
                    f.write(f"Camera {cam_id}:\n")
                    f.write(f"  Frames: {frame_count}\n")
                    if timestamps and len(timestamps) > 2:
                        st = _interval_summary(timestamps)
                        f.write(f"  Duration: {st['duration_s']:.2f}s\n")
                        f.write(f"  Effective rate: {st['rate_hz']:.3f} Hz "
                                f"(median interval {st['median_dt_ms']:.2f} ms)\n")
                        f.write(f"  Timestamp gaps (>1.5x median): {st['n_gaps']}\n")
                        if st["n_nonpositive"]:
                            f.write(f"  WARNING non-increasing timestamps: {st['n_nonpositive']}\n")
                    cam = self.cameras.get(cam_id)
                    if cam is not None:
                        if cam.n_queue_full:
                            f.write(f"  Frames lost to full write queue: {cam.n_queue_full}\n")
                        if cam.capture_info:
                            ci = cam.capture_info
                            f.write(f"  Negotiated: {ci.get('width')}x{ci.get('height')} "
                                    f"@ {ci.get('fps_reported', float('nan')):.3f} fps, "
                                    f"{ci.get('fourcc')}, {ci.get('backend')}\n")
                    f.write("\n")

            # Per-camera timestamps (perf_counter seconds; sync.py reads these)
            for cam_id, (_, timestamps) in recording_stats.items():
                if timestamps and len(timestamps) > 0:
                    try:
                        np.save(trial_root / f"camera_{cam_id}_timestamps.npy",
                                np.array(timestamps, dtype=np.float64))
                    except Exception as e:
                        logger.error(f"Error saving timestamps for camera {cam_id}: {e}")

            # Full per-frame timing
            for cam_id, cam in self.cameras.items():
                ft = list(cam.frame_timing)
                if not ft:
                    continue
                try:
                    arr = np.array(ft, dtype=np.float64)
                    np.savez(
                        trial_root / f"camera_{cam_id}_frame_timing.npz",
                        t_grab_ns=np.array([r[0] for r in ft], dtype=np.int64),
                        t_grab_call_ns=np.array([r[1] for r in ft], dtype=np.int64),
                        t_retrieve_ns=np.array([r[2] for r in ft], dtype=np.int64),
                        driver_ms=arr[:, 3],
                    )
                except Exception as e:
                    logger.error(f"Error saving frame timing for camera {cam_id}: {e}")

            # Recording-level timing / clock anchors
            try:
                info = {
                    "timestamp_clock": "time.perf_counter",
                    "timestamp_event": "cv2.VideoCapture.grab() returned",
                    "events": self._timing_events,
                    "datapixx": bool(self.use_datapixx),
                    "start_alignment": self.start_alignment,
                    "cameras": {
                        str(cid): {**cam.capture_info, "n_queue_full": cam.n_queue_full}
                        for cid, cam in self.cameras.items()
                    },
                }
                with open(trial_root / "recording_timing.json", "w") as f:
                    json.dump(info, f, indent=2, default=str)
            except Exception as e:
                logger.error(f"Error saving recording_timing.json: {e}")
        except Exception as e:
            logger.error(f"Error in _save_metadata: {e}")
    
    def disconnect_cameras(self):
        """Disconnect all cameras"""
        logger.info("Disconnecting cameras...")
        
        # Stop recording if still active
        if self.is_recording:
            logger.warning("Still recording - stopping recording first")
            try:
                self.stop_recording()
            except Exception as e:
                logger.error(f"Error stopping recording during disconnect: {e}")
        
        # Give a moment for cleanup
        time.sleep(0.3)
        
        # Stop all camera threads
        for cam_id, camera in list(self.cameras.items()):
            try:
                camera.stop()
            except Exception as e:
                logger.error(f"Error stopping camera {cam_id}: {e}")
        
        # Wait for threads to finish
        for cam_id, camera in list(self.cameras.items()):
            try:
                camera.join(timeout=3.0)
                if camera.is_alive():
                    logger.warning(f"Camera {cam_id} thread did not stop cleanly")
            except Exception as e:
                logger.error(f"Error joining camera {cam_id} thread: {e}")
        
        # Clear camera dictionary
        self.cameras.clear()
        
        # Final cleanup delay
        time.sleep(0.2)
        
        # Force OpenCV cleanup
        try:
            cv2.destroyAllWindows()
        except:
            pass
        
        logger.info("All cameras disconnected successfully")
        
        # Close DataPixx connection if it was opened
        if self.use_datapixx:
            _dpx_close()
    
    def preview_cameras(self, duration: float = 5.0, preview_scale: float = 0.5, target_fps: int = 15):
        """
        Show preview in combined grid view with smooth playback
        
        Args:
            duration: Preview duration in seconds
            preview_scale: Scale factor for preview (0.5 = half size, faster)
            target_fps: Target display FPS (15 fps recommended for smooth preview)
        """
        if not self.cameras:
            logger.error("No cameras connected!")
            return

        num_cameras = len(self.cameras)
        
        # Camera symbols (ASCII art style that OpenCV can display)
        camera_symbols = ["[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[7]", "[8]", "[9]"]
        camera_colors = [
            (0, 255, 255),   # Cyan
            (255, 128, 0),   # Orange
            (128, 255, 0),   # Green-yellow
            (255, 0, 255),   # Magenta
            (0, 255, 128),   # Aqua
            (255, 255, 0),   # Yellow
            (128, 0, 255),   # Purple
            (255, 128, 255), # Pink
            (0, 128, 255),   # Light blue
        ]

        # Calculate scaled dimensions
        preview_width = int(self.width * preview_scale)
        preview_height = int(self.height * preview_scale)

        # Calculate grid layout
        if num_cameras == 1:
            grid_rows, grid_cols = 1, 1
        elif num_cameras == 2:
            grid_rows, grid_cols = 1, 2
        elif num_cameras == 3:
            grid_rows, grid_cols = 2, 2  # 2x2 with one empty
        elif num_cameras == 4:
            grid_rows, grid_cols = 2, 2
        elif num_cameras <= 6:
            grid_rows, grid_cols = 2, 3
        elif num_cameras <= 9:
            grid_rows, grid_cols = 3, 3
        else:
            grid_rows, grid_cols = 4, 4

        logger.info(f"Showing preview for {duration}s at ~{target_fps}fps (press 'q' to quit)...")
        logger.info(f"Preview resolution: {preview_width}x{preview_height} ({int(preview_scale*100)}% of original)")
        
        start_time = time.time()
        frame_interval = 1.0 / target_fps
        last_frame_time = time.time()
        
        # FPS tracking for each camera (actual camera FPS, not display FPS)
        fps_trackers = {cam_id: {'last_time': time.time(), 'frame_count': 0, 'fps': 0.0} 
                       for cam_id in self.cameras.keys()}

        try:
            while time.time() - start_time < duration:
                current_time = time.time()
                
                # Frame rate limiting for smooth display
                if current_time - last_frame_time < frame_interval:
                    time.sleep(0.001)  # Small sleep to prevent busy waiting
                    continue
                
                last_frame_time = current_time
                grid_frames = []
                
                for idx, cam_id in enumerate(sorted(self.cameras.keys())):
                    camera = self.cameras[cam_id]
                    frame_data = camera.get_frame()
                    
                    if frame_data:
                        frame, timestamp = frame_data
                        
                        # Downsample frame for preview
                        frame_preview = cv2.resize(frame, (preview_width, preview_height), 
                                                  interpolation=cv2.INTER_LINEAR)
                        
                        # Update FPS tracking
                        tracker = fps_trackers[cam_id]
                        tracker['frame_count'] += 1
                        time_diff = current_time - tracker['last_time']
                        
                        if time_diff >= 1.0:  # Update FPS every second
                            tracker['fps'] = tracker['frame_count'] / time_diff
                            tracker['frame_count'] = 0
                            tracker['last_time'] = current_time
                        
                        # Get symbol and color for this camera
                        symbol = camera_symbols[idx] if idx < len(camera_symbols) else f"[{idx+1}]"
                        color = camera_colors[idx % len(camera_colors)]
                        
                        # Get camera name
                        cam_name = camera.camera_name if camera.camera_name else f"Camera {cam_id}"
                        
                        # Add simple dark background for text (no expensive alpha blend)
                        text_bg_width = int(min(preview_width - 10, 450 * preview_scale))
                        text_bg_height = int(120 * preview_scale)
                        cv2.rectangle(frame_preview, (0, 0), (text_bg_width, text_bg_height), (0, 0, 0), -1)
                        
                        # Scaled text sizes
                        symbol_font_scale = 1.2 * preview_scale
                        label_font_scale = 0.6 * preview_scale
                        fps_font_scale = 0.55 * preview_scale
                        label_thickness = max(1, int(2 * preview_scale))
                        
                        # Camera symbol (large and colorful)
                        symbol_y = int(40 * preview_scale)
                        cv2.putText(frame_preview, symbol, (10, symbol_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, symbol_font_scale, 
                                  color, label_thickness + 1, cv2.LINE_AA)
                        
                        # Camera name (below symbol)
                        name_x = int(70 * preview_scale) if idx < 9 else int(90 * preview_scale)
                        name_y = int(30 * preview_scale)
                        
                        # Truncate camera name if too long
                        max_name_length = int(35 / preview_scale)
                        if len(cam_name) > max_name_length:
                            cam_name = cam_name[:max_name_length-3] + "..."
                        
                        cv2.putText(frame_preview, cam_name, (name_x, name_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, label_font_scale, 
                                  (200, 200, 200), label_thickness, cv2.LINE_AA)
                        
                        # FPS display
                        fps_text = f"FPS: {tracker['fps']:.1f}"
                        fps_y = int(55 * preview_scale)
                        cv2.putText(frame_preview, fps_text, (name_x, fps_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, fps_font_scale, 
                                  (0, 255, 0), label_thickness, cv2.LINE_AA)
                        
                        # Resolution info (actual recording resolution)
                        res_text = f"Rec: {self.width}x{self.height}"
                        res_y = int(78 * preview_scale)
                        cv2.putText(frame_preview, res_text, (name_x, res_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, fps_font_scale, 
                                  (150, 150, 255), label_thickness, cv2.LINE_AA)
                        
                        # Preview resolution
                        preview_res_text = f"View: {preview_width}x{preview_height}"
                        preview_res_y = int(98 * preview_scale)
                        cv2.putText(frame_preview, preview_res_text, (name_x, preview_res_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, fps_font_scale * 0.9, 
                                  (100, 100, 100), label_thickness, cv2.LINE_AA)
                        
                        grid_frames.append(frame_preview)
                    else:
                        # Create blank frame if no data (scaled)
                        blank = np.zeros((preview_height, preview_width, 3), dtype=np.uint8)
                        
                        # Add "No Signal" message
                        symbol = camera_symbols[idx] if idx < len(camera_symbols) else f"[{idx+1}]"
                        label_font_scale = 0.9 * preview_scale
                        no_signal_font_scale = 1.2 * preview_scale
                        label_thickness = max(1, int(2 * preview_scale))
                        
                        cv2.putText(blank, f"{symbol} No Signal", 
                                  (10, int(35 * preview_scale)),
                                  cv2.FONT_HERSHEY_SIMPLEX, label_font_scale, 
                                  (100, 100, 100), label_thickness, cv2.LINE_AA)
                        grid_frames.append(blank)
                
                # Fill remaining grid positions with black frames
                while len(grid_frames) < grid_rows * grid_cols:
                    blank = np.zeros((preview_height, preview_width, 3), dtype=np.uint8)
                    grid_frames.append(blank)
                
                # Build grid
                rows = []
                for i in range(grid_rows):
                    start_idx = i * grid_cols
                    end_idx = start_idx + grid_cols
                    row_frames = grid_frames[start_idx:end_idx]
                    rows.append(np.hstack(row_frames))
                
                combined = np.vstack(rows)
                
                # Add global title bar (scaled)
                title_height = int(60 * preview_scale)
                title_bar = np.zeros((title_height, combined.shape[1], 3), dtype=np.uint8)
                title_text = f"Multi-Camera Preview ({int(preview_scale*100)}% scale, ~{target_fps}fps)  |  {num_cameras} Camera{'s' if num_cameras != 1 else ''}  |  Press 'Q' to quit"
                title_font_scale = 0.6 * preview_scale
                title_thickness = max(1, int(2 * preview_scale))
                text_size = cv2.getTextSize(title_text, cv2.FONT_HERSHEY_SIMPLEX, 
                                          title_font_scale, title_thickness)[0]
                text_x = max(10, (combined.shape[1] - text_size[0]) // 2)
                text_y = int(40 * preview_scale)
                cv2.putText(title_bar, title_text, (text_x, text_y),
                          cv2.FONT_HERSHEY_SIMPLEX, title_font_scale, 
                          (255, 255, 255), title_thickness, cv2.LINE_AA)
                
                # Combine title bar with grid
                final_display = np.vstack([title_bar, combined])
                
                cv2.imshow("Multi-Camera Preview", final_display)
                
                # Check for quit key (non-blocking)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except Exception as e:
            logger.error(f"Preview error: {e}")
        finally:
            cv2.destroyAllWindows()
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - automatic cleanup"""
        try:
            self.disconnect_cameras()
        except Exception as e:
            logger.error(f"Error in context manager cleanup: {e}")
        return False


# Convenience function for safe usage
def create_recorder(*args, **kwargs) -> MultiCamRecorder:
    """
    Create a recorder instance - use with context manager for automatic cleanup
    
    Example (without DataPixx):
        with create_recorder(camera_ids=[0, 1]) as recorder:
            recorder.connect_cameras()
            recorder.start_recording("test")
            time.sleep(5)
            recorder.stop_recording()
        # Automatic cleanup on exit
    
    Example (with DataPixx trigger):
        with create_recorder(camera_ids=[0, 1], use_datapixx=True, trigger=1) as recorder:
            recorder.connect_cameras()
            recorder.start_recording("test")   # trigger ON
            time.sleep(5)
            recorder.stop_recording()           # trigger OFF
        # Automatic cleanup + DataPixx close on exit
    """
    return MultiCamRecorder(*args, **kwargs)