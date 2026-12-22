"""One time table per trial: ``time.tsv`` (one row per synced frame) and ``time.json``.

Sync writes both beside its frame mappings (``<trial>/sync/`` in the current
layout, the trial folder for older trials). Row *n* of ``time.tsv`` is synced
frame *n* in every synced video and downstream array. Columns::

    frame                   synced frame index, 0 ... N-1
    time_s                  seconds since synced frame 0 (frame / target_fps)
    trigger_time_s          seconds since the DataPixx start trigger (NaN without one)
    cam<id>_source_frame    raw video frame that camera contributed
    cam<id>_capture_time_s  that raw frame's time as sync used it, on the time_s zero
    cam<id>_offset_s        capture_time_s - time_s
    cam<id>_is_repeat       1 if the camera had no new image (same raw frame as the row before)

Tab-separated, floats written ``%.6f``, missing values ``NaN``. ``time.json``
holds the single values: ``frame0_clock_s`` (synced frame 0 on the recording
clock, so clock time = ``time_s + frame0_clock_s``), the trigger, the dejitter
summary and a description of every column. All times are in seconds.

Quick-start::

    from camkit3d.time_table import load_trial_time

    t = load_trial_time(trial)                      # time_s, one per synced frame
    t = load_trial_time(trial, "trigger_time_s")    # seconds since the start trigger

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

from camkit3d.paths import (
    FRAME_MAPPINGS_NAME,
    TIME_META_NAME,
    TIME_TABLE_NAME,
    find_frame_mappings,
    find_time_table,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
TIMING_FILE = "recording_timing.json"
CORRECTION_FILE = "timestamp_correction.json"
TRIGGER_METHOD = "midpoint of trigger_start_ns readings in recording_timing.json"
TIME_COLUMNS = ("time_s", "trigger_time_s")
MAX_CORRECTED_DIFF_S = 1e-6     # recomputed vs saved corrected timestamps

_CAM_RE = re.compile(r"^cam_(\d+)_indices$")


# ═══════════════════════════════════════════════════════════════════════════════
#  Recording-level values
# ═══════════════════════════════════════════════════════════════════════════════

def _read_timing(trial_folder) -> Optional[dict]:
    path = Path(trial_folder) / TIMING_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def trigger_T0(trial_folder) -> Optional[float]:
    """T0 in seconds from ``recording_timing.json``, on the recording clock; None if absent.

    T0 is the midpoint of the two ``trigger_start_ns`` readings taken just before
    and just after the DataPixx start trigger, converted from ns to s.
    """
    timing = _read_timing(trial_folder)
    if timing is None or "trigger_start_ns" not in timing.get("events", {}):
        return None
    before_ns, after_ns = timing["events"]["trigger_start_ns"]
    return (before_ns + after_ns) / 2 / 1e9


def recording_clock(trial_folder) -> Tuple[str, str]:
    """``(name, source)`` of the clock the camera timestamps were logged on."""
    timing = _read_timing(trial_folder)
    if timing and timing.get("timestamp_clock"):
        return str(timing["timestamp_clock"]), TIMING_FILE
    return "unknown", "assumed"


# ═══════════════════════════════════════════════════════════════════════════════
#  Build
# ═══════════════════════════════════════════════════════════════════════════════

def _is_int_column(name: str) -> bool:
    return name == "frame" or name.endswith("_source_frame") or name.endswith("_is_repeat")


def _jsonable(value):
    """Plain JSON values: NumPy scalars/arrays to Python, non-finite floats to null."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _dejitter_summary(dejitter: Optional[dict]) -> dict:
    """time.json's ``dejitter``: summary fields only, every time in seconds."""
    if not dejitter:
        return {"applied": False, "cameras": {}}
    cameras = {}
    for cam_id, c in sorted(dejitter.get("cameras", {}).items(), key=lambda kv: int(kv[0])):
        entry = {}
        for key, value in c.items():
            if key in ("corrected", "frame_numbers"):
                continue
            if key.endswith("_shift_ms"):
                entry[key[:-3] + "_s"] = float(value) / 1000.0
            else:
                entry[key] = value
        cameras[str(cam_id)] = entry
    return {"applied": bool(dejitter.get("applied")), "cameras": cameras}


def _column_descriptions(cameras) -> dict:
    cols = {
        "frame": {"units": "index", "description": "Synced frame index, 0 ... N-1."},
        "time_s": {"units": "s", "description": "Seconds since synced frame 0 (frame / target_fps). "
                                                "Clock time = time_s + frame0_clock_s."},
        "trigger_time_s": {"units": "s", "description": "Seconds since the DataPixx start trigger "
                                                        "(time_s - trigger.at_time_s). NaN without a trigger."},
    }
    for c in cameras:
        cols[f"cam{c}_source_frame"] = {"units": "index", "description":
                                        f"Raw video frame camera {c} contributed to this synced frame."}
        cols[f"cam{c}_capture_time_s"] = {"units": "s", "description":
                                          f"Time of that raw frame as sync used it (dejittered if "
                                          f"dejitter.applied), on the time_s zero."}
        cols[f"cam{c}_offset_s"] = {"units": "s", "description":
                                    f"cam{c}_capture_time_s - time_s: how far camera {c}'s image is "
                                    f"from the ideal frame time."}
        cols[f"cam{c}_is_repeat"] = {"units": "0/1", "description":
                                     f"1 if camera {c} had no new image (same source frame as the "
                                     f"previous row); 0 on row 0."}
    return cols


def build_time_table(ideal_times, frame_maps, used_times, target_fps, *,
                     global_start, global_end, dejitter=None, T0_clock_s=None,
                     clock_name="unknown", clock_source=None,
                     source_files=None, grid=None) -> Tuple[Dict[str, np.ndarray], dict]:
    """Return ``(columns, meta)``: the content of ``time.tsv`` and ``time.json``.

    Parameters
    ----------
    ideal_times : array, shape (N,)
        Synced frame times on the recording clock (sync's ideal grid).
    frame_maps : dict
        ``{cam_id: raw frame index per synced frame}``.
    used_times : dict
        ``{cam_id: times sync used, one per raw frame}`` (dejittered or raw).
    target_fps, global_start, global_end : float
        As saved in the frame mappings.
    dejitter : dict or None
        ``{"applied": bool, "cameras": {cam_id: correct_frame_timestamps() result}}``.
    T0_clock_s : float or None
        Start trigger on the recording clock (:func:`trigger_T0`).
    clock_name, clock_source : str
        Clock of the timestamps (:func:`recording_clock`).
    source_files : dict or None
        Files the table was built from, relative to the trial folder.
    grid : dict or None
        How sync placed its ticks (``grid_alignment``, ``grid_shift_s``, ...).
        None means the ticks started on the first frame of the last camera to
        start (syncs made before ``grid_alignment`` existed).

    Returns
    -------
    columns : dict
        Ordered ``{column name: 1-D array}``, one entry per TSV column.
    meta : dict
        Content of ``time.json``.
    """
    ideal_times = np.asarray(ideal_times, dtype=np.float64)
    n = len(ideal_times)
    if n == 0:
        raise ValueError("No synced frames: ideal_times is empty")
    cameras = sorted(int(c) for c in frame_maps)
    frame0 = float(ideal_times[0])

    time_s = ideal_times - frame0
    if T0_clock_s is None:
        trigger_time_s = np.full(n, np.nan)
        at_time_s = None
    else:
        T0_clock_s = float(T0_clock_s)
        trigger_time_s = ideal_times - T0_clock_s      # == synced_frame_times
        at_time_s = T0_clock_s - frame0

    columns: Dict[str, np.ndarray] = {
        "frame": np.arange(n, dtype=np.int64),
        "time_s": time_s,
        "trigger_time_s": trigger_time_s,
    }
    for c in cameras:
        idx = np.asarray(frame_maps[c], dtype=np.int64)
        if len(idx) != n:
            raise ValueError(f"Camera {c}: {len(idx)} frame indices for {n} synced frames")
        capture = np.asarray(used_times[c], dtype=np.float64)[idx] - frame0
        repeat = np.zeros(n, dtype=np.int64)
        repeat[1:] = idx[1:] == idx[:-1]
        columns[f"cam{c}_source_frame"] = idx
        columns[f"cam{c}_capture_time_s"] = capture
        columns[f"cam{c}_offset_s"] = capture - time_s
        columns[f"cam{c}_is_repeat"] = repeat

    from camkit3d import __version__
    meta = {
        "schema_version": SCHEMA_VERSION,
        "description": "One row per synchronised frame. See columns.",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "camkit3d_version": __version__,
        "n_frames": int(n),
        "target_fps": float(target_fps),
        "cameras": cameras,
        "clock": {"name": clock_name,
                  "source": clock_source or (TIMING_FILE if clock_name != "unknown" else "assumed")},
        "time_s": "Seconds since synced frame 0 (frame / target_fps)",
        "frame0_clock_s": frame0,
        "global_start_s": float(global_start),
        "global_end_s": float(global_end),
        "grid": grid or {"grid_alignment": "first_frame", "grid_shift_s": 0.0},
        "dejitter": _dejitter_summary(dejitter),
        "trigger": {"available": T0_clock_s is not None, "at_time_s": at_time_s,
                    "T0_clock_s": T0_clock_s, "method": TRIGGER_METHOD},
        "columns": _column_descriptions(cameras),
        "source_files": source_files or {},
    }
    return columns, _jsonable(meta)


# ═══════════════════════════════════════════════════════════════════════════════
#  Write / read
# ═══════════════════════════════════════════════════════════════════════════════

def _format(value, is_int: bool) -> str:
    if is_int:
        return str(int(value))
    value = float(value)
    return "%.6f" % value if math.isfinite(value) else "NaN"


def write_time_table(out_dir, columns, meta) -> Tuple[Path, Path]:
    """Write ``time.tsv`` and ``time.json`` in *out_dir*; return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(columns)
    is_int = [_is_int_column(name) for name in names]
    lengths = {len(columns[name]) for name in names}
    if len(lengths) != 1:
        raise ValueError(f"Columns have different lengths: {sorted(lengths)}")

    lines = ["\t".join(names)]
    for row in zip(*(columns[name] for name in names)):
        lines.append("\t".join(_format(v, i) for v, i in zip(row, is_int)))

    tsv = out_dir / TIME_TABLE_NAME
    meta_path = out_dir / TIME_META_NAME
    with open(tsv, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write("\n")
    return tsv, meta_path


def _resolve_table(path) -> Path:
    """``time.tsv`` itself, or found in a trial folder."""
    path = Path(path)
    return find_time_table(path) if path.is_dir() else path


def read_time_table(path) -> Tuple[Dict[str, np.ndarray], dict]:
    """Read ``time.tsv`` (a file, or a trial folder) and the ``time.json`` beside it.

    Int columns come back as int64, the rest as float64 with NaN for ``NaN``.
    ``meta`` is ``{}`` if there is no ``time.json``.
    """
    tsv = _resolve_table(path)
    with open(tsv, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    for i, row in enumerate(rows):
        if len(row) != len(header):
            raise ValueError(f"{tsv}: row {i + 1} has {len(row)} fields, header has {len(header)}")

    columns: Dict[str, np.ndarray] = {}
    for j, name in enumerate(header):
        values = [row[j] for row in rows]
        if _is_int_column(name):
            columns[name] = np.array([int(v) for v in values], dtype=np.int64)
        else:
            columns[name] = np.array([float(v) for v in values], dtype=np.float64)

    meta_path = tsv.with_name(TIME_META_NAME)
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return columns, meta


def load_trial_time(trial, which: str = "time_s") -> np.ndarray:
    """One time (s) per synced frame: ``time_s`` (default) or ``trigger_time_s``.

    *trial* is a trial folder (the table is found in ``sync/`` or the trial
    folder) or a path to ``time.tsv``. Raises ``ValueError`` for
    ``trigger_time_s`` when the trial has no start trigger.
    """
    if which not in TIME_COLUMNS:
        raise ValueError(f"which must be one of {TIME_COLUMNS}, not {which!r}")
    columns, _ = read_time_table(trial)
    t = columns[which]
    if which == "trigger_time_s" and np.isnan(t).all():
        raise ValueError(f"No start trigger for {trial}: trigger_time_s is NaN on every row")
    return t


# ═══════════════════════════════════════════════════════════════════════════════
#  Rebuild from a synced trial's files
# ═══════════════════════════════════════════════════════════════════════════════

def _rel(path: Path, trial_folder: Path) -> str:
    return Path(os.path.relpath(path, trial_folder)).as_posix()


def rebuild_time_table(trial_folder, *, overwrite: bool = False) -> Tuple[Path, Path]:
    """Build the table for a trial that has already been synced, from files only (no videos).

    Reads the frame mappings (``sync/`` or the trial folder) and the raw
    ``camera_<id>_timestamps.npy``, works out which times sync used (dejittered
    or raw, from ``timestamp_correction.json``; for trials without it, whichever
    reproduces the saved frame indices) and checks that nearest-neighbour matching
    on those times gives back exactly the saved indices. Writes ``time.tsv`` and
    ``time.json`` beside the frame mappings. Skips (and says so) if a table is
    already there, unless *overwrite*.

    Raises ``ValueError`` if the saved indices can't be reproduced.
    """
    from camkit3d.sync import _find_nearest_frame_indices, correct_frame_timestamps

    trial_folder = Path(trial_folder)
    mapping_file = find_frame_mappings(trial_folder)
    out_dir = mapping_file.parent
    tsv, meta_path = out_dir / TIME_TABLE_NAME, out_dir / TIME_META_NAME
    if tsv.exists() and not overwrite:
        logger.info("%s already exists: skipped (overwrite=True to replace)", tsv)
        print(f"{tsv} already exists: skipped (use overwrite=True to replace it)")
        return tsv, meta_path

    with np.load(mapping_file) as m:
        ideal_times = m["ideal_times"]
        target_fps = float(m["target_fps"])
        global_start, global_end = float(m["global_start"]), float(m["global_end"])
        # Syncs made before grid_alignment existed started on the first frame.
        grid = json.loads(str(m["grid"])) if "grid" in m.files else None
        cameras = sorted(int(_CAM_RE.match(k).group(1)) for k in m.files if _CAM_RE.match(k))
        saved = {c: m[f"cam_{c}_indices"] for c in cameras}
    if not cameras:
        raise ValueError(f"{mapping_file} has no cam_<id>_indices")

    raw = {}
    for c in cameras:
        f = trial_folder / f"camera_{c}_timestamps.npy"
        if not f.is_file():
            raise FileNotFoundError(f"{f} not found (camera {c} is in {mapping_file.name})")
        raw[c] = np.load(f)

    corrections = {c: correct_frame_timestamps(raw[c]) for c in cameras}
    all_corrected = all(corrections[c]["applied"] for c in cameras)
    corrected = {c: corrections[c]["corrected"] for c in cameras}

    def reproduces(times) -> bool:
        return all(np.array_equal(_find_nearest_frame_indices(ideal_times, times[c]), saved[c])
                   for c in cameras)

    old_corrected = {c: out_dir / f"camera_{c}_timestamps_corrected.npy" for c in cameras}
    has_old_corrected = all(p.is_file() for p in old_corrected.values())

    correction_file = out_dir / CORRECTION_FILE
    if correction_file.is_file():
        use_corrected = bool(json.loads(correction_file.read_text())["used_corrected_timestamps"])
        if use_corrected and not all_corrected:
            failed = [c for c in cameras if not corrections[c]["applied"]]
            raise ValueError(f"{correction_file.name} says dejittered timestamps were used, but "
                             f"dejittering now fails for camera(s) {failed}")
        dejitter = {"applied": use_corrected, "cameras": corrections}
    else:
        # Very old trials: try both, the saved corrected files (if any) say which to try first
        candidates = [("raw", False)]
        if all_corrected:
            candidates.insert(0 if has_old_corrected else 1, ("dejittered", True))
        matches = [(name, flag) for name, flag in candidates
                   if reproduces(corrected if flag else raw)]
        if not matches:
            raise ValueError(f"{trial_folder.name}: neither raw nor dejittered timestamps reproduce "
                             f"the frame indices in {mapping_file.name}")
        name, use_corrected = matches[0]
        logger.info("%s: no %s; %s timestamps reproduce the saved indices%s", trial_folder.name,
                    CORRECTION_FILE, name, " (so do the others)" if len(matches) > 1 else "")
        dejitter = {"applied": True, "cameras": corrections} if use_corrected else None

    used = corrected if use_corrected else raw

    if use_corrected and has_old_corrected:
        diff = max(float(np.max(np.abs(np.load(old_corrected[c]) - corrected[c]))) for c in cameras)
        logger.info("%s: recomputed vs saved dejittered timestamps differ by at most %.3g s",
                    trial_folder.name, diff)
        if diff > MAX_CORRECTED_DIFF_S:
            raise ValueError(f"{trial_folder.name}: recomputed dejittered timestamps differ from the "
                             f"saved camera_*_timestamps_corrected.npy by {diff:.3g} s "
                             f"(more than {MAX_CORRECTED_DIFF_S:g} s)")

    for c in cameras:
        if not np.array_equal(_find_nearest_frame_indices(ideal_times, used[c]), saved[c]):
            raise ValueError(f"{trial_folder.name}: camera {c}'s frame indices in {mapping_file.name} "
                             f"can't be reproduced from its {'dejittered' if use_corrected else 'raw'} "
                             f"timestamps")

    clock_name, clock_source = recording_clock(trial_folder)
    columns, meta = build_time_table(
        ideal_times, saved, used, target_fps,
        global_start=global_start, global_end=global_end, dejitter=dejitter, grid=grid,
        T0_clock_s=trigger_T0(trial_folder), clock_name=clock_name, clock_source=clock_source,
        source_files={"frame_mappings": _rel(mapping_file, trial_folder),
                      "timestamps": [f"camera_{c}_timestamps.npy" for c in cameras]},
    )
    return write_time_table(out_dir, columns, meta)
