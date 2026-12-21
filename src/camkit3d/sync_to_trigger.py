"""Trigger time of every synced frame, for a CamKit3D trial.

Run this AFTER synchronisation (:func:`camkit3d.sync.vid_sync`).

Two timing systems:

- **Camera time**: seconds on the recording computer's ``time.perf_counter``
  clock. Frame timestamps and the DataPixx trigger sends are logged on it. Its
  zero is arbitrary, so only differences mean anything.
- **Trigger time**: the same clock, with zero at the DataPixx start trigger::

      trigger_time = camera_time - T0

  A pure shift: same clock, so no scaling and no drift.

Not included yet: MEG time (the Neuro-1 clock, with a drift correction for long
recordings) and the fixed camera latency (capture to arrival).

Quick-start::

    from camkit3d.sync import vid_sync
    from camkit3d.sync_to_trigger import correct_trial_time

    vid_sync(trial)
    times = correct_trial_time(trial)    # one Trigger time (s) per synced frame

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import json
from pathlib import Path

import numpy as np

from camkit3d.paths import SYNCED_FRAME_TIMES_NAME, find_frame_mappings, sync_dir


def correct_trial_time(trial_folder) -> np.ndarray:
    """Output every synced frame a time in seconds since the DataPixx start trigger.

    Reads two files:

    - ``sync/frame_mappings_to_ideal_fps.npz`` (from sync; in the trial folder
      itself for older trials): the Camera time of every synced frame
      (``ideal_times``).
    - ``recording_timing.json`` (from the recorder): the start trigger, logged as
      two clock readings taken just before and just after the DataPixx call. T0 is
      their midpoint.

    Writes ``synced_frame_times.npy`` and ``synced_frame_times.txt`` (one time per
    line) to ``<trial>/sync/``, and prints when synced frame 0 starts relative to
    the trigger.

    Returns
    -------
    numpy.ndarray
        Trigger time (s) of each synced frame; element n is synced frame n.
    """
    trial_folder = Path(trial_folder)
    timing_file = trial_folder / "recording_timing.json"

    try:
        mapping_file = find_frame_mappings(trial_folder)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e}. Run sync first (vid_sync).") from None
    if not timing_file.exists():
        raise FileNotFoundError(f"{timing_file} not found: trials recorded before 30 Nov 2026 "
                                f"have no logged trigger times.")
    events = json.loads(timing_file.read_text())["events"]
    if "trigger_start_ns" not in events:
        raise ValueError(f"No start trigger in {timing_file}: recorded without the DataPixx.")

    # Camera time (s) of every synced frame, as sync laid them out
    camera_time = np.load(mapping_file)["ideal_times"]

    # T0: the start trigger in Camera time, midpoint of the before/after readings (ns)
    before_ns, after_ns = events["trigger_start_ns"]
    T0 = (before_ns + after_ns) / 2 / 1e9

    trigger_time = camera_time - T0

    out_dir = sync_dir(trial_folder)
    out_dir.mkdir(exist_ok=True)           # older trials have no sync/ folder
    np.save(out_dir / f"{SYNCED_FRAME_TIMES_NAME}.npy", trigger_time)
    np.savetxt(out_dir / f"{SYNCED_FRAME_TIMES_NAME}.txt", trigger_time, fmt="%.6f",
               header="Trigger time (s) of each synced frame: seconds since the DataPixx start "
                      "trigger. Line n = synced frame n.")

    print(f"Synced frame 0 starts {trigger_time[0] * 1e3:+.2f} ms after the start trigger "
          f"({len(trigger_time)} frames, saved to {out_dir.name}/{SYNCED_FRAME_TIMES_NAME}.npy / .txt)")
    return trigger_time
