# Stage 2 — Offline synchronisation

`camkit3d.sync`

Webcams do not share a common clock, so frame *N* from camera 0 and frame *N* from camera 1 will not correspond to the same moment in time. This stage fixes that.

It builds an ideal timing grid at the target FPS spanning the time window common to all cameras. For each tick of that grid it selects the nearest real frame from each camera (using the saved timestamps), then writes new video files that are frame-aligned across cameras. Diagnostic plots show per-camera timing jitter and any dropped frames.

```python
from camkit3d import vidSync

results, figures = vidSync("recordings/trial_001", target_fps=30.0)
```

**Outputs:** in `recordings/trial_001/sync/`: `camera_*_synchronized.mp4`, the frame mappings, `timestamp_correction.json` and the time table, with the sync report in `sync/qc/`.

The time table is `time.tsv`, one row per synced frame, with its time (`time_s`), its time since the DataPixx start trigger (`trigger_time_s`, `NaN` without a trigger) and, for each camera, the raw frame used, its capture time, its offset from the ideal frame time and whether it repeats the previous frame. `time.json` beside it holds the single values (frame 0 on the recording clock, the trigger, the dejitter summary, what each column means). See [Data organisation](../data_organisation.md) for the columns. Load a trial's times with:

```python
from camkit3d.time_table import load_trial_time

t = load_trial_time("recordings/trial_001")                    # time_s
t = load_trial_time("recordings/trial_001", "trigger_time_s")  # seconds since the trigger
```

Trials synced before the time table existed can get one from their saved files, without re-syncing: `python scripts/run_sync_batch.py recordings --rebuild-time`. Older trials may still contain `camera_*_timestamps_corrected.npy`: it isn't needed any more and is never deleted automatically.
