# Camera check

`camkit3d.camera_check`

Run this once your cameras are connected, and again whenever cameras, cables, the computer or the lighting change. It makes a short test recording at several resolutions with the real CamKit3D recorder and tells you whether the setup is ready for motion capture, and at which resolution to record.

```bash
camkit3d-camera-check --cams 0 1 2 --fps 30
```

or from Python:

```python
from camkit3d.camera_check import run_camera_test

report = run_camera_test(cams=[0, 1, 2], fps=30)
```

It records 30 s per resolution, prints the results in the terminal, and writes an interactive HTML report (plus a JSON file with every number) to `./camera_tests`.

| Option | Meaning |
|---|---|
| `--cams 0 1 2` | Camera indices to test |
| `--fps 30` | Frame rate to request and judge against (default 30) |
| `--resolutions 1280x720 1024x576` | Sizes to test (default: chosen from what the cameras support) |
| `--duration 30` | Seconds recorded per resolution |
| `--simulate all` | Example reports from simulated setups (no cameras needed) |

## What it checks

- **Cameras and settings:** every camera delivers video at the requested size, all cameras are identical, and every frame reaches the video file.
- **Frame timing:** the true frame rate and how steady it is, lost frames, and whether the computer keeps up with capture.
- **Between cameras:** how precisely frames from different cameras line up (jitter) and how fast their clocks drift apart.
- **Synchronisation:** whether the timestamps are ready for [synchronisation](pipeline/synchronisation.md).

Each resolution gets a verdict: **PASS**, an amber **PASS** (fine, but with a note worth reading), **WARNING** or **FAIL**. The recommendations then say what to do about it.

![Camera check report: verdict, results per resolution and recommendations](images/camera_check/report_summary.png)

*Example report for three cameras recording at 30 Hz (illustrative data). Every resolution passes, so the check recommends the highest.*

## Timing charts

Each resolution has charts of the frame timing. In a good setup, every frame interval sits on the 1/fps line (33.3 ms at 30 Hz), with no points above the gap threshold, and frames from different cameras line up to within a few milliseconds, inside the grey ±5 ms band.

![Frame intervals and timing between cameras for a good 30 Hz setup](images/camera_check/timing_charts.png)

## Example report

The full interactive version of the example above. Hover over the (i) icons and data points, and switch between resolutions. [Open it full screen](assets/camera_check/example_report.html){target=_blank}.

<iframe src="../assets/camera_check/example_report.html" title="Example camera check report" style="width:100%; height:900px; border:1px solid #e0e0e0; border-radius:8px;" loading="lazy"></iframe>
