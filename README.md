# CamKit3D

<p align="center">
  <a href="https://github.com/neurofractal/camkit3D">
    <img src="images/logo.png" width="250">
  </a>
</p>

**Markerless multi-camera 3D motion capture for naturalistic behavioural and neuroscience research.**

CamKit3D turns a handful of ordinary USB webcams into a markerless motion-capture system. It covers the full path from raw video to analysed 3D skeleton data: recording, temporal synchronisation, 2D pose estimation, triangulation, and analysis and visualisation. No markers, no bodysuits, and no specialist camera hardware are required.

The package runs stand-alone as a markerless way to capture 3D movement. However it can also be used in combination with wearable brain imaging (e.g. OPM-MEG) to enable opportunities in naturalistic neuroscience and social interaction.

<p align="center">
  <img src="images/example_RS.gif" width="800">
</p>

*The animation above shows a reconstructed 3D skeleton produced by CamKit3D from a multi-camera recording: 2D keypoints detected in each camera view are triangulated into 3D and aligned into a standard anatomical frame for viewing.*

## The pipeline

CamKit3D is organised as five sequential stages. You can run the whole thing end-to-end, or use any stage on its own if your data is laid out correctly.

| Stage | Module | Purpose |
|---|---|---|
| Record | `camkit3d.recorder` | Capture synchronised video from multiple USB webcams |
| Synchronise | `camkit3d.sync` | Align frames across cameras to a common timing grid |
| 2D pose | `camkit3d.pose2d` | Extract body keypoints per frame with MediaPipe Pose |
| 3D pose | `camkit3d.pose3d` | Triangulate 2D keypoints into 3D world coordinates |
| Analyse | `camkit3d.analysis` | Orient, plot, and animate the 3D skeleton data |

Reconstructed poses can also be played back in the browser with `camkit3d.quick_view`, or explored across many trials with `camkit3d.data_viewer`.

## Installation

```bash
pip install camkit3d
```

Or install from source in editable mode (recommended for development):

```bash
git clone https://github.com/neurofractal/camkit3D
cd camkit3D
pip install -e ".[dev]"
```

**Requirements:** Python ≥ 3.9, USB 3.0 ports for multi-camera recording, and a TOML camera calibration file (compatible with [Anipose](https://anipose.readthedocs.io/) and [FreeMoCap](https://freemocap.org/) workflows).

## Getting started

When you have connected your cameras, run

```bash
camkit3d-camera-check --cams 0 1 2
```

which will check your current setup for motion capture readiness: frame rate, lost frames, USB bandwidth and how precisely the cameras line up, at several resolutions. It writes an interactive report with recommendations. See the [camera check guide](docs/camera_check.md).

<p align="center">
  <img src="docs/images/camera_check/report_summary.png" width="700">
</p>

## Documentation

Full documentation, including hardware notes, the calibration guide, and an end-to-end walkthrough, lives in the [docs](docs/index.md). Start with the [installation guide](docs/installation.md).

## Acknowledgements

- [MediaPipe Pose](https://google.github.io/mediapipe/solutions/pose.html) (Google) for 2D keypoint detection
- [Anipose](https://anipose.readthedocs.io/) for triangulation methodology
- [FreeMoCap](https://freemocap.org/) for calibration format and inspiration

## Citation

Seymour, R. A., Hill, R., Brookes, M. J., & Woolrich, M. W. (in preparation). *Markerless 3D Motion Capture for Wearable OPM-MEG*.

## AI use statement

We used Claude Opus 4.7, 4.8 and 5.5 (Anthropic) in 2026 to tidy, organise and comment the Python code, and to convert the Python graphical user interfaces into HTML. All AI-assisted output was reviewed and edited by the authors, who take full responsibility for the code and documentation.

## License

GNU GPL v3.0 — see [LICENSE](https://github.com/neurofractal/camkit3D/blob/main/LICENSE) for details.

Copyright © Dr. Robert Seymour and University of Oxford, 2026.
