# Pipeline overview

CamKit3D is organised as five stages that run sequentially. Each stage reads the output of the previous one, so you can re-run any step independently.

| Stage | Module | Page |
|---|---|---|
| 1 | `camkit3d.recorder` | [Multi-camera Recording](recording.md) |
| 2 | `camkit3d.sync` | [Offline Synchronisation](synchronisation.md) |
| 3 | `camkit3d.pose2d` | [2D Pose Estimation](pose2d.md) |
| 4 | `camkit3d.pose3d` | [3D Triangulation](triangulation.md) |
| 5 | `camkit3d.analysis` | [Analysis & Animation](analysis.md) |

See also the [Smoothing Strategy](smoothing.md) for guidance on where and how to filter the data.

## File structure

A complete trial directory after all five stages:

```
trial_001/
├── raw_videos/                     # Stage 1 output
│   ├── camera_0.avi
│   └── camera_0_timestamps.npy
├── sync/                           # Stage 2 output
│   ├── camera_0_synchronized.mp4
│   ├── frame_mappings_to_ideal_fps.npz
│   └── qc/
│       └── sync_report.png
├── pose2d/mediapipe-pose/          # Stage 3 output
│   ├── skeleton.yaml
│   ├── data_2d/
│   │   └── camera_0_synchronized_keypoints.npy
│   └── qc/
│       ├── labeled_videos/
│       │   └── camera_0_synchronized_labeled.mp4
│       └── pose_estimation_summary.txt
└── pose3d/mediapipe-pose/          # Stage 4 output
    ├── pose_3d.npy
    └── projection_metrics.txt
```
