# Skeletons
CamKit3D defaults to the **MediaPipe Pose** skeleton (BlazePose, 33 landmarks,
MediaPipe 0.10.21). However the package is **skeleton-agnostic**: 
nothing in the 2D detection, 3D triangulation,
viewer, or analysis code hard-codes which landmarks exist or how they connect.
Instead, every pipeline reads a *skeleton descriptor* — a small YAML file that
defines the landmarks, how they group into body parts, how they connect into a
drawable skeleton, and a few reference points used for orientation and quality
control.

![](images/image1.gif)

This means you can swap MediaPipe for any other pose estimator you wish.

---

## What is a skeleton?

A skeleton is a named set of landmarks and the relationships between them.

- **What are the points?** An ordered list of landmarks, each with an index, a
   name, the body part it belongs to, and its left/right/center side.
- **How do they group?** Named sets of landmarks (`face`, `torso`,
   `left_hand`, …) used for defining which colours correspond to which points.
- **How do they connect?** Pairs of landmarks joined by a "bone" when the
   skeleton is drawn.
- **Where are the reference points?** Anatomical anchors (hips, shoulders,
   nose) that orientation and alignment code uses to work out which way the
   body is facing.

The landmark **index** must be consistent with your data:
index `N` in the descriptor is column `N` in your `(n_frames, n_landmarks, 3)`
keypoint array.

---

## Loading a skeleton
Skeletons are loaded by **id**, which is the filename of the descriptor
(`mediapipe_pose.yaml` → `"mediapipe_pose"`):

```python
from camkit3d import skeletons

pose = skeletons.load("mediapipe_pose")  # load by id
pose = skeletons.load()                  # default skeleton (mediapipe_pose)

skeletons.available()                    # ['mediapipe_pose']
```

Once loaded, a skeleton provides everything the pipelines need:

```python
pose.num_landmarks            # 33
pose.names                    # ['nose', 'left_eye_inner', ...]
pose.index_of("left_wrist")   # 15  — look up an index by name

pose.group_indices("face")    # (0, 1, 2, ... 10)  — one named group
pose.face_indices             # [0..10]   — role-resolved (see "Roles")
pose.hand_indices             # [17..22]
pose.body_indices             # everything that isn't face or hand

pose.anchor("left_hip")       # 23  — anatomical reference point
pose.has_anchors("left_hip", "right_hip")   # True

pose.edges                    # [(0, 1), (1, 2), ...]  — skeleton connections
pose.edge_colors              # ['#FF6B6B', ...]       — colour per edge
```

Pipeline functions will accept a skeleton when relevant:

```python
from camkit3d.pose3d import Pose3DProjector

projector = Pose3DProjector(
    calibration_path=calib,
    keypoints_dir=kp_dir,
    skeleton="mediapipe_pose",   # id string or a loaded PoseDefinition
)
```

---

## Default Skeleton: MediaPipe Pose (33 landmarks)

The baseline skeleton: a single person's body, 33 landmarks, with a real
per-point visibility score.

* `face` — 11 head points (0–10)
* `torso`, `left_arm`/`right_arm`, `left_leg`/`right_leg` — body parts
* `hand` — 6 coarse hand points (17–22): pinky, index, thumb per side
* anchors for hips, shoulders, nose, ankles

```python
pose = skeletons.load("mediapipe_pose")
pose.num_landmarks      # 33
pose.anchor("left_hip") # 23
```

![](images/pose_landmarks_index.png)

---

## Writing a new skeleton

1. Create `src/camkit3d/skeletons/data/<your_id>.yaml`.
2. Fill in `metadata` (with `skeleton_id: <your_id>` matching the filename),
   `landmarks`, `groups`, and `connections`. Add `anatomy` if you want
   orientation/alignment to work, and `roles` if your hand/face groups aren't
   named `hand`/`face`.
3. Load it: `skeletons.load("<your_id>")`. Fix any validation errors.
4. Use it: pass `skeleton="<your_id>"` to the pipelines.

Only `metadata.skeleton_id` and `landmarks` (each with an `index` and a `name`)
are required. This is a complete skeleton:

```yaml
metadata:
  skeleton_id: helmet
  kind: rigid_object
landmarks:
  - {index: 0, name: front, definition: "Centre of the front ridge, at its highest point"}
  - {index: 1, name: back}
```

Add `connections` to draw lines between points, `groups` for colours, and
`anatomy` for body orientation.

* **`metadata.kind`** says what the skeleton describes: `body`, `hand`, `face`,
  `object` or `rigid_object`. If left out, it is `body`.
* **`landmarks[].definition`** is an optional sentence saying exactly where the
  point sits, so that different people label it the same way.

See the [default CamKit3d YAML file](https://github.com/neurofractal/camkit3D/blob/main/src/camkit3d/skeletons/data/mediapipe_pose.yaml) for more details.

---

## Quick reference

| Method / property            | Returns                                        |
|------------------------------|------------------------------------------------|
| `load(id="mediapipe_pose")`  | a validated `PoseDefinition` (cached)          |
| `available()`                | sorted list of skeleton ids                    |
| `.kind`                      | `body`, `hand`, `face`, `object` or `rigid_object` |
| `.num_landmarks`             | landmark count                                 |
| `.names`                     | landmark names, ordered by index               |
| `.index_of(name)`            | index for a landmark name                      |
| `.landmarks[i].definition`   | where landmark `i` sits, or `None`             |
| `.group_indices(group)`      | indices in a named group                       |
| `.face_indices` / `.hand_indices` / `.body_indices` | role-resolved index lists   |
| `.anchor(role)`              | index for an anatomical role                   |
| `.has_anchors(*roles)`       | whether all given roles are defined            |
| `.edges`                     | list of `(start, end)` connections             |
| `.edge_colors`               | hex colour per edge                            |
