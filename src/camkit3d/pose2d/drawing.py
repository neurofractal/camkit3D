"""Draw a skeleton overlay on a video frame, for any skeleton.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import cv2
import numpy as np

from camkit3d.skeletons import PoseDefinition

_LINE_COLORS = {"white": (255, 255, 255), "black": (0, 0, 0)}
_OUTLINE_COLOR = (40, 40, 40)


@lru_cache(maxsize=None)
def _hex_to_bgr(color: str) -> Tuple[int, int, int]:
    """'#RRGGBB' -> (B, G, R)."""
    color = color.lstrip("#")
    return int(color[4:6], 16), int(color[2:4], 16), int(color[0:2], 16)


def draw_pose(
    frame: np.ndarray,
    keypoints: np.ndarray,
    skeleton: PoseDefinition,
    *,
    conf_threshold: float = 0.5,
    line_color: str = "white",
    point_radius: Optional[int] = None,
    face_point_radius: Optional[int] = None,
    hand_point_radius: Optional[int] = None,
    line_thickness: Optional[int] = None,
) -> np.ndarray:
    """Draw one person's keypoints and connections on a frame, in place.

    Connections are drawn in one neutral colour and the points on top in their
    skeleton colours. Face and hand points are smaller than body points, because
    they sit close together and would hide the face and hands.

    Parameters
    ----------
    frame : ndarray, shape (height, width, 3), uint8
        BGR image, modified in place.
    keypoints : ndarray, shape (K, 3)
        x, y in pixels and confidence.
    skeleton : PoseDefinition
        Supplies the connections, colours, and face and hand landmarks.
    conf_threshold : float
        Points below this confidence are not drawn, nor are lines to them.
        Points that are not finite, or at (0, 0) (missing), are never drawn.
    line_color : {"white", "black"}
        Colour of the connections.
    point_radius, face_point_radius, hand_point_radius, line_thickness : int, optional
        Sizes in pixels. By default they scale with the frame height.

    Returns
    -------
    ndarray
        The same frame.
    """
    if line_color not in _LINE_COLORS:
        raise ValueError(f"line_color must be one of {sorted(_LINE_COLORS)}, got {line_color!r}")

    height = frame.shape[0]
    if point_radius is None:
        point_radius = max(5, round(height / 90))
    if face_point_radius is None:
        face_point_radius = max(2, round(height / 360))
    if hand_point_radius is None:
        hand_point_radius = max(3, round(height / 180))
    if line_thickness is None:
        line_thickness = max(2, round(height / 360))

    xy = keypoints[:, :2]
    visible = (
        np.isfinite(keypoints).all(axis=1)
        & (xy != 0).any(axis=1)
        & (keypoints[:, 2] >= conf_threshold)
    )
    centers = {i: (int(round(float(xy[i, 0]))), int(round(float(xy[i, 1]))))
               for i in np.flatnonzero(visible)}
    face = set(skeleton.face_indices)
    hand = set(skeleton.hand_indices)

    for start, end in skeleton.edges:
        if start in centers and end in centers:
            thickness = 1 if start in face and end in face else line_thickness
            cv2.line(frame, centers[start], centers[end], _LINE_COLORS[line_color],
                     thickness, cv2.LINE_AA)

    for i, center in centers.items():
        color = _hex_to_bgr(skeleton.color_for_index(int(i)))
        if i in face:
            cv2.circle(frame, center, face_point_radius, color, -1, cv2.LINE_AA)
        else:
            # A slightly larger dark disc underneath leaves a 1 px outline
            radius = hand_point_radius if i in hand else point_radius
            cv2.circle(frame, center, radius + 1, _OUTLINE_COLOR, -1, cv2.LINE_AA)
            cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)

    return frame
