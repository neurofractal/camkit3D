"""Write 2D pose output: keypoints, metadata and the frozen skeleton.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Union

import numpy as np

from camkit3d import skeletons
from camkit3d.skeletons import PoseDefinition

logger = logging.getLogger(__name__)

SKELETON_FILENAME = "skeleton.yaml"


def file_sha256(path: Union[str, Path]) -> str:
    """SHA-256 of a file's bytes, as hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_skeleton(skeleton_id: str, output_dir: Union[str, Path]) -> Path:
    """Copy the skeleton descriptor, byte for byte, to ``output_dir/skeleton.yaml``.

    The data then always carries the skeleton that made it, even if the packaged
    descriptor changes later. An older copy that differs is replaced, with a
    warning, just as rerunning replaces the keypoints.
    """
    source = skeletons.source_path(skeleton_id)
    target = Path(output_dir) / SKELETON_FILENAME
    if target.is_file() and file_sha256(target) != file_sha256(source):
        logger.warning(
            f"{target} differs from the current '{skeleton_id}' skeleton; replacing it"
        )
    shutil.copyfile(source, target)
    return target


def save_keypoints(
    camera_name: str,
    keypoints: np.ndarray,
    data_2d_dir: Union[str, Path],
    skeleton: PoseDefinition,
    backend_info: dict,
) -> None:
    """Save one camera's keypoints as ``.npy`` and ``.npz``, plus JSON metadata.

    Parameters
    ----------
    camera_name : str
        Prefix of the three files (the video's stem).
    keypoints : ndarray, shape (n_frames, K, 3)
        x, y in pixels and confidence.
    data_2d_dir : str or Path
        Folder to write to.
    skeleton : PoseDefinition
        Skeleton the keypoints follow.
    backend_info : dict
        Output of :meth:`PoseBackend.info`.
    """
    data_2d_dir = Path(data_2d_dir)
    landmark_names = skeleton.names

    np.save(data_2d_dir / f"{camera_name}_keypoints.npy", keypoints)
    np.savez_compressed(
        data_2d_dir / f"{camera_name}_keypoints.npz",
        keypoints=keypoints,
        landmark_names=landmark_names,
    )

    metadata = {
        'camera_name': camera_name,
        'n_frames': int(keypoints.shape[0]),
        'n_landmarks': int(keypoints.shape[1]),
        'landmark_names': landmark_names,
        'data_format': 'n_frames x n_landmarks x 3 (x, y, confidence)',
        'coordinate_system': 'pixel coordinates (top-left origin)',
        'skeleton_id': skeleton.skeleton_id,
        'skeleton_sha256': file_sha256(skeletons.source_path(skeleton.skeleton_id)),
        'backend': backend_info["backend"],
        'backend_settings': backend_info["settings"],
        'backend_versions': backend_info["versions"],
    }
    with open(data_2d_dir / f"{camera_name}_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
