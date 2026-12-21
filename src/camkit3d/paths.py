"""Where things live inside a trial folder.

Sync writes everything to ``<trial>/sync/``, with its quality-control files in
``<trial>/sync/qc/``::

    <trial>/
        raw_videos/                             recorder
        camera_<id>_timestamps.npy              recorder
        sync/
            camera_<id>_synchronized.mp4
            frame_mappings_to_ideal_fps.npz
            time.tsv / time.json                one row per synced frame (time_table)
            timestamp_correction.json
            synced_frame_times.npy / .txt       sync_to_trigger
            qc/
                sync_report.png
                synchronized_tiled.mp4

Older trials keep their videos in ``synchronized_videos/`` and the other files
in the trial folder itself; a time table rebuilt for such a trial goes beside its
frame mappings, in the trial folder. Older trials may also still contain
``camera_<id>_timestamps_corrected.npy``: it isn't needed any more and is never
deleted automatically. Code that writes uses :func:`sync_dir` and
:func:`sync_qc_dir`; code that reads uses the ``find_*`` functions, which accept
both layouts. Nothing here moves or creates files.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)

SYNC_DIRNAME = "sync"
QC_DIRNAME = "qc"
LEGACY_SYNC_VIDEO_DIRS = ("synchronized_videos", "synchronised_videos")
LEGACY_SYNC_PLOTS_DIR = "synchronization_plots"
FRAME_MAPPINGS_NAME = "frame_mappings_to_ideal_fps.npz"
SYNCED_FRAME_TIMES_NAME = "synced_frame_times"      # .npy and .txt
TIME_TABLE_NAME = "time.tsv"
TIME_META_NAME = "time.json"

_VIDEO_EXTS = (".mp4", ".avi", ".mov")


def sync_dir(trial: Union[str, Path]) -> Path:
    """Folder that sync writes to: ``<trial>/sync``. Not created here."""
    return Path(trial) / SYNC_DIRNAME


def sync_qc_dir(trial: Union[str, Path]) -> Path:
    """Folder for sync's quality-control files: ``<trial>/sync/qc``. Not created here."""
    return sync_dir(trial) / QC_DIRNAME


def _has_sync_videos(folder: Path) -> bool:
    """True if *folder* directly holds ``*_synchronized.<video ext>`` files."""
    if not folder.is_dir():
        return False
    return any(p.suffix.lower() in _VIDEO_EXTS
               and p.stem.lower().endswith("_synchronized")
               and not p.name.startswith(".")          # macOS "._" files
               for p in folder.iterdir())


def find_sync_videos_dir(trial: Union[str, Path]) -> Path:
    """Folder holding a trial's synchronised videos, in the new or the old layout.

    Returns ``sync/`` if it holds ``*_synchronized`` videos, else the first of
    :data:`LEGACY_SYNC_VIDEO_DIRS` that does. Raises ``FileNotFoundError``
    naming every folder searched if there are none.
    """
    new = sync_dir(trial)
    legacy = [Path(trial) / name for name in LEGACY_SYNC_VIDEO_DIRS]
    old = next((folder for folder in legacy if _has_sync_videos(folder)), None)

    if _has_sync_videos(new):
        if old is not None:
            logger.info("Synchronised videos in both %s and %s: using %s", new, old, new)
        return new
    if old is not None:
        logger.debug("Using synchronised videos from the older layout: %s", old)
        return old
    raise FileNotFoundError(
        "No *_synchronized videos found. Looked in: "
        + ", ".join(str(folder) for folder in [new, *legacy])
    )


def find_frame_mappings(trial: Union[str, Path]) -> Path:
    """A trial's ``frame_mappings_to_ideal_fps.npz``, in the new or the old layout.

    Returns the file in ``sync/`` if there is one, else the one in the trial
    folder. Raises ``FileNotFoundError`` naming both places if there is neither.
    """
    new = sync_dir(trial) / FRAME_MAPPINGS_NAME
    old = Path(trial) / FRAME_MAPPINGS_NAME

    if new.is_file():
        if old.is_file():
            logger.info("Frame mappings in both %s and %s: using %s", new, old, new)
        return new
    if old.is_file():
        logger.debug("Using frame mappings from the older layout: %s", old)
        return old
    raise FileNotFoundError(f"No {FRAME_MAPPINGS_NAME} found. Looked in: {new}, {old}")


def find_time_table(trial: Union[str, Path]) -> Path:
    """A trial's ``time.tsv``, in the new or the old layout.

    Returns ``sync/time.tsv`` if there is one, else ``<trial>/time.tsv``. Raises
    ``FileNotFoundError`` naming both places if there is neither.
    """
    new = sync_dir(trial) / TIME_TABLE_NAME
    old = Path(trial) / TIME_TABLE_NAME
    if new.is_file():
        return new
    if old.is_file():
        return old
    raise FileNotFoundError(f"No {TIME_TABLE_NAME} found. Looked in: {new}, {old}")
