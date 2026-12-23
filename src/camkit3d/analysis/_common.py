"""Shared state and helpers for :mod:`camkit3d.analysis`.

Holds the module-wide default skeleton (``set_skeleton``) and the helpers
every analysis module uses to resolve a ``skeleton`` argument and to silence
numpy's expected all-NaN warnings.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import contextlib
import warnings

from camkit3d import skeletons
from camkit3d.skeletons import PoseDefinition


# The default skeleton is MediaPipe Pose. To analyse data from a different
# skeleton, call set_skeleton("<id>") once at the top of your script/notebook,
# or pass skeleton=<PoseDefinition> to the public functions that accept it.

_SKELETON: PoseDefinition = skeletons.load()  # mediapipe_pose by default


def set_skeleton(skeleton):
    """Set the module-default skeleton used by drawing/orientation helpers.

    Parameters
    ----------
    skeleton : str or PoseDefinition
        Skeleton id (filename stem, e.g. "mediapipe_pose") or an already
        loaded PoseDefinition.
    """
    global _SKELETON
    _SKELETON = (skeleton if isinstance(skeleton, PoseDefinition)
                 else skeletons.load(skeleton))
    return _SKELETON


def _resolve(skeleton):
    """Return a PoseDefinition from a str/PoseDefinition/None argument."""
    if skeleton is None:
        return _SKELETON
    if isinstance(skeleton, PoseDefinition):
        return skeleton
    return skeletons.load(skeleton)


@contextlib.contextmanager
def _quiet_nan_warnings():
    """Silence numpy's all-NaN / empty-slice RuntimeWarnings, locally.

    NaN-heavy pose data triggers these constantly and they are expected.
    Scoping the filter here (rather than a module-level
    warnings.filterwarnings("ignore")) keeps the caller's own warnings intact.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        yield
