"""Look up 2D pose backends by name.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

from __future__ import annotations

from importlib import import_module
from typing import List, Type

from .base import PoseBackend

# Backend name -> "module:Class". Modules are imported only when asked for, so
# listing the backends never loads a pose model's dependencies.
_BUILTIN = {
    "mediapipe": "camkit3d.pose2d.backends.mediapipe:MediaPipeBackend",
}

# Later: external packages will be able to add backends through the
# "camkit3d.backends" entry-point group, merged with _BUILTIN here.


def available_backends() -> List[str]:
    """Names accepted by :func:`get_backend` and ``PoseProcessor(backend=...)``."""
    return sorted(_BUILTIN)


def get_backend_class(name: str) -> Type[PoseBackend]:
    """Return the backend class registered under *name*."""
    if name not in _BUILTIN:
        raise ValueError(
            f"Unknown pose backend {name!r} (available: {', '.join(available_backends())})"
        )
    module_name, class_name = _BUILTIN[name].split(":")
    return getattr(import_module(module_name), class_name)


def get_backend(name: str, **settings) -> PoseBackend:
    """Create a backend. The model itself loads later, in ``setup()``."""
    return get_backend_class(name)(**settings)
