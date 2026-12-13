"""Deprecated: renamed to :mod:`camkit3d.quick_view`.

``from camkit3d.viewer import viewer`` still works for now, but warns. Change
existing code to::

    from camkit3d.quick_view import quick_view
    quick_view(points_3d, fps=30)     # same arguments as viewer()

This module will be removed in a future release.
"""

import warnings

from camkit3d.quick_view import quick_view


def viewer(*args, **kwargs):
    """Deprecated alias of :func:`camkit3d.quick_view.quick_view` (same arguments)."""
    warnings.warn("camkit3d.viewer.viewer() is deprecated and will be removed: use "
                  "camkit3d.quick_view.quick_view() instead (same arguments).",
                  DeprecationWarning, stacklevel=2)
    return quick_view(*args, **kwargs)
