"""Command line: ``python -m camkit3d.analysis [pose_3d.npy]``.

Aligns the data and saves a front and a diagonal skeleton plot to the
current folder.

Author: Dr. Robert Seymour, OHBA, University of Oxford
License: GNU General Public License v3, 2026
"""

import numpy as np

from camkit3d.analysis import align_pose_to_standard_frame, plot_aligned_skeleton

if __name__ == "__main__":
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else "pose_3d.npy"
    points_3d = np.load(data_path)
    print(f"Loaded {data_path}: shape {points_3d.shape}")

    aligned, R, orient = align_pose_to_standard_frame(points_3d)
    plot_aligned_skeleton(aligned, output_path="aligned_skeleton_front.png", elev=0, azim=90)
    plot_aligned_skeleton(aligned, output_path="aligned_skeleton_diag.png", elev=25, azim=45)
    print("\nDone.")
