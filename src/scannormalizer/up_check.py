"""Geometric cues for the occlusal (up) direction of a scan.

The canonical frame has the crowns pointing to +Z for both jaws. The network sometimes
picks the wrong Z sign (the error shows up as a 180-degree rotation around Y), so these
cues decide the Z sign from the mesh surface instead:

* Open scans (a cut at the gum line): the area-weighted sum of the face normals points
  towards the crowns.
* Closed scans (scan with a base): the flat base has the largest area whose normals point
  straight away from the crowns. When the flat area facing down and the one facing up
  differ by less than MIN_BASE_MARGIN, there is no decision and the network's choice is kept.

Both cues assume the face winding is consistent and outward, as the scanner exports it.
"""

from dataclasses import dataclass

import numpy as np

OPEN_MIN_STRENGTH = 0.1  # |sum(area * normal)| / total area; ~0 for closed meshes
OPEN_MIN_Z_RATIO = 0.5  # the summed normal must point mostly along the PCA Z axis
FLAT_NORMAL_COS = 0.98  # faces this aligned with +-Z count as flat
MIN_BASE_MARGIN = 0.05  # min (down - up) flat area fraction to trust the base cue


@dataclass
class UpCue:
    sign: int | None  # +1: PCA +Z is the crown side, -1: PCA -Z is, None: no decision
    source: str | None  # "open", "base" or None
    strength: float


def up_sign_in_frame(vertices, faces, basis):
    """Return which way the crowns point along the Z axis of the frame `vertices @ basis`."""
    vertices = np.asarray(vertices, dtype=np.float64) @ np.asarray(basis, dtype=np.float64)
    faces = np.asarray(faces)
    if faces.ndim != 2 or len(faces) == 0:
        return UpCue(None, None, 0.0)

    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    total = double_area.sum()
    if total <= 0:
        return UpCue(None, None, 0.0)

    normal_sum = cross.sum(axis=0) / total
    strength = float(np.linalg.norm(normal_sum))
    if strength > OPEN_MIN_STRENGTH:
        if abs(normal_sum[2]) / strength < OPEN_MIN_Z_RATIO:
            return UpCue(None, "open", strength)
        return UpCue(1 if normal_sum[2] > 0 else -1, "open", strength)

    valid = double_area > 0
    normal_z = cross[valid, 2] / double_area[valid]
    area = double_area[valid] / total
    flat_up = float(area[normal_z > FLAT_NORMAL_COS].sum())
    flat_down = float(area[normal_z < -FLAT_NORMAL_COS].sum())
    margin = flat_down - flat_up
    if abs(margin) < MIN_BASE_MARGIN:
        return UpCue(None, "base", abs(margin))
    # The base faces point away from the crowns.
    return UpCue(1 if margin > 0 else -1, "base", abs(margin))
