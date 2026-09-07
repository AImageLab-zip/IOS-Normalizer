"""Optional post-alignment rotations loaded from a YAML file.

The file mirrors the preprocessing configs used elsewhere, but is applied at the
very end: after the normalizer has oriented the scan, these extra rotations act
in the aligned reference frame.

Layout::

    # applied to any scan when no matching jaw section exists
    transforms:
      - type: rotate
        axis: [0, 1, 0]     # any vector, normalised automatically
        angle_deg: 180

    lower:
      transforms:
        - type: rotate
          axis: [1, 0, 0]
          angle_deg: 90

    upper:
      transforms:
        - type: rotate
          axis: [1, 0, 0]
          angle_deg: 90
        - type: rotate
          axis: [0, 1, 0]
          angle_deg: 180

Only ``type: rotate`` is supported. Transforms are applied in listed order. A
jaw section, when present, fully replaces the top-level ``transforms`` list for
that jaw.
"""

from pathlib import Path

import numpy as np
import yaml

JAW_KEYS = ("lower", "upper")


def _rotation_row_matrix(axis, angle_deg):
    """3x3 rotation for the row-vector convention used by the normalizer (``v @ R``)."""
    axis = np.asarray(axis, dtype=np.float64).reshape(-1)
    if axis.shape != (3,):
        raise ValueError(f"rotation axis must have 3 components, got {axis.tolist()}")
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        raise ValueError("rotation axis must be a non-zero vector")
    x, y, z = axis / norm

    angle = np.deg2rad(float(angle_deg))
    c, s = np.cos(angle), np.sin(angle)

    # Rodrigues' rotation formula (column-vector convention)...
    col = np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ],
        dtype=np.float64,
    )
    # ...transposed so it composes on the right of a row vector.
    return col.T


def _parse_transforms(entries):
    matrix = np.eye(3, dtype=np.float64)
    for index, entry in enumerate(entries or [], start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"transform #{index} must be a mapping")
        transform_type = str(entry.get("type", "")).lower()
        if transform_type != "rotate":
            raise ValueError(
                f"transform #{index}: only 'rotate' is supported, got {entry.get('type')!r}"
            )
        if "axis" not in entry or "angle_deg" not in entry:
            raise ValueError(f"transform #{index}: 'rotate' needs 'axis' and 'angle_deg'")
        matrix = matrix @ _rotation_row_matrix(entry["axis"], entry["angle_deg"])
    return matrix


class ScanPostprocessing:
    """Extra rotations applied to the alignment matrix as the last step."""

    def __init__(self, matrices):
        self._matrices = matrices

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path, "r") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: top level must be a YAML mapping")

        matrices = {}
        if "transforms" in raw:
            matrices["default"] = _parse_transforms(raw.get("transforms"))
        for jaw in JAW_KEYS:
            section = raw.get(jaw)
            if section is None:
                continue
            if not isinstance(section, dict):
                raise ValueError(f"{path}: '{jaw}' section must be a mapping")
            matrices[jaw] = _parse_transforms(section.get("transforms"))

        if not matrices:
            raise ValueError(
                f"{path}: no transforms found; expected a top-level 'transforms' list "
                "and/or 'lower'/'upper' sections"
            )
        return cls(matrices)

    def matrix_for(self, jaw):
        """Return the (3, 3) row-vector rotation for ``jaw`` ('lower'/'upper'/None).

        Falls back to the top-level ``transforms`` list, then to identity.
        """
        if jaw in self._matrices:
            return self._matrices[jaw].copy()
        if "default" in self._matrices:
            return self._matrices["default"].copy()
        return np.eye(3, dtype=np.float64)

    def has_rotation_for(self, jaw):
        return not np.allclose(self.matrix_for(jaw), np.eye(3))
