"""Geometry shared by both registration stages.

A matrix T maps source coordinates (DLS) into the reference frame (TLS).
Points are stored as rows, so the equivalent NumPy expression is xyz @ R.T + t.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Points = NDArray[np.float64]


def as_points(points: ArrayLike, name: str = "points") -> Points:
    """Validate a nonempty XYZ array in metres without modifying the input."""
    data = np.asarray(points)
    if data.ndim != 2 or data.shape[1] != 3 or not len(data):
        raise ValueError(f"{name} must have shape (N, 3) with N > 0, got {data.shape}")
    if data.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    data = np.asarray(data, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains NaN or infinite coordinates")
    return data


def validate_transform(matrix: ArrayLike) -> Points:
    """Require a proper 3D rigid transform, including its homogeneous last row."""
    t = np.asarray(matrix)
    if t.shape != (4, 4) or t.dtype.kind not in "fiu" or not np.isfinite(t).all():
        raise ValueError("Expected a finite 4x4 rigid transformation matrix")
    t = t.astype(np.float64, copy=False)
    r = t[:3, :3]
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError("The last row must be [0, 0, 0, 1]")
    if np.linalg.det(r) <= 0 or not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError("Expected a rotation without reflection, scaling or shear")
    return t


def transform_points(points: ArrayLike, matrix: ArrayLike) -> Points:
    """Return transformed points while leaving the input unchanged."""
    xyz = as_points(points)
    t = validate_transform(matrix)
    return xyz @ t[:3, :3].T + t[:3, 3]


def fit_rigid(source: ArrayLike, target: ArrayLike) -> Points:
    """Least-squares rigid fit to corresponding non-collinear points by SVD."""
    src, dst = as_points(source, "source"), as_points(target, "target")
    if len(src) != len(dst) or len(src) < 3:
        raise ValueError("Rigid fitting requires at least three matching pairs")
    center_src, center_dst = src.mean(axis=0), dst.mean(axis=0)
    u, s, vt = np.linalg.svd((src - center_src).T @ (dst - center_dst))
    if s[1] <= 1e-12 * s[0]:
        raise ValueError("Degenerate correspondences: use at least three non-collinear pairs")
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    matrix = np.eye(4)
    matrix[:3, :3] = vt.T @ u.T
    matrix[:3, 3] = center_dst - matrix[:3, :3] @ center_src
    return matrix
