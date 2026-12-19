"""Shared, half-open voxels for confidence filtering during refinement."""

from __future__ import annotations

from math import prod, sqrt

import numpy as np


def _cell_ids(points: np.ndarray, origin: np.ndarray, size: float) -> np.ndarray:
    """Assign consecutive IDs, without allocating a dense 3D grid."""
    cells = np.floor((points - origin) / size)
    if np.max(np.abs(cells)) >= 2**52:
        raise ValueError("Voxel size is too small for the coordinate range.")
    ijk = cells.astype(np.int64)
    # Subtract a *shared* offset, since the moving cloud may cross the original bounds.
    ijk -= ijk.min(axis=0)
    shape = tuple(int(v) + 1 for v in ijk.max(axis=0))
    # Compact keys accelerate sorting. Fall back to full tuples on very sparse grids.
    if prod(shape) <= np.iinfo(np.intp).max:
        keys = np.ravel_multi_index(ijk.T, shape)
        return np.unique(keys, return_inverse=True)[1]
    return np.unique(ijk, axis=0, return_inverse=True)[1].reshape(-1)


def _centroids(
    points: np.ndarray, ids: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return centroids and occupancy for a common range of cell IDs."""
    counts = np.bincount(ids, minlength=count)
    means = np.column_stack([np.bincount(ids, weights=c, minlength=count) for c in points.T])
    present = counts > 0
    np.divide(means, counts[:, None], out=means, where=present[:, None])
    return means, present


def downsample(points: np.ndarray, origin: np.ndarray, size: float) -> np.ndarray:
    """Represent each occupied cell by the mean of all its points."""
    ids = _cell_ids(points, origin, size)
    return _centroids(points, ids, int(ids.max()) + 1)[0]


def confident_mask(
    dls: np.ndarray, tls: np.ndarray, origin: np.ndarray, size: float, max_depth: int
) -> tuple[np.ndarray, int]:
    """Select DLS points in overlapping cells with close DLS and TLS centroids.

    A leaf is accepted at the first level where its centroids are within a quarter
    of its diagonal. Only rejected cells containing both scans can yield useful
    children. A point is assigned to exactly one leaf, even on a grid boundary.
    """
    accepted = np.zeros(len(dls), dtype=bool)
    voxel_count = 0
    moving = np.arange(len(dls))
    fixed = np.arange(len(tls))
    for _ in range(max_depth + 1):
        if not moving.size or not fixed.size:
            break
        source = dls[moving]
        target = tls[fixed]
        ids = _cell_ids(np.concatenate((source, target)), origin, size)
        count = int(ids.max()) + 1
        src_ids, dst_ids = ids[: len(source)], ids[len(source) :]
        src_centers, has_src = _centroids(source, src_ids, count)
        dst_centers, has_dst = _centroids(target, dst_ids, count)
        shared = has_src & has_dst
        distances = np.linalg.norm(src_centers - dst_centers, axis=1)
        good = shared & (distances <= sqrt(3) * size / 4)
        accepted[moving[good[src_ids]]] = True
        voxel_count += int(np.count_nonzero(good))

        split = shared & ~good
        moving = moving[split[src_ids]]
        fixed = fixed[split[dst_ids]]
        size *= 0.5

    return accepted, voxel_count
