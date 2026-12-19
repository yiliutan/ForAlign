"""Coarse DLS-to-TLS alignment using local tree triangles and a sparse assignment MILP."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from numbers import Integral, Real
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .geometry import as_points, fit_rigid, transform_points


@dataclass(frozen=True)
class MatchConfig:
    """Neighbor count and tolerances for lengths (m) and corner angles (degrees).

    The distance threshold applies to both XY side differences during matching
    and 3D base residuals when checking the final fit.
    """

    neighbors: int = 3
    distance_threshold: float = 0.5
    angle_threshold_deg: float = 10.0

    def __post_init__(self) -> None:
        if not isinstance(self.neighbors, Integral) or self.neighbors < 2:
            raise ValueError("neighbors must be an integer of at least 2")
        for field in ("distance_threshold", "angle_threshold_deg"):
            value = getattr(self, field)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{field} must be a finite positive number")
        if self.angle_threshold_deg > 180:
            raise ValueError("angle_threshold_deg cannot exceed 180")


@dataclass(frozen=True)
class MatchResult:
    """Indices refer to the original DLS (column 0) and TLS (column 1) bases.

    Counts refer to complete triangle correspondences. RMSE is the root mean
    squared 3D distance between distinct matched tree bases, in metres.
    """

    matrix: np.ndarray
    pairs: np.ndarray
    candidate_count: int
    selected_count: int
    rmse: float


def _triangles(xy: np.ndarray, k: int) -> np.ndarray:
    """Find triangles for which each vertex sees both others in its k-neighborhood."""
    if len(xy) < 3:
        raise ValueError("Matching needs at least three tree bases in each scan")
    distances, indices = cKDTree(xy).query(xy, k=min(len(xy), k + 1))
    if np.any(distances[:, 1] == 0):
        raise ValueError("Duplicate tree base XY coordinates in a scan")
    adj = [set(row[1:]) for row in indices]
    # Enumerate each clique only once, at its smallest vertex index.
    triples = []
    for i, row in enumerate(adj):
        mutual = sorted(j for j in row if i < j and i in adj[j])
        for j, h in combinations(mutual, 2):
            if j in adj[h] and h in adj[j]:
                triples.append((i, j, h))
    triangles = np.asarray(triples, dtype=np.intp).reshape(-1, 3)
    a, b, c = xy[triangles].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    area2 = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    # Pick a common winding, excluding collinear triples with unstable orientation.
    scale = np.linalg.norm(ab, axis=1) * np.linalg.norm(ac, axis=1)
    reverse = area2 < 0
    triangles[reverse] = triangles[reverse][:, [0, 2, 1]]
    triangles = triangles[np.abs(area2) > 1e-10 * scale]
    if not len(triangles):
        raise ValueError(
            "No non-collinear mutual triangles. Check tree bases or increase neighbors."
        )
    return triangles


def _descriptors(xy: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Represent each oriented triangle by all three side lengths and angles."""
    points = xy[triangles]
    outgoing = np.roll(points, -1, axis=1) - points
    incoming = np.roll(points, 1, axis=1) - points
    # Relative angles from cross and dot products avoid subtracting wrapped bearings.
    cross = outgoing[:, :, 0] * incoming[:, :, 1] - outgoing[:, :, 1] * incoming[:, :, 0]
    dot = np.sum(outgoing * incoming, axis=2)
    return np.column_stack((np.linalg.norm(outgoing, axis=2), np.arctan2(cross, dot)))


def _candidates(
    dls: np.ndarray, tls: np.ndarray, config: MatchConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Return feasible triangle correspondences and normalized geometric discrepancies."""
    source = _triangles(dls, config.neighbors)
    target = _triangles(tls, config.neighbors)
    # All three rotations preserve orientation. Neighbor ranks can differ between scans.
    target = np.concatenate([np.roll(target, i, axis=1) for i in range(3)])
    scale = np.repeat([config.distance_threshold, np.deg2rad(config.angle_threshold_deg)], 3)
    left = _descriptors(dls, source) / scale
    right = _descriptors(tls, target) / scale
    index = cKDTree(right)
    # An L-infinity ball checks every edge and angle against its own threshold.
    counts = index.query_ball_point(left, 1.0, p=np.inf, return_length=True)
    if not counts.sum():
        raise ValueError("No matching tree triangles. Check overlap, tolerances and neighbors.")
    if counts.sum() > 100_000:
        raise ValueError(
            "Too many triangle candidates. Tighten tolerances or reduce neighbors."
        )
    i = np.repeat(np.arange(len(source)), counts)
    j = np.concatenate(index.query_ball_point(left, 1.0, p=np.inf, return_sorted=True)).astype(
        np.intp
    )
    error = np.mean((left[i] - right[j]) ** 2, axis=1)
    return np.stack((source[i], target[j]), axis=-1), error


def _select(triangles: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Maximize the number of whole triangles with one-to-one tree assignments.

    A single binary variable per triangle replaces the three equal-valued
    branch variables in the notebook. The first variables encode tree pairs.
    """
    pairs, inverse = np.unique(triangles.reshape(-1, 2), axis=0, return_inverse=True)
    n, m = len(pairs), len(triangles)
    pair_ids = np.arange(n)
    src, dst = [np.unique(column, return_inverse=True)[1] for column in pairs.T]
    dst += src.max() + 1
    rows = dst.max() + 1
    incidence = rows + np.arange(3 * m)
    # One row per source and target tree: sum(x_pair) <= 1.
    # Three rows per triangle: y_triangle - x_pair <= 0.
    row = np.concatenate((src, dst, incidence, incidence))
    col = np.concatenate((pair_ids, pair_ids, np.repeat(n + np.arange(m), 3), inverse.ravel()))
    values = np.ones(len(row))
    values[-3 * m :] = -1.0
    constraints = coo_matrix((values, (row, col)), shape=(rows + 3 * m, n + m)).tocsc()
    upper = np.concatenate((np.ones(rows), np.zeros(3 * m)))
    # The total tie-break penalty is < 1, so it never costs a complete triangle.
    cost = np.concatenate((np.zeros(n), -1.0 + error / (m + 1)))
    result = milp(
        cost,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(constraints, -np.inf, upper),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(f"Tree assignment failed: {result.message}")
    # A free, unused pair variable cannot introduce an unsupported correspondence.
    return triangles[result.x[n:] > 0.5]


def _consistent_pairs(
    dls: np.ndarray, tls: np.ndarray, chosen: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Check that disconnected local matches explain one global rigid transform."""
    pairs, inverse = np.unique(chosen.reshape(-1, 2), axis=0, return_inverse=True)
    ids = inverse.reshape(-1, 3)
    source, target = dls[pairs[:, 0]], tls[pairs[:, 1]]

    def errors(matrix: np.ndarray) -> np.ndarray:
        return np.linalg.norm(transform_points(source, matrix) - target, axis=1)

    matrix = fit_rigid(source, target)
    residuals = errors(matrix)
    if residuals.max() <= threshold:
        return matrix, pairs, len(chosen)

    # Repeated layouts can produce disjoint, mutually incompatible triangle matches.
    # Test deterministic seeds and require a strict majority of complete triangles.
    best = None
    best_score = (len(chosen) // 2, -np.inf)
    seeds = np.linspace(0, len(ids) - 1, min(len(ids), 128), dtype=int)
    for triangle in ids[seeds]:
        distances = errors(fit_rigid(source[triangle], target[triangle]))
        supported = np.all(distances[ids] <= threshold, axis=1)
        count = int(supported.sum())
        if count <= len(chosen) // 2:
            continue
        keep = np.unique(ids[supported])
        score = (count, -float(np.mean(distances[keep] ** 2)))
        if score > best_score:
            best, best_score = keep, score
    if best is None:
        raise ValueError(
            "No consistent pose for matched triangles. Inspect tree matches and overlap."
        )
    matrix = fit_rigid(source[best], target[best])
    if errors(matrix)[best].max() > threshold:
        raise ValueError(
            "Inconsistent tree matches after refitting. Check alignment and tolerances."
        )
    warn("Discarded inconsistent local triangles before fitting the coarse pose.", stacklevel=3)
    return matrix, pairs[best], best_score[0]


def match_trees(
    dls: ArrayLike, tls: ArrayLike, config: MatchConfig = MatchConfig()
) -> MatchResult:
    """Fit a DLS-to-TLS rigid transform from tree bases in two gravity-aligned scans.

    Each input contains one XYZ location per stem, with Z sampled from its terrain
    model. Triangle search uses XY only. The 3D fit checks its residuals against
    the distance threshold. Symmetric stands may admit several valid poses.
    """
    dls, tls = as_points(dls, "dls"), as_points(tls, "tls")
    candidates, error = _candidates(dls[:, :2], tls[:, :2], config)
    chosen = _select(candidates, error)
    if len(chosen) == 1 and np.sum(np.isclose(error, error.min(), atol=1e-12)) > 1:
        warn("Ambiguous triangle match. Check the pose or include more trees.", stacklevel=2)
    matrix, pairs, selected = _consistent_pairs(dls, tls, chosen, config.distance_threshold)
    delta = transform_points(dls[pairs[:, 0]], matrix) - tls[pairs[:, 1]]
    rmse = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
    return MatchResult(matrix, pairs, len(candidates), selected, rmse)
