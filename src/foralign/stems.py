"""Extract one ground-level graph node per selected stem cluster."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import hdbscan
import numpy as np
from numpy.typing import ArrayLike

from .geometry import Points, as_points
from .terrain import Terrain

_FEATURES = ("normalized_count", "linearity", "vertical_alignment")
_DEFAULT_WEIGHTS = (0.1, 0.4, 0.5)


def _score_features(features: Points, weights: tuple[float, float, float]) -> Points:
    """Score one scan in the column order count, linearity, vertical alignment."""
    if not len(features):
        raise ValueError("At least one cluster is required for scoring")
    if not np.isfinite(features).all() or np.any(features < 0):
        raise ValueError("Stem features must be finite and nonnegative")
    peaks = features.max(axis=0)
    # A feature that is zero for every candidate cannot distinguish stems.
    count, linearity, vertical = np.divide(
        features, peaks, out=np.zeros_like(features), where=peaks > 0
    ).T
    wc, wl, wv = weights
    # Preserve the operation order and the scale of custom weights in ed07164.
    return wl * linearity + wc * count + wv * vertical


def calculate_weighted_score(
    cluster_data: dict[int, dict[str, float]],
    linearity_weight: float = _DEFAULT_WEIGHTS[1],
    count_weight: float = _DEFAULT_WEIGHTS[0],
    vertical_alignment_weight: float = _DEFAULT_WEIGHTS[2],
) -> dict[int, dict[str, float]]:
    """Update each cluster's score and return the same dictionary.

    Compatible with the original ForAlign notebook (ed07164, cell 63828f86).
    Pass the output of analyze_clusters for one platform at a time. Each
    feature is divided by its maximum within that scan. An all-zero column
    contributes zero. The notebook's positional arguments begin with linearity,
    whereas StemConfig.weights follows the feature array's count-first order.
    """
    features = np.asarray(
        [[row[key] for key in _FEATURES] for row in cluster_data.values()], dtype=float
    )
    weights = (count_weight, linearity_weight, vertical_alignment_weight)
    if not all(isfinite(w) for w in weights):
        raise ValueError("Scoring weights must be finite")
    scores = _score_features(features, weights)
    for row, score in zip(cluster_data.values(), scores, strict=True):
        row["score"] = float(score)
    return cluster_data


@dataclass(frozen=True)
class StemConfig:
    """Parameters for a single scan. Distances are in metres, sigma in grid cells.

    Weights multiply max-normalized relative point count, first principal
    component variance fraction and absolute vertical alignment, in that order.
    Defaults reproduce the stem ranking in the original ForAlign notebook.
    """

    height_min: float = 4.5
    height_max: float = 5.0
    resolution: float = 0.5
    sigma: float = 1.0
    min_cluster_size: int = 3
    min_samples: int = 100
    cluster_selection_epsilon: float = 0.5
    keep_fraction: float = 0.2
    weights: tuple[float, float, float] = _DEFAULT_WEIGHTS

    def __post_init__(self) -> None:
        for name in (
            "height_min",
            "height_max",
            "resolution",
            "sigma",
            "cluster_selection_epsilon",
            "keep_fraction",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.height_min >= self.height_max:
            raise ValueError("height_min must be less than height_max")
        if self.resolution <= 0 or self.sigma < 0 or self.cluster_selection_epsilon < 0:
            raise ValueError(
                "Use positive resolution and nonnegative sigma and cluster_selection_epsilon"
            )
        if not 0 < self.keep_fraction <= 1:
            raise ValueError("keep_fraction must be in (0, 1]")
        for name, minimum in (("min_cluster_size", 2), ("min_samples", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        # Convert TOML arrays to tuples for an immutable configuration.
        try:
            weights = tuple(self.weights)
        except TypeError as exc:
            raise ValueError("weights must be a sequence of three numbers") from exc
        if (
            len(weights) != 3
            or any(
                isinstance(w, bool) or not isinstance(w, Real) or not isfinite(w) or w < 0
                for w in weights
            )
            or not any(weights)
        ):
            raise ValueError(
                "weights must be three nonnegative finite numbers with a positive sum"
            )
        object.__setattr__(self, "weights", tuple(float(w) for w in weights))


@dataclass(frozen=True)
class StemResult:
    """Selected bases and scores, plus candidate and slice counts before ranking."""

    bases: Points
    scores: Points
    cluster_count: int
    slice_count: int


def _height_slice(offground: Points, terrain: Terrain, config: StemConfig) -> Points:
    """Keep original XYZ in the chosen height band. Limit temporary arrays on large scans."""
    mask = np.empty(len(offground), dtype=bool)
    batch = 500_000
    for start in range(0, len(offground), batch):
        block = offground[start : start + batch]
        ground_z = terrain.sample(block[:, :2])
        mask[start : start + batch] = (block[:, 2] >= ground_z + config.height_min) & (
            block[:, 2] <= ground_z + config.height_max
        )
    return offground[mask]


def _describe_clusters(points: Points, labels: np.ndarray) -> tuple[Points, Points]:
    """Compute XY centroids and the three ranking features, excluding HDBSCAN noise."""
    # Group once rather than scanning the full point array for each tree.
    members = np.flatnonzero(labels >= 0)
    if not len(members):
        raise ValueError(
            "HDBSCAN found no stems. Check the height band, min_samples and min_cluster_size"
        )
    ordered = members[np.argsort(labels[members], kind="stable")]
    boundaries = np.flatnonzero(np.diff(labels[ordered])) + 1
    groups = np.split(ordered, boundaries)
    centers = np.empty((len(groups), 2))
    features = np.zeros((len(groups), 3))
    for i, indices in enumerate(groups):
        cluster = points[indices]
        center = cluster.mean(axis=0)
        centers[i] = center[:2]
        features[i, 0] = len(indices) / len(members)
        centered = cluster - center
        values, axes = np.linalg.eigh(centered.T @ centered)
        if values[-1] > 0:
            features[i, 1] = values[-1] / values.sum()
            # A repeated leading eigenvalue gives no unique stem direction.
            if not np.isclose(values[-1], values[-2], rtol=1e-10, atol=0):
                features[i, 2] = abs(axes[2, -1])
    return centers, features


def extract_stems(
    ground: ArrayLike, offground: ArrayLike, config: StemConfig = StemConfig()
) -> StemResult:
    """Cluster a terrain-relative slice and rank the resulting stem candidates.

    Each returned base is the XY centroid of a cluster with the local terrain
    elevation as Z. Up to four candidates are retained even when the selected
    fraction would leave fewer than four nodes for graph construction.
    """
    terrain = Terrain.from_ground(as_points(ground, "ground"), config.resolution, config.sigma)
    points = _height_slice(as_points(offground, "offground"), terrain, config)
    if len(points) < config.min_cluster_size or len(points) <= config.min_samples:
        raise ValueError(
            f"Only {len(points)} points in the {config.height_min:g}–{config.height_max:g} m "
            "height band. Check ground coverage and units or adjust the band and clustering parameters"
        )
    labels = hdbscan.HDBSCAN(
        min_cluster_size=int(config.min_cluster_size),
        min_samples=int(config.min_samples),
        cluster_selection_epsilon=float(config.cluster_selection_epsilon),
    ).fit_predict(points)
    centers, features = _describe_clusters(points, labels)
    elevation = terrain.sample(centers)
    valid = np.flatnonzero(np.isfinite(elevation))
    if not len(valid):
        raise ValueError("No stem centroids have terrain support. Check the DTM resolution")

    # Use every non-noise cluster in this scan for the three normalization maxima.
    scores = _score_features(features, config.weights)
    # Break ties spatially, independent of HDBSCAN label numbering.
    x, y = centers[valid].T
    ranking = np.lexsort((y, x, -scores[valid]))
    selected = valid[ranking[: max(4, int(len(valid) * config.keep_fraction))]]
    bases = np.column_stack((centers[selected], elevation[selected]))
    return StemResult(bases, scores[selected], len(centers), len(points))
