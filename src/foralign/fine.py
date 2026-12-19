"""Adaptive voxel filtering and point-to-plane ICP on a TLS alpha shape."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np
from scipy.spatial import Delaunay, QhullError
from scipy.spatial.transform import Rotation

from .geometry import as_points, transform_points, validate_transform
from .voxels import confident_mask, downsample


@dataclass(frozen=True)
class FineConfig:
    """Distances are in metres. Downsampling, if enabled, precedes meshing.

    max_correspondence limits the Euclidean gap to the nearest TLS triangle.
    It can reject points falling in holes in the alpha shape.
    """

    voxel_size: float = 0.5
    max_depth: int = 4
    alpha: float = 0.05
    max_iterations: int = 15
    tolerance: float = 0.01
    downsample: float | None = None
    max_correspondence: float | None = None

    def __post_init__(self) -> None:
        for key in ("voxel_size", "alpha", "tolerance", "downsample", "max_correspondence"):
            value = getattr(self, key)
            if key in ("downsample", "max_correspondence") and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be a finite positive distance in metres.")
        for key in ("max_depth", "max_iterations"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{key} must be an integer.")
        if not 0 <= self.max_depth <= 30:
            raise ValueError("max_depth must be between 0 and 30.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")


@dataclass(frozen=True)
class FineIteration:
    """Post-step mean absolute distance to this iteration's tangent planes (m)."""

    iteration: int
    voxel_count: int
    point_count: int
    plane_mae: float


@dataclass(frozen=True)
class FineResult:
    """Total 4×4 DLS-to-TLS matrix, including the initial alignment."""

    matrix: np.ndarray
    history: tuple[FineIteration, ...]
    converged: bool


def _alpha_triangles(points: np.ndarray, alpha: float) -> np.ndarray:
    """Boundary of Delaunay tetrahedra with circumsphere radii at most alpha."""
    try:
        mesh = Delaunay(points)
    except QhullError as exc:
        raise ValueError("TLS meshing failed. Check for duplicate or coplanar points.") from exc

    # The lifted facet equation is n·x + h(s |x|² + t) + b = 0.
    # Completing the square gives the circumcenter -n/(2hs). Measure
    # its distance to a vertex instead of subtracting two large squares.
    equations = mesh.equations
    with np.errstate(divide="ignore", invalid="ignore"):
        centers = -equations[:, :3] / (2 * mesh.paraboloid_scale * equations[:, 3:4])
        radii = np.linalg.norm(centers - points[mesh.simplices[:, 0]], axis=1)
    kept = radii <= alpha
    if not np.any(kept):
        raise ValueError("Empty TLS mesh. Increase alpha or reduce the downsampling distance.")

    # Neighbor i lies across the face opposite vertex i. Boundary faces
    # separate a kept tetrahedron from the exterior or a rejected one.
    faces = []
    for i, neighbor in enumerate(mesh.neighbors.T):
        boundary = kept & ((neighbor < 0) | ~kept[neighbor])
        faces.append(np.delete(mesh.simplices[boundary], i, axis=1))
    return np.vstack(faces).astype(np.uint32)


class _AlphaSurface:
    """Build the stationary mesh once and query it in batches, without a viewer."""

    def __init__(self, tls: np.ndarray, alpha: float):
        try:
            import open3d as o3d
        except ImportError as exc:
            raise ImportError(
                "Fine alignment requires Open3D. Install foralign[full]."
            ) from exc

        triangles = _alpha_triangles(tls, alpha)
        vertices = tls.astype(np.float32)
        # Reject faces that collapse at Open3D's working precision.
        a, b, c = vertices[triangles.T]
        valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0
        if not np.any(valid):
            raise ValueError("No valid TLS triangles. Check the scale of the coordinates.")
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(triangles[valid]))
        self._tensor = o3d.core.Tensor

    def closest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        closest = np.empty_like(points)
        normals = np.empty_like(points)
        batch_size = 65_536
        for start in range(0, len(points), batch_size):
            batch = slice(start, start + batch_size)
            query = self._tensor(points[batch].astype(np.float32))
            result = self._scene.compute_closest_points(query)
            closest[batch] = result["points"].numpy()
            # The sign of a face normal cancels on the two sides of the
            # linear system and in the absolute residual.
            normals[batch] = result["primitive_normals"].numpy()
        if not np.isfinite(closest).all() or not np.isfinite(normals).all():
            raise ValueError(
                "Invalid TLS mesh correspondences. Check alpha and the input points."
            )
        return closest, normals


def _plane_step(
    points: np.ndarray, closest: np.ndarray, normals: np.ndarray
) -> tuple[np.ndarray, float]:
    """Fit one small, rigid update about the selected points' centroid."""
    center = points.mean(axis=0)
    # n · (w × p + t) = (p × n) · w + n · t. Solve directly to avoid squaring
    # the condition number by forming the normal equations.
    jacobian = np.column_stack((np.cross(points - center, normals), normals))
    rhs = np.einsum("ij,ij->i", closest - points, normals)
    step, _, rank, _ = np.linalg.lstsq(jacobian, rhs, rcond=None)
    if rank < 6:
        raise ValueError(
            "Point-to-plane alignment is underconstrained. "
            "Include overlapping surfaces with a wider range of normals."
        )

    rotation = Rotation.from_rotvec(step[:3]).as_matrix()
    update = np.eye(4)
    update[:3, :3] = rotation
    update[:3, 3] = center - rotation @ center + step[3:]
    residual = np.einsum("ij,ij->i", transform_points(points, update) - closest, normals)
    return update, float(np.mean(np.abs(residual)))


def refine(
    dls: np.ndarray,
    tls: np.ndarray,
    initial: np.ndarray | None = None,
    config: FineConfig = FineConfig(),
) -> FineResult:
    """Refine a near-aligned DLS scan against a TLS scan, both in metres.

    Pass the original DLS coordinates and the coarse matrix, or pass already
    registered DLS coordinates with no initial matrix. Each returned matrix maps
    the supplied DLS coordinates directly into the supplied TLS frame. Neither
    input is modified. A residual above tolerance at the iteration limit yields
    a last estimate with converged=False.
    """
    source = as_points(dls, "dls")
    target = as_points(tls, "tls")
    matrix = np.eye(4) if initial is None else validate_transform(initial).copy()

    # Open3D raycasting accepts float32. Work close to zero so centimetre-scale
    # differences survive even for scans in projected map coordinates.
    center = target.mean(axis=0)
    target = target - center
    matrix[:3, 3] -= center
    source = transform_points(source, matrix)
    origin = np.minimum(source.min(axis=0), target.min(axis=0))
    if config.downsample is not None:
        source = downsample(source, origin, config.downsample)
        target = downsample(target, origin, config.downsample)
    if len(target) < 5 or np.linalg.matrix_rank(target - target.mean(axis=0)) < 3:
        raise ValueError("TLS alpha meshing requires at least five non-coplanar points.")

    history = []
    surface = None
    for iteration in range(1, config.max_iterations + 1):
        mask, count = confident_mask(
            source, target, origin, config.voxel_size, config.max_depth
        )
        selected = source[mask]
        if len(selected) < 6:
            raise ValueError(
                f"Insufficient confident overlap at iteration {iteration} "
                f"({len(selected)} DLS points). Check the initial transform and voxel_size."
            )
        if surface is None:
            surface = _AlphaSurface(target, config.alpha)
        closest, normals = surface.closest(selected)
        if config.max_correspondence is not None:
            keep = np.linalg.norm(selected - closest, axis=1) <= config.max_correspondence
            selected, closest, normals = selected[keep], closest[keep], normals[keep]
            if len(selected) < 6:
                raise ValueError(
                    f"Only {len(selected)} DLS points within max_correspondence of the TLS "
                    f"mesh at iteration {iteration}. Check the initial transform and alpha."
                )
        update, mae = _plane_step(selected, closest, normals)
        source = transform_points(source, update)
        matrix = update @ matrix
        history.append(FineIteration(iteration, count, len(selected), mae))
        if mae <= config.tolerance:
            break

    matrix[:3, 3] += center
    return FineResult(matrix, tuple(history), history[-1].plane_mae <= config.tolerance)
