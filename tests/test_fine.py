"""Numerical and failure-mode tests for the fine registration stage."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from foralign import fine
from foralign.fine import FineConfig, refine
from foralign.geometry import transform_points
from foralign.voxels import confident_mask, downsample


def test_subdivide_only_rejected_shared_voxels():
    # Identical point on the x=1 grid boundary belongs to exactly one cell.
    dls = np.array([[0.05, 0, 0], [0.07, 0, 0], [1, 0, 0], [3, 0, 0]])
    tls = np.array([[0.06, 0, 0], [0.94, 0, 0], [0.95, 0, 0], [1, 0, 0]])
    mask, n = confident_mask(dls, tls, np.zeros(3), 1, 0)
    assert n == 1
    np.testing.assert_array_equal(mask, [False, False, True, False])
    mask, n = confident_mask(dls, tls, np.zeros(3), 1, 1)
    assert n == 2
    np.testing.assert_array_equal(mask, [True, True, True, False])


def test_shared_origin_and_half_open_downsampling():
    points = np.array([[0, 0, 0], [0.5, 0, 0], [1, 0, 0]])
    reduced = downsample(points, np.zeros(3), 1)
    np.testing.assert_array_equal(reduced, [[0.25, 0, 0], [1, 0, 0]])
    # The second scan is translated by exactly one voxel. Only x=1 overlaps.
    mask, count = confident_mask(points, points + [1, 0, 0], np.zeros(3), 1, 4)
    np.testing.assert_array_equal(mask, [False, False, True])
    assert count == 1


def test_alpha_shape_excludes_interior_faces():
    # The fifth point is inside the tetrahedron.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.2, 0.2]])
    triangles = fine._alpha_triangles(vertices, 3)
    assert triangles.shape == (4, 3)
    assert set(triangles.ravel()) == {0, 1, 2, 3}
    with pytest.raises(ValueError, match="Empty TLS mesh"):
        fine._alpha_triangles(vertices, 1e-5)


def test_plane_step_handles_zero_rotation_and_degenerate_normals():
    rng = np.random.default_rng(123)
    xyz = rng.normal(size=(24, 3))
    normals = rng.normal(size=xyz.shape)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    matrix, mae = fine._plane_step(xyz, xyz, normals)
    np.testing.assert_allclose(matrix, np.eye(4), atol=1e-12)
    assert mae < 1e-12
    with pytest.raises(ValueError, match="underconstrained"):
        fine._plane_step(xyz, xyz, np.tile([0, 0, 1], (len(xyz), 1)))


def test_no_overlap_and_coplanar_points_fail_before_meshing():
    xyz = np.random.default_rng(1).normal(size=(32, 3))
    with pytest.raises(ValueError, match="overlap"):
        refine(xyz + 50, xyz)
    xyz[:, 2] = 0
    with pytest.raises(ValueError, match="non-coplanar"):
        refine(xyz, xyz)


def test_max_correspondence_filters_euclidean_gaps(monkeypatch):
    class IncompleteSurface:
        def __init__(self, tls, alpha):
            pass

        def closest(self, points):
            normals = np.random.default_rng(51).normal(size=points.shape)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            projected = points.copy()
            projected[:20] += [0, 0.5, 0]
            projected[-1] += [0, 0.05, 0]
            return projected, normals

    monkeypatch.setattr(fine, "_AlphaSurface", IncompleteSurface)
    points = np.random.default_rng(42).normal(size=(26, 3))
    result = refine(points, points, config=FineConfig(max_correspondence=0.1, max_iterations=1))
    assert result.history[0].point_count == 6
    with pytest.raises(ValueError, match="Only 5 DLS points within max_correspondence"):
        refine(points, points, config=FineConfig(max_correspondence=0.01))


def test_iteration_limit_is_not_convergence(monkeypatch):
    # The mock noise cannot be explained by a single rigid transform.
    class NoisySurface:
        def __init__(self, tls, alpha):
            self.rng = np.random.default_rng(234)

        def closest(self, points):
            normals = self.rng.normal(size=points.shape)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            return points + self.rng.normal(0, 0.005, size=points.shape), normals

    monkeypatch.setattr(fine, "_AlphaSurface", NoisySurface)
    points = np.random.default_rng(83).normal(size=(100, 3))
    result = refine(points, points, config=FineConfig(max_iterations=2, tolerance=1e-6))
    assert not result.converged
    assert [step.iteration for step in result.history] == [1, 2]
    assert all(step.plane_mae > 1e-6 for step in result.history)


def test_refine_accumulates_rotation_and_initial_transform_in_map_coordinates():
    pytest.importorskip("open3d")
    # A triaxial ellipsoid has no continuous rotational symmetry.
    samples = np.random.default_rng(9).normal(size=(1200, 3))
    samples /= np.linalg.norm(samples, axis=1, keepdims=True)
    origin = np.array([500_000, 4_231_936, 100])
    tls = samples * [0.9, 0.7, 1.2] + origin
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler("xyz", [0.33, 0.05, 0.75]).as_matrix()
    truth[:3, 3] = origin + [1.2, 0.03, -0.9]
    dls = transform_points(tls, np.linalg.inv(truth))
    initial = truth.copy()
    error = Rotation.from_euler("xyz", [0.015, -0.012, 0.031]).as_matrix()
    initial[:3, :3] = error @ truth[:3, :3]
    initial[:3, 3] += [0.018, 0.028, 0.007]
    originals = [a.copy() for a in (dls, tls, initial)]

    result = refine(dls, tls, initial, FineConfig(alpha=0.8, tolerance=1e-5))
    assert result.converged
    assert 1 < len(result.history) <= 15
    assert result.history[-1].plane_mae <= 1e-5
    np.testing.assert_allclose(transform_points(dls, result.matrix), tls, rtol=0, atol=1e-4)
    for x, original in zip((dls, tls, initial), originals, strict=True):
        np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("tolerance", np.nan),
        ("voxel_size", 0),
        ("alpha", np.inf),
        ("max_depth", -1),
        ("max_depth", 4.5),
        ("max_iterations", False),
        ("max_iterations", 0),
        ("downsample", -0.1),
        ("max_correspondence", 0),
    ],
)
def test_config_checks(name, value):
    with pytest.raises(ValueError, match=name):
        FineConfig(**{name: value})
