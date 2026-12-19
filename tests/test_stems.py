"""Terrain support, PCA ranking and end-to-end synthetic stem extraction."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from foralign.stems import StemConfig, _describe_clusters, _height_slice, extract_stems
from foralign.terrain import Terrain


def test_terrain_averages_duplicates_and_does_not_extrapolate():
    origin = [500000.0, 4000000.0, 50.0]
    ground = np.array([[0, 0, -1], [0, 0, 1], [2, 0, 2], [0, 2, 6]]) + origin
    dtm = Terrain.from_ground(ground, resolution=0.5, sigma=0.0)
    xy = (
        np.array([[0, 0], [0.5, 0.5], [2, 0], [0, 2], [1.75, 0.25], [2, 2], [-1, 1]])
        + origin[:2]
    )
    assert_allclose(dtm.sample(xy), [50, 52, 52, 56, 51.5, np.nan, np.nan], equal_nan=True)


def test_gaussian_smoothing_near_hull_does_not_spread_nan():
    ground = np.array([[0, 0, 7], [2, 0, 7], [0, 2, 7]], dtype=float)
    dtm = Terrain.from_ground(ground, resolution=0.5, sigma=1.0)
    assert_allclose(dtm.sample(np.array([[0, 0], [1, 1], [2, 2]])), [7, 7, np.nan])


def test_both_slice_endpoints_are_inclusive_near_hull():
    ground = np.array([[0, 0, 123.7], [4, 0, 123.7], [0, 6, 123.7]])
    dtm = Terrain.from_ground(ground, resolution=0.5, sigma=1.0)
    endpoints = np.vstack([ground + [0, 0, h] for h in (4.5, 5.0)])
    assert_array_equal(_height_slice(endpoints, dtm, StemConfig()), endpoints)


def test_terrain_rejects_degenerate_input_and_huge_grids():
    with pytest.raises(ValueError, match="non-collinear"):
        Terrain.from_ground(np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]]), 0.5, 1)
    with pytest.raises(ValueError, match="DTM grid too large"):
        Terrain.from_ground(np.array([[0, 0, 0], [1e6, 0, 0], [0, 2e6, 0]]), 0.5, 1)


def test_features_ignore_noise_and_keep_one_center_per_cluster():
    points = np.array([[10, 20, 0], [1, 2, 4], [12, 20, 0], [1, 2, 5], [1, 2, 6], [50, 50, 50]])
    centers, features = _describe_clusters(points, np.array([1, 5, 1, 5, 5, -1]))
    assert_allclose(centers, [[11, 20], [1, 2]])
    assert_allclose(features, [[0.4, 1, 0], [0.6, 1, 1]])
    with pytest.raises(ValueError, match="no stems"):
        _describe_clusters(points, np.full(len(points), -1))


def test_features_for_coincident_points_have_no_unique_direction():
    _, features = _describe_clusters(np.zeros((3, 3)), np.zeros(3, dtype=int))
    assert_allclose(features, [[1, 0, 0]])


def _plot():
    # The six stems are sampled with distinct densities and the exact same XY
    # centers at two different heights. The last two returns have no support.
    ground = np.array([[0, 0, 10], [12, 0, 10], [0, 12, 10], [12, 12, 10]])
    xy = np.array([[1, 1], [3, 6], [6, 2], [7, 10], [9, 4], [11, 8]])
    counts = np.arange(20, 26)
    points = []
    for (x, y), count in zip(xy, counts, strict=True):
        for height in (4.75, 8):
            z = np.linspace(-0.2, 0.2, count) + 10 + height
            points.extend([[x, y, z_i] for z_i in z])
    return ground, np.array([*points, [20, 0, 14.7], [20, 1, 18]]), xy, counts


@pytest.mark.parametrize("band", [(4.5, 5.0), (7.5, 8.5)])
def test_multiple_bands_one_ground_base_per_stem(band):
    ground, offground, xy, counts = _plot()
    backup = offground.copy()
    config = StemConfig(*band, min_samples=3, weights=[2, 0, 0])
    result = extract_stems(ground, offground, config)
    assert config.weights == (2, 0, 0)
    assert result.slice_count == counts.sum()
    assert result.cluster_count == len(xy)
    assert_allclose(result.bases[:, :2], xy[::-1][:4])
    assert_allclose(result.bases[:, 2], 10)
    assert_allclose(result.scores, 2 * counts[::-1][:4] / counts.max())
    assert_array_equal(offground, backup)


def test_keep_fraction_and_empty_slice():
    ground, offground, _, _ = _plot()
    result = extract_stems(ground, offground, StemConfig(min_samples=3, keep_fraction=0.9))
    assert len(result.bases) == 5
    assert np.all(np.diff(result.scores) <= 0)
    with pytest.raises(ValueError, match="height band"):
        extract_stems(ground, offground, StemConfig(height_min=1, height_max=3))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"height_min": 5},
        {"height_max": np.inf},
        {"resolution": 0},
        {"sigma": -1},
        {"min_cluster_size": 1},
        {"min_samples": 1.2},
        {"min_samples": True},
        {"cluster_selection_epsilon": np.nan},
        {"keep_fraction": 0},
        {"keep_fraction": 2},
        {"weights": [0, 0, 0]},
        {"weights": [1, 1, -2]},
        {"weights": [1, np.inf, 0]},
        {"weights": [1]},
        {"weights": 2},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        StemConfig(**kwargs)


def test_recovered_default_score_drives_partial_retention():
    ground, offground, xy, counts = _plot()
    config = StemConfig(min_samples=3, keep_fraction=0.2)
    result = extract_stems(ground, offground, config)
    # All stems are exactly vertical lines. Only the count distinguishes them.
    assert_allclose(result.bases[:, :2], xy[::-1][:4])
    assert_allclose(result.scores, 0.9 + 0.1 * counts[::-1][:4] / counts.max())
