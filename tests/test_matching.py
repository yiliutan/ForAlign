"""Exercise coarse matching on small, explicitly known forest layouts."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from foralign.geometry import transform_points
from foralign.matching import MatchConfig, _select, match_trees


def _transform():
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("z", 179.9, degrees=True).as_matrix()
    t[:3, 3] = [18, -4, 2.1]
    return t


def test_recovers_pose_across_wrapped_bearings_missing_stems_and_permutations():
    xyz = np.array(
        [
            [0, 0, 0],
            [3, 0, 0.2],
            [1, 2, 0.15],
            [1, 5, 0.02],
            [-1, 2, 0.25],
            [5, 3, 0.4],
        ]
    )
    # Remove one real tree, permute the others, and insert an unmatched one.
    order = np.array([4, 1, 3, 0, 2])
    tls = np.vstack([transform_points(xyz[order], _transform()), [100, 100, 0]])
    result = match_trees(xyz, tls, MatchConfig(neighbors=5))
    assert len(result.pairs) == 5
    assert result.selected_count == 10  # All triples among the five shared bases.
    assert result.candidate_count >= result.selected_count
    source, target = result.pairs.T
    np.testing.assert_array_equal(order[target], source)
    np.testing.assert_allclose(result.matrix, _transform(), atol=1e-10)
    assert result.rmse < 1e-10


def test_noisy_three_tree_fit_orders_by_correspondence_not_neighbor_rank():
    dls = np.array([[0, 0, 0], [3, 0, 0.1], [0, 3.01, 0.2]])
    tls = dls.copy()
    tls[1, 0] += 0.02  # The origin's two neighbors switch ranks.
    tls[2, 2] -= 0.01
    result = match_trees(dls, tls)
    np.testing.assert_array_equal(result.pairs.T, [[0, 1, 2], [0, 1, 2]])
    distances = np.linalg.norm(transform_points(dls, result.matrix) - tls, axis=1)
    assert result.rmse == pytest.approx(np.sqrt(np.mean(distances**2)))
    assert 0 < result.rmse < 0.02


def test_rejects_mirrored_triangle_and_unrelated_layouts():
    xyz = np.array([[0, 0, 0], [2, 0, 0], [4, 7, 0]])
    for other in [xyz * [-1, 1, 1], xyz * 2]:
        with pytest.raises(ValueError, match="No matching tree triangles"):
            match_trees(xyz, other, MatchConfig(distance_threshold=0.01))


def test_milp_selects_complete_patterns_over_an_isolated_perfect_match():
    triangles = np.array(
        [
            [[0, 0], [1, 1], [2, 2]],
            [[1, 1], [2, 2], [3, 3]],
            [[0, 1], [1, 0], [2, 4]],
        ]
    )
    # The first two may share compatible nodes but both conflict with the third.
    selected = _select(triangles, np.array([1.0, 1.0, 0.0]))
    np.testing.assert_array_equal(selected, triangles[:2])
    # For equal counts prefer lower discrepancy.
    selected = _select(triangles[[0, 2]], np.array([0.3, 0.01]))
    np.testing.assert_array_equal(selected, triangles[2:])


def test_conflicting_local_translations_require_whole_triangle_consensus():
    group_a = np.array([[0, 0, 0], [2, 0, 0], [1, 3, 0]])
    group_b = np.array([[10, 0, 0], [10, 1, 0], [13, 3, 0]])
    group_c = np.array([[20, 0, 0], [24, 0, 0], [23, 4, 0]])
    xyz = np.vstack([group_a, group_b, group_c])
    other = xyz.copy()
    other[:3, 1] += 4
    config = MatchConfig(neighbors=2, distance_threshold=0.05)
    with pytest.warns(UserWarning, match="Discarded"):
        result = match_trees(xyz, other, config)
    np.testing.assert_array_equal(result.pairs[:, 0], np.arange(3, 9))
    np.testing.assert_allclose(result.matrix, np.eye(4), atol=1e-10)
    assert result.selected_count == 2
    with pytest.raises(ValueError, match="consistent pose"):
        match_trees(xyz[:6], other[:6], config)


@pytest.mark.parametrize(
    ("points", "error"),
    [
        ([[0, 0, 0], [1, 1, 1]], "at least three"),
        ([[0, 0, 0], [1, 1, 1], [2, 2, 3]], "non-collinear"),
        ([[0, 0, 0], [1, 1, 1], [1, 1, 3]], "Duplicate"),
    ],
)
def test_invalid_layouts(points, error):
    with pytest.raises(ValueError, match=error):
        match_trees(points, points)


@pytest.mark.parametrize(
    "bad",
    [
        {"neighbors": 1},
        {"neighbors": 3.5},
        {"angle_threshold_deg": 181},
        {"angle_threshold_deg": np.inf},
        {"angle_threshold_deg": True},
        {"distance_threshold": -1},
        {"distance_threshold": np.nan},
    ],
)
def test_invalid_thresholds(bad):
    with pytest.raises(ValueError):
        MatchConfig(**bad)


def test_symmetric_layout_warns_even_when_the_residual_is_small():
    equilateral = [[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(0.75), 0]]
    with pytest.warns(UserWarning, match="Ambiguous triangle"):
        match = match_trees(equilateral, equilateral)
    assert match.candidate_count == 3
    assert match.selected_count == 1
    assert match.rmse < 1e-10
