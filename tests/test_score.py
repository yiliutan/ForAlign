"""Regression tests for ForestAlign_corase.ipynb at ed07164, cell 63828f86."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from foralign import StemConfig, calculate_weighted_score
from foralign.config import read_config
from foralign.stems import _score_features


def candidates():
    # The three maxima belong to different labels. All three must be used.
    return {
        11: dict(normalized_count=0.25, linearity=0.8, vertical_alignment=0.45),
        5: dict(normalized_count=0.50, linearity=0.4, vertical_alignment=0.0),
        91: dict(normalized_count=0.25, linearity=0.6, vertical_alignment=0.9),
    }


def test_original_notebook_scores_and_mutation():
    clusters = candidates()
    rows = list(clusters.values())
    result = calculate_weighted_score(clusters)
    assert result is clusters
    assert list(result) == [11, 5, 91]
    assert all(out is old for out, old in zip(result.values(), rows, strict=True))
    assert_allclose([row["score"] for row in rows], [0.70, 0.30, 0.85])
    for key, row in candidates().items():
        assert result[key] == {**row, "score": result[key]["score"]}


def test_positional_weights_retain_order_and_scale():
    result = calculate_weighted_score(candidates(), 2.0, 3.0, 4.0)
    assert_allclose([row["score"] for row in result.values()], [5.5, 4.0, 7.0])


def test_all_zero_direction_and_separate_scan_maxima():
    first = candidates()
    second = deepcopy(first)
    for row in first.values():
        row["vertical_alignment"] = 0
    calculate_weighted_score(first)
    assert_allclose([row["score"] for row in first.values()], [0.45, 0.3, 0.35])
    calculate_weighted_score(second)
    assert_allclose(second[91]["score"], 0.85)


def test_example_config_uses_recovered_defaults():
    config = Path(__file__).resolve().parents[1] / "examples" / "plot.toml"
    _, settings = read_config(config, refine=False)
    assert StemConfig().weights == (0.1, 0.4, 0.5)
    for name in ("tls_config", "dls_config"):
        assert settings[name].weights == StemConfig().weights


@pytest.mark.parametrize("n", [1, 2, 19, 1000])
def test_vector_and_dictionary_match_historical_formula(n):
    rng = np.random.default_rng(42)
    features = rng.random((n, 3))
    features[:, 0] /= features[:, 0].sum()
    clusters = {
        i: dict(normalized_count=c, linearity=linearity, vertical_alignment=v)
        for i, (c, linearity, v) in enumerate(features)
    }
    maxima = features.max(axis=0)
    expected = [
        0.4 * (linearity / maxima[1]) + 0.1 * (c / maxima[0]) + 0.5 * (v / maxima[2])
        for c, linearity, v in features
    ]
    calculate_weighted_score(clusters)
    assert_array_equal([row["score"] for row in clusters.values()], expected)
    assert_array_equal(_score_features(features, StemConfig().weights), expected)


def test_empty_or_invalid_input():
    with pytest.raises(ValueError, match="cluster"):
        calculate_weighted_score({})
    bad = candidates()
    bad[11]["normalized_count"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        calculate_weighted_score(bad)
    assert all("score" not in row for row in bad.values())
    with pytest.raises(ValueError, match="finite"):
        calculate_weighted_score(candidates(), count_weight=np.inf)
