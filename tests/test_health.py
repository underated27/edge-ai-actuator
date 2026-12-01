import numpy as np
import pytest

from config import load_config, validate_config
from ml.health import (assess_feature_matrix, assess_health,
                       calculate_health_score, classify_risk)
from processing.build_dataset import load_feature_dataset
from schema import FEATURE_COLUMNS, RISK_LEVELS, UNAVAILABLE_RISK


@pytest.fixture
def config():
    return load_config()


def test_health_formula_clipping_and_unavailable():
    fusion = np.array([-0.2, 0, 0.25, 0.6, 1, 1.2, np.nan])
    expected = [100, 100, 75, 40, 0, 0, np.nan]
    np.testing.assert_allclose(calculate_health_score(fusion), expected, equal_nan=True)


def test_risk_boundaries(config):
    health = [100, 70, 69.999, 40, 39.999, 0, np.nan]
    risk = classify_risk(health, config)
    assert risk.tolist() == ["LOW", "LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH", "UNAVAILABLE"]
    assert set(risk[:-1]) == set(RISK_LEVELS)
    assert risk[-1] == UNAVAILABLE_RISK


def test_configurable_thresholds(config):
    config["risk"].update(low_health_min=80, medium_health_min=50)
    result = assess_health([0.19, 0.2, 0.49, 0.5], config)
    np.testing.assert_allclose(result.health_score, [81, 80, 51, 50])
    assert result.risk.tolist() == ["LOW", "LOW", "MEDIUM", "MEDIUM"]
    np.testing.assert_array_equal(result.available, True)


def test_scalar_input_has_one_output(config):
    result = assess_health(0.3, config)
    assert result.health_score.shape == result.risk.shape == result.available.shape == (1,)
    assert result.health_score[0] == pytest.approx(70)
    assert result.risk[0] == "LOW"
    assert result.available[0]


def test_canonical_matrix_reads_only_fusion(config):
    rng = np.random.default_rng(42)
    features = rng.normal(size=(4, len(FEATURE_COLUMNS)))
    features[:, -1] = [0, 0.3, 0.6, np.nan]
    first = assess_feature_matrix(features, config)
    features[:, :-1] = np.nan
    second = assess_feature_matrix(features, config)
    np.testing.assert_allclose(first.health_score, second.health_score, equal_nan=True)
    np.testing.assert_array_equal(first.risk, second.risk)
    assert first.risk.tolist() == ["LOW", "LOW", "MEDIUM", "UNAVAILABLE"]


def test_one_feature_row(config):
    row = np.zeros(len(FEATURE_COLUMNS))
    row[-1] = 0.75
    result = assess_feature_matrix(row, config)
    assert result.health_score.tolist() == [25]
    assert result.risk.tolist() == ["HIGH"]


@pytest.mark.parametrize("value", [[], [[0.5]], [True], [1j], ["0.5"], [np.inf], [-np.inf]])
def test_invalid_fusion_inputs(value):
    with pytest.raises(ValueError):
        calculate_health_score(value)


@pytest.mark.parametrize("value", [[], [[50]], [True], [1j], ["50"], [np.inf], [-1], [101]])
def test_invalid_health_inputs(config, value):
    with pytest.raises(ValueError):
        classify_risk(value, config)


@pytest.mark.parametrize("value", [np.zeros(10), np.zeros(12), np.zeros((1, 1, 11)),
                                  np.array(["0"] * 11), np.array([True] * 11)])
def test_invalid_feature_matrix(config, value):
    with pytest.raises(ValueError):
        assess_feature_matrix(value, config)


@pytest.mark.parametrize("low,medium", [(70, 70), (40, 50), (101, 40), (70, -1)])
def test_invalid_risk_thresholds(config, low, medium):
    config["risk"].update(low_health_min=low, medium_health_min=medium)
    with pytest.raises(ValueError):
        validate_config(config)


def test_default_processed_dataset_health_is_finite_and_independent_of_labels(config):
    dataset = load_feature_dataset("data/processed/default")
    assessment = assess_feature_matrix(dataset.X, config)
    assert assessment.available.all()
    assert ((assessment.health_score >= 0) & (assessment.health_score <= 100)).all()
    assert set(assessment.risk).issubset(set(RISK_LEVELS))
    np.testing.assert_allclose(
        assessment.health_score,
        np.clip(100 * (1 - dataset.X[:, FEATURE_COLUMNS.index("fusion_score")]), 0, 100),
    )
    shuffled = dataset.X.copy()
    shuffled[:, :-1] = shuffled[::-1, :-1]
    np.testing.assert_array_equal(assessment.health_score,
                                  assess_feature_matrix(shuffled, config).health_score)
