import numpy as np
import pytest

from ml.consensus import (
    calculate_weights,
    combine_predictions,
)


def test_lower_error_receives_higher_weight():
    weights = calculate_weights({
        "mlp": 2.0,
        "lstm": 1.0,
        "cnn": 4.0,
    })

    assert weights["lstm"] > weights["mlp"]
    assert weights["mlp"] > weights["cnn"]
    assert sum(weights.values()) == pytest.approx(1.0)


def test_zero_error_receives_all_weight():
    weights = calculate_weights({
        "mlp": 2.0,
        "lstm": 0.0,
        "cnn": 4.0,
    })

    assert weights["mlp"] == 0.0
    assert weights["lstm"] == 1.0
    assert weights["cnn"] == 0.0


def test_all_zero_errors_get_equal_weights():
    weights = calculate_weights({
        "mlp": 0.0,
        "lstm": 0.0,
        "cnn": 0.0,
    })

    for weight in weights.values():
        assert weight == pytest.approx(1 / 3)


def test_combine_single_predictions():
    predictions = {
        "mlp": 10.0,
        "lstm": 14.0,
        "cnn": 12.0,
    }

    weights = {
        "mlp": 0.2,
        "lstm": 0.5,
        "cnn": 0.3,
    }

    result = combine_predictions(predictions, weights)

    assert result == pytest.approx(12.6)


def test_combine_prediction_arrays():
    predictions = {
        "mlp": np.array([10.0, 20.0]),
        "lstm": np.array([12.0, 22.0]),
        "cnn": np.array([14.0, 24.0]),
    }

    weights = {
        "mlp": 0.25,
        "lstm": 0.5,
        "cnn": 0.25,
    }

    result = combine_predictions(predictions, weights)

    np.testing.assert_allclose(result, [12.0, 22.0])


@pytest.mark.parametrize("errors", [
    {"mlp": 1.0, "lstm": 2.0},
    {"mlp": -1.0, "lstm": 2.0, "cnn": 3.0},
    {"mlp": float("nan"), "lstm": 2.0, "cnn": 3.0},
    {"mlp": float("inf"), "lstm": 2.0, "cnn": 3.0},
])
def test_invalid_errors_are_rejected(errors):
    with pytest.raises(ValueError):
        calculate_weights(errors)


def test_weights_must_sum_to_one():
    predictions = {
        "mlp": 10.0,
        "lstm": 12.0,
        "cnn": 14.0,
    }

    weights = {
        "mlp": 0.5,
        "lstm": 0.5,
        "cnn": 0.5,
    }

    with pytest.raises(ValueError, match="sum to 1"):
        combine_predictions(predictions, weights)


def test_prediction_shapes_must_match():
    predictions = {
        "mlp": np.array([1.0, 2.0]),
        "lstm": np.array([1.0]),
        "cnn": np.array([1.0, 2.0]),
    }

    weights = {
        "mlp": 0.25,
        "lstm": 0.5,
        "cnn": 0.25,
    }

    with pytest.raises(ValueError, match="shapes"):
        combine_predictions(predictions, weights)