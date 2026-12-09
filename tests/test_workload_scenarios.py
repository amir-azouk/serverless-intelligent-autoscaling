
import pytest

from workload.scenarios import get_request_rate


def test_constant_traffic():
    assert get_request_rate("constant", 0, 30, 5, 30) == 5
    assert get_request_rate("constant", 15, 30, 5, 30) == 5


def test_spike_traffic():
    assert get_request_rate("spike", 0, 30, 5, 30) == 5
    assert get_request_rate("spike", 12, 30, 5, 30) == 30
    assert get_request_rate("spike", 20, 30, 5, 30) == 5


def test_gradual_growth():
    assert get_request_rate("gradual_growth", 0, 30, 5, 30) == 5
    assert get_request_rate("gradual_growth", 30, 30, 5, 30) == 30


def test_bursty_traffic():
    assert get_request_rate("bursty", 0, 30, 5, 30) == 5
    assert get_request_rate("bursty", 5, 30, 5, 30) == 30
    assert get_request_rate("bursty", 10, 30, 5, 30) == 5


def test_sudden_drop():
    assert get_request_rate("sudden_drop", 0, 30, 5, 30) == 30
    assert get_request_rate("sudden_drop", 15, 30, 5, 30) == 5


def test_invalid_rate_configuration():
    with pytest.raises(ValueError):
        get_request_rate("constant", 0, 30, 10, 5)


def test_invalid_scenario():
    with pytest.raises(ValueError):
        get_request_rate("unknown", 0, 30, 5, 30)
