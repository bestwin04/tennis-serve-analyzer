import math
import pytest
from serve_analyzer.geometry import angle_deg, distance, moving_average


def test_right_angle():
    assert angle_deg((1, 0), (0, 0), (0, 1)) == pytest.approx(90)

def test_straight_line_is_180():
    assert angle_deg((-1, 0), (0, 0), (1, 0)) == pytest.approx(180)

def test_zero_angle():
    assert angle_deg((1, 0), (0, 0), (2, 0)) == pytest.approx(0, abs=1e-6)

def test_45_degrees():
    assert angle_deg((1, 0), (0, 0), (1, 1)) == pytest.approx(45)

def test_degenerate_raises():
    with pytest.raises(ValueError):
        angle_deg((0, 0), (0, 0), (1, 1))

def test_distance():
    assert distance((0, 0), (3, 4)) == 5

def test_moving_average_flat():
    assert moving_average([2, 2, 2, 2]) == [2, 2, 2, 2]

def test_moving_average_smooths_spike():
    out = moving_average([0, 0, 9, 0, 0], 3)
    assert out[2] == pytest.approx(3) and max(out) < 9

def test_moving_average_window_one_identity():
    assert moving_average([1, 5, 2], 1) == [1, 5, 2]

@pytest.mark.parametrize("w", [0, 2, -1])
def test_moving_average_bad_window(w):
    with pytest.raises(ValueError):
        moving_average([1, 2, 3], w)
