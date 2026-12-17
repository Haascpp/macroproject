import pytest

from checks.refinement import refine
from encounters import Episode


def test_single_sample():
    event = Episode(1, 5, 10, 10, 10, 4)
    result = refine(event, 1, 12, lambda t: 9 + 64*(t-10.2)**2)
    assert result["entry_s"] == pytest.approx(9.7)
    assert result["closest_s"] == pytest.approx(10.2)
    assert result["exit_s"] == pytest.approx(10.7)
    assert result["min_km"] == pytest.approx(3)


@pytest.mark.parametrize("end", [True, False])
def test_clipped(end):
    t = 2.4 if end else 0
    event = Episode(1, 1, t, t, t, 0, open_start=not end, open_end=end)
    result = refine(event, 1, 2.4, lambda s: 100*(s-t)**2)
    assert result["closest_s"] == t
    assert result["duration_s"] == pytest.approx(.1)


def test_tangent():
    result = refine(Episode(1, 1, 2, 2, 2, 1), 1, 4, lambda t: 1+(t-2)**2)
    assert result["duration_s"] == 0


def test_gap():
    with pytest.raises(ValueError, match="пропуском"):
        refine(Episode(1, 1, 2, 2, 2, 1, uncertain=True), 1, 4, lambda t: 1)
