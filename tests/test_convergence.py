import pandas as pd

from checks.convergence import compare_events, ranking


def events(*rows):
    return pd.DataFrame([(n, a, b, a, 10., False) for n, a, b in rows],
                        columns="norad first_s last_s closest_s min_km uncertain".split())


def test_single_sample_and_new_pass_before_match():
    result = compare_events(events((2, 4, 4), (1, 4, 4)), events((1, 1, 1), (1, 3, 4)))
    assert result.status.tolist() == ["matched", "lost", "new"]
    assert result.shift_s.iloc[0] == 1
    assert result.norad.tolist() == [1, 2, 1]


def test_split_and_merge():
    one = events((1, 0, 4))
    two = events((1, 0, 1), (1, 3, 4))
    for result in (compare_events(one, two), compare_events(two, one)):
        assert result.status.tolist() == ["multiple", "multiple"]
        assert result.shift_s.isna().all()


def test_no_events():
    assert compare_events(events(), events()).empty
    assert compare_events(events(), events((1, 0, 0))).status.tolist() == ["new"]


def test_top_five_ties():
    stats = pd.DataFrame(dict(NORAD_CAT_ID=[6, 5, 4, 3, 2, 1], episodes=[2, 1, 1, 1, 1, 1]))
    assert ranking(stats).NORAD_CAT_ID.tolist() == [6, 1, 2, 3, 4]
