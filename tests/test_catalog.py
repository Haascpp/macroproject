import numpy as np
import pandas as pd
import pytest

import config as cfg
from catalog import estimated_height_km, load_catalog, summary


def sample():
    return pd.read_csv(cfg.CATALOG_PATH, dtype=str, nrows=2)


def test_current_catalog():
    df = load_catalog()
    stats = summary(df)
    assert stats["count"] == stats["unique_norad"] == 11147
    assert (stats["below"], stats["within"], stats["above"]) == (1498, 9590, 59)
    assert str(df.EPOCH.dt.tz) == "UTC"
    assert df.NORAD_CAT_ID.max() == 101383
    assert df.EPOCH.iloc[0].microsecond == 415008


@pytest.mark.parametrize("column,value", [
    ("OBJECT_NAME", " "), ("BSTAR", ""), ("EPOCH", "2026-02-30T00:00:00"),
    ("MEAN_MOTION", "0"), ("INCLINATION", "-1"), ("MEAN_ANOMALY", "360"),
    ("ECCENTRICITY", "1"), ("BSTAR", "inf"), ("NORAD_CAT_ID", "45.5"),
])
def test_bad_row(tmp_path, column, value):
    df = sample()
    df.loc[1, column] = value
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match=column + ".*3"):
        load_catalog(path)


def test_duplicate_and_missing_column(tmp_path):
    path = tmp_path / "invalid.csv"
    df = sample()
    df.loc[1, "NORAD_CAT_ID"] = df.loc[0, "NORAD_CAT_ID"]
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="повтор"):
        load_catalog(path)
    df.drop(columns="BSTAR").to_csv(path, index=False)
    with pytest.raises(ValueError, match="BSTAR"):
        load_catalog(path)


def test_circular_height():
    radius = cfg.EARTH_RADIUS_KM + 450
    period = 2 * np.pi * np.sqrt(radius**3 / cfg.MU_KM3_S2)
    assert estimated_height_km(86400 / period) == pytest.approx(450)
