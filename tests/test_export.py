import sys
from datetime import timedelta
from zipfile import ZipFile

import pandas as pd
import pytest

import config as cfg
import export
from checks import final
from integrator import Trajectory
from orbital import initial_state


def test_checkpoint_survives_invalid_data(tmp_path):
    path = tmp_path / "batch.json"
    export.write_checkpoint(path, [1])
    with pytest.raises(ValueError):
        export.write_checkpoint(path, [float("nan")])
    assert path.read_text() == "[1]"


def test_final_command(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "root", tmp_path)
    monkeypatch.setattr(sys, "argv", ["checks.final"])
    monkeypatch.setattr(final, "load_catalog", lambda: pd.DataFrame({"NORAD_CAT_ID": [42]}))
    monkeypatch.setattr(final, "final_mean_axis_km",
                        lambda track: cfg.EARTH_RADIUS_KM + cfg.TARGET_ALTITUDE_KM)
    start = cfg.START_UTC
    track = Trajectory([0, 10], [initial_state(), initial_state()])
    track.save(tmp_path / "trajectory.npz")
    for folder in ["sgp4", "figures", "optimized/b", "refined/b", "convergence/a_b", "final"]:
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "final/counts_old.csv").touch()
    (tmp_path / "sgp4/errors.csv").touch()
    export.write_json(tmp_path / "figures/validation.json", dict(
        duration_difference_s=0, max_position_difference_m=0, work_relative_residual=0))
    stats = pd.DataFrame([dict(NORAD_CAT_ID=42, episodes=1, samples=2, missing=0)])
    events = pd.DataFrame([dict(norad=42, first_s=1, last_s=2, closest_s=1.5)])
    export.write_results(tmp_path / "optimized/b", stats, events, track, 10, 25, 1)
    assert "step_s" not in stats and "closest_utc" not in events
    instant = (start + timedelta(seconds=1.5)).isoformat()
    export.write_table(tmp_path / "refined/b/refined_25km.csv", pd.DataFrame([dict(
        norad=42, episode=1, entry_s=1, closest_s=1.5, exit_s=2, min_km=5,
        duration_s=1, entry_utc=start.isoformat(), closest_utc=instant,
        exit_utc=(start + timedelta(seconds=2)).isoformat())]))
    summary = pd.DataFrame([dict(threshold_km=25, fine_step_s=1, fine_samples=2,
        fine_episodes=1, fine_exposure_s=2, base_step_s=2, base_episodes=1,
        new=0, lost=0, same_order=True, max_shift_s=0)])
    export.write_table(tmp_path / "convergence/a_b/summary.csv", summary)
    final.main()
    archive = tmp_path / "final/starlink-final.zip"
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.read("starlink.pdf").startswith(b"%PDF")
        assert "counts_old.csv" not in z.namelist()
        assert instant in z.read("times_25km.csv").decode("utf-8-sig")
    previous = archive.read_bytes()
    (tmp_path / "sgp4/errors.csv").unlink()
    with pytest.raises(FileNotFoundError):
        final.main()
    assert archive.read_bytes() == previous
