import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from citrus import config, data, features  # noqa: E402


def test_campaign_runs_october_to_september():
    dates = pd.to_datetime(pd.Series(["2024-09-30", "2024-10-01", "2025-05-01"]))
    assert data.campaign_of(dates).tolist() == ["23/24", "24/25", "24/25"]


def test_campaign_start_year():
    assert data.campaign_start_year(pd.Series(["20/21", "24/25"])).tolist() == [2020, 2024]


def _toy_history():
    rows = []
    for c, tonnage in [("21/22", 100.0), ("22/23", 200.0), ("23/24", 300.0)]:
        rows.append({"site": "S", "parcel": "1", "variety": "V", "campaign": c,
                     "date": pd.Timestamp(f"20{c[3:]}-01-01"), config.TARGET: tonnage})
    train = pd.DataFrame(rows)
    parcels = pd.DataFrame({"site": "S", "parcel": "1", "variety": "V",
                            "campaign": ["21/22", "22/23", "23/24"], "surface": 1.0})
    return train, parcels


def test_history_never_uses_the_current_or_future_campaign():
    train, parcels = _toy_history()
    rows = train.assign(month=train["date"].dt.month)
    h = features.history_features(rows, train, parcels).set_index("campaign")
    assert pd.isna(h.loc["21/22", "prev_total"])
    assert h.loc["22/23", "prev_total"] == 100.0
    assert h.loc["23/24", "hist_mean_total"] == pytest.approx(150.0)  # mean of 21/22 and 22/23 only


@pytest.mark.skipif(not (config.DATA_DIR / "train.csv").exists(), reason="competition data not downloaded")
def test_irrigation_files_are_deduplicated():
    irr = data.load_irrigation()
    assert not irr.duplicated(subset=config.KEY + ["date", "water_m3"]).any()
