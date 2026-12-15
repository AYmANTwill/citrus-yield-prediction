"""End-to-end pipeline: load, clean, build features, validate, train, predict."""

from __future__ import annotations

import pandas as pd

from . import config, data, features


def prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the feature matrices for train and test."""
    train, test = data.load_production()
    parcels = data.load_parcels()
    inputs = features.input_features(data.load_irrigation(), data.load_npk())
    daily, rain = data.load_climate()
    weather = features.weather_features(daily, rain, data.site_to_station())

    # Duplicate rows (same plot, variety and month) are summed: the target is per plot-month.
    train = (train.groupby(config.KEY + ["campaign", "date", "region"], as_index=False)[config.TARGET].sum())
    f_train = features.build(train, train, parcels, inputs, weather)
    f_test = features.build(test, train, parcels, inputs, weather)
    return f_train, f_test
