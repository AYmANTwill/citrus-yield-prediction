"""Feature construction.

Rules that keep validation honest:
- a row of campaign C only sees target history from campaigns strictly before C;
- inputs and weather are taken from the fruit's growth window (March-September before the
  harvest campaign), which is fully observed before the harvest starts;
- nothing is tuned on the public leaderboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import campaign_start_year


def input_features(irr: pd.DataFrame, npk: pd.DataFrame) -> pd.DataFrame:
    """Water and N-P-K applied to each plot during the growth window of each harvest campaign."""
    def window(df, cols):
        d = df[df["date"].dt.month.isin(config.GROWTH_MONTHS)].copy()
        y = d["date"].dt.year
        d["campaign"] = (y % 100).map("{:02d}".format) + "/" + ((y + 1) % 100).map("{:02d}".format)
        return d.groupby(config.KEY + ["campaign"], as_index=False)[cols].sum()

    water = window(irr, ["water_m3"]).rename(columns={"water_m3": "water_growth_m3"})
    nutr = window(npk, ["N", "P", "K"]).rename(columns={"N": "n_growth", "P": "p_growth", "K": "k_growth"})
    # Outer join: a missing window stays missing (NaN), it is not the same as zero input.
    return water.merge(nutr, on=config.KEY + ["campaign"], how="outer")


def weather_features(daily: pd.DataFrame, rain: pd.DataFrame, station_of_site: dict) -> pd.DataFrame:
    """Growth-window weather per station, then attached to sites."""
    d = daily[daily["date"].dt.month.isin(config.GROWTH_MONTHS)].copy()
    y = d["date"].dt.year
    d["campaign"] = (y % 100).map("{:02d}".format) + "/" + ((y + 1) % 100).map("{:02d}".format)
    # State variables are averaged, flux variables summed.
    w = d.groupby(["station", "campaign"], as_index=False).agg(
        t_mean_growth=("t_mean", "mean"), t_max_growth=("t_max", "mean"),
        t_min_growth=("t_min", "mean"), rh_growth=("rh_mean", "mean"), et0_growth=("et0", "sum"),
        hot_days_growth=("t_max", lambda s: int((s > 35).sum())),
    )
    flower = daily[daily["date"].dt.month.isin([3, 4])].copy()
    y = flower["date"].dt.year
    flower["campaign"] = (y % 100).map("{:02d}".format) + "/" + ((y + 1) % 100).map("{:02d}".format)
    w = w.merge(
        flower.groupby(["station", "campaign"], as_index=False).agg(t_max_flowering=("t_max", "mean")),
        on=["station", "campaign"], how="left",
    )
    r = rain[rain["month"].isin(config.GROWTH_MONTHS)].copy()
    r["campaign"] = (r["year"] % 100).map("{:02d}".format) + "/" + ((r["year"] + 1) % 100).map("{:02d}".format)
    r = r.groupby(["station", "campaign"], as_index=False)["rain_mm"].sum().rename(columns={"rain_mm": "rain_growth_mm"})
    w = w.merge(r, on=["station", "campaign"], how="outer")
    sites = pd.DataFrame({"site": list(station_of_site), "station": list(station_of_site.values())})
    return sites.merge(w, on="station", how="left").drop(columns="station")


def history_features(rows: pd.DataFrame, train: pd.DataFrame, parcels: pd.DataFrame) -> pd.DataFrame:
    """Past production of the same plot, strictly from earlier campaigns."""
    hist = train.copy()
    hist["month"] = hist["date"].dt.month
    hist["c_year"] = campaign_start_year(hist["campaign"])
    tot = hist.groupby(config.KEY + ["campaign", "c_year"], as_index=False)[config.TARGET].sum()
    tot = tot.merge(parcels[config.KEY + ["campaign", "surface"]], on=config.KEY + ["campaign"], how="left")
    tot["yield_ha"] = tot[config.TARGET] / tot["surface"]
    by_month = hist.groupby(config.KEY + ["c_year", "month"], as_index=False)[config.TARGET].sum()
    var_month = hist.groupby(["variety", "c_year", "month"], as_index=False)[config.TARGET].sum()
    var_tot = hist.groupby(["variety", "c_year"], as_index=False)[config.TARGET].sum()

    out = rows[config.KEY + ["campaign", "month"]].copy()
    out["c_year"] = campaign_start_year(out["campaign"])
    feats = []
    for (c_year,), grp in out.groupby(["c_year"]):
        past_tot = tot[tot["c_year"] < c_year]
        last = past_tot[past_tot["c_year"] == c_year - 1]
        g = grp.copy()
        g = g.merge(last[config.KEY + [config.TARGET, "yield_ha"]].rename(
            columns={config.TARGET: "prev_total", "yield_ha": "prev_yield_ha"}), on=config.KEY, how="left")
        agg = past_tot.groupby(config.KEY).agg(
            hist_mean_yield_ha=("yield_ha", "mean"), hist_max_yield_ha=("yield_ha", "max"),
            hist_mean_total=(config.TARGET, "mean"), n_past_campaigns=("c_year", "nunique"),
        ).reset_index()
        g = g.merge(agg, on=config.KEY, how="left")
        pm = by_month[by_month["c_year"] < c_year]
        share = pm.groupby(config.KEY + ["month"])[config.TARGET].sum() / pm.groupby(config.KEY)[config.TARGET].sum()
        g = g.merge(share.rename("hist_month_share").reset_index(), on=config.KEY + ["month"], how="left")
        prev_m = pm[pm["c_year"] == c_year - 1][config.KEY + ["month", config.TARGET]].rename(columns={config.TARGET: "prev_month_tonnage"})
        g = g.merge(prev_m, on=config.KEY + ["month"], how="left")
        vm = var_month[var_month["c_year"] < c_year].groupby(["variety", "month"])[config.TARGET].sum()
        vt = var_tot[var_tot["c_year"] < c_year].groupby("variety")[config.TARGET].sum()
        vshare = (vm / vt.reindex(vm.index.get_level_values(0)).values).rename("variety_month_share").reset_index()
        g = g.merge(vshare, on=["variety", "month"], how="left")
        feats.append(g)
    res = pd.concat(feats).drop(columns=["c_year"])
    res["n_past_campaigns"] = res["n_past_campaigns"].fillna(0)
    return res


def build(rows: pd.DataFrame, train: pd.DataFrame, parcels: pd.DataFrame, inputs: pd.DataFrame,
          weather: pd.DataFrame) -> pd.DataFrame:
    """Assemble the model matrix for any set of rows (train or test)."""
    df = rows.copy()
    df["month"] = df["date"].dt.month
    df["campaign_month"] = (df["month"] - 10) % 12 + 1  # October = 1 ... September = 12
    df = df.merge(parcels, on=config.KEY + ["campaign"], how="left", suffixes=("", "_p"))
    df["age"] = (campaign_start_year(df["campaign"]) - df["plant_year"]).clip(0, 60)

    # The test file tells which months each plot is harvested in: that calendar is known in
    # advance and is a legitimate feature (number and position of harvest months).
    grp = df.groupby(config.KEY + ["campaign"])
    df["n_harvest_months"] = grp["month"].transform("size")
    df["harvest_rank"] = grp["campaign_month"].rank(method="first")
    df["harvest_position"] = (df["harvest_rank"] - 1) / (df["n_harvest_months"] - 1).replace(0, np.nan)

    df = df.merge(inputs, on=config.KEY + ["campaign"], how="left")
    for col in ["water_growth_m3", "n_growth", "p_growth", "k_growth"]:
        df[col.replace("_m3", "") + "_per_ha"] = df[col] / df["surface"]
    df = df.merge(weather, on=["site", "campaign"], how="left")

    hist = history_features(df, train, parcels)
    df = df.merge(hist, on=config.KEY + ["campaign", "month"], how="left")
    df["prev_total_per_month"] = df["prev_total"] / df["n_harvest_months"]
    df["expected_from_history"] = df["hist_mean_yield_ha"] * df["surface"] * df["hist_month_share"].fillna(
        df["variety_month_share"])
    return df


CATEGORICAL = ["region", "site", "variety", "rootstock"]
NUMERIC = [
    "month", "campaign_month", "surface", "surface_planted", "surface_uprooted", "uprooted", "age",
    "n_harvest_months", "harvest_rank", "harvest_position",
    "water_growth_per_ha", "n_growth_per_ha", "p_growth_per_ha", "k_growth_per_ha",
    "t_mean_growth", "t_max_growth", "t_min_growth", "rh_growth", "et0_growth", "hot_days_growth",
    "t_max_flowering", "rain_growth_mm",
    "prev_total", "prev_yield_ha", "hist_mean_yield_ha", "hist_max_yield_ha", "hist_mean_total",
    "n_past_campaigns", "hist_month_share", "prev_month_tonnage", "variety_month_share",
    "prev_total_per_month", "expected_from_history",
]
