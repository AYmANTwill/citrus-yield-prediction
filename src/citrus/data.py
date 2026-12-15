"""Loading and cleaning of the competition tables.

Every table is normalised to the same column names (site, parcel, variety, campaign, date)
so that joins are explicit and never rely on CodeTracabilite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def campaign_start_year(campaign: pd.Series) -> pd.Series:
    """'23/24' -> 2023."""
    return 2000 + campaign.astype(str).str.slice(0, 2).astype(int)


def campaign_of(date: pd.Series) -> pd.Series:
    """A campaign runs from October to September: 2024-11-01 -> '24/25'."""
    start = date.dt.year.where(date.dt.month >= 10, date.dt.year - 1)
    return (start % 100).map("{:02d}".format) + "/" + ((start + 1) % 100).map("{:02d}".format)


def _clean_parcel(s: pd.Series) -> pd.Series:
    # Some plot numbers carry trailing spaces or suffixes ('23010 - ER'): keep the number.
    return s.astype(str).str.strip().str.extract(r"(\d+)", expand=False).fillna(s.astype(str).str.strip())


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={
        "Libelle Site": "site", "Num Parcelle": "parcel", "Libelle Variete": "variety",
        "Campagne": "campaign", "Region": "region", "Code Traçabilité": "CodeTracabilite",
    })
    df["parcel"] = _clean_parcel(df["parcel"])
    df["site"] = df["site"].astype(str).str.strip()
    df["variety"] = df["variety"].astype(str).str.strip()
    if "Date" in df.columns:
        df["date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def load_production() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = _normalise(pd.read_csv(config.DATA_DIR / "train.csv"))
    test = _normalise(pd.read_csv(config.DATA_DIR / "test.csv"))
    return train, test


def load_parcels() -> pd.DataFrame:
    """One row per plot x variety x campaign, surfaces summed (never `first`)."""
    p = _normalise(pd.read_csv(config.DATA_DIR / "Parcellaire.csv"))
    # Organiser rule: an uprooted plot keeps its start-of-campaign surface.
    p["surface"] = np.where(p["Sup Fin Camp"] > 0, p["Sup Fin Camp"], p["Sup Debut Camp"])
    p["plant_year"] = pd.to_datetime(p["Date Plantation"], errors="coerce").dt.year
    p["uproot_date"] = pd.to_datetime(p["Date Arrachage"], errors="coerce")
    end = pd.to_datetime((campaign_start_year(p["campaign"]) + 1).astype(str) + "-09-30")
    p["uprooted_this_campaign"] = (p["uproot_date"] <= end) & (p["Sup Fin Camp"] == 0)
    agg = p.groupby(config.KEY + ["campaign"], as_index=False).agg(
        surface=("surface", "sum"),
        surface_planted=("Sup Plantee", "sum"),
        surface_uprooted=("Sup Arrachee", "sum"),
        plant_year=("plant_year", "min"),
        rootstock=("Porte Greffe", "first"),
        region=("region", "first"),
        uprooted=("uprooted_this_campaign", "max"),
    )
    return agg[agg["surface"] > 0]


def load_npk() -> pd.DataFrame:
    n = _normalise(pd.read_csv(config.DATA_DIR / "Apports N.P.K.csv"))
    n.loc[n["N"] < 0, "N"] = 0.0
    for parcel, day, col, value in config.NPK_FIXES:
        n.loc[(n["parcel"] == parcel) & (n["date"] == day), col] = value
    return n


def load_irrigation() -> pd.DataFrame:
    """The five irrigation files overlap (rolling two-year exports): concatenate, then dedupe."""
    frames = []
    for name in config.IRRIGATION_FILES:
        try:
            df = pd.read_csv(config.DATA_DIR / name)
        except UnicodeDecodeError:
            df = pd.read_csv(config.DATA_DIR / name, sep=None, engine="python", encoding="latin1")
        frames.append(_normalise(df))
    irr = pd.concat(frames, ignore_index=True)
    water = [c for c in irr.columns if "eau" in c.lower()][0]
    irr = irr.rename(columns={water: "water_m3"})
    irr = irr.drop_duplicates(subset=config.KEY + ["date", "water_m3"])
    for parcel, day, value in config.IRRIGATION_FIXES:
        irr.loc[(irr["parcel"] == parcel) & (irr["date"] == day), "water_m3"] = value
    return irr[["site", "parcel", "variety", "date", "water_m3"]]


def site_to_station() -> dict[str, str]:
    """Map anonymised sites to weather stations from the organisers' own sheet.

    The sheet 'Instruction_Données manqantes' lists the 26 domains in site order and names a
    substitute station when a domain has no weather data.
    """
    sheet = pd.read_excel(config.DATA_DIR / config.CLIMATE_FILE, sheet_name="Instruction_Données manqantes")
    stations = pd.read_excel(config.DATA_DIR / config.CLIMATE_FILE, sheet_name="BD_Climat")["nom_domaine"].unique()
    aliases = {"BAHJA 1": "EL BAHJA I", "JORF 1": "JORF I", "DAR ESALAM": "DAR ESSALAM", "KHOUALKA": "KHOUALKA"}
    mapping = {}
    for i, row in sheet.reset_index(drop=True).iterrows():
        domain = str(row["Domaines"]).strip()
        station = domain
        remark = str(row.get("Remarque", ""))
        if domain not in stations and remark not in ("nan", ""):
            target = remark.upper().split("DONNÉES")[-1].replace("DE DOMAINE", "").replace("DE ", "").strip()
            station = aliases.get(target, target)
        mapping[f"Site {i + 1}"] = station if station in stations else None
    mapping["Ferme 16"] = mapping.get("Site 16")
    return mapping


def load_climate() -> tuple[pd.DataFrame, pd.DataFrame]:
    xl = pd.ExcelFile(config.DATA_DIR / config.CLIMATE_FILE)
    daily = xl.parse("BD_Climat")
    daily["date"] = pd.to_datetime(daily["Date"])
    daily = daily.rename(columns={
        "nom_domaine": "station", "TemperatureMoy C°": "t_mean", "TemperatureMax C°": "t_max",
        "TemperatureMin C°": "t_min", "HumiditeRelativeMoy %": "rh_mean", "ET0(mm)": "et0",
    })
    rain = xl.parse(xl.sheet_names[2])
    rain_col = [c for c in rain.columns if "luvi" in c.lower()][0]
    rain = rain.rename(columns={"LibelleFerme": "station", "Campagne": "campaign", rain_col: "rain_mm"})
    # OrdreMois 1 = October ... 12 = September
    rain["month"] = ((rain["OrdreMois"] + 8) % 12) + 1
    rain["year"] = campaign_start_year(rain["campaign"]) + (rain["month"] < 10).astype(int)
    return daily[["station", "date", "t_mean", "t_max", "t_min", "rh_mean", "et0"]], rain[["station", "year", "month", "rain_mm"]]
