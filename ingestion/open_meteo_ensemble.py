"""
Connecteur des prévisions d'ensemble Open-Meteo (modèle ECMWF IFS, environ 50 membres).
Récupère les variables horaires de chaque membre, les agrège par jour,
puis calcule l'ET0 FAO-56 de chaque membre.

⚠️ Non testé contre l'API réelle (réseau bloqué dans l'environnement de génération).
   Vérifie les noms de colonnes à la première exécution : print(list(js["hourly"]))

Usage :
    python -m ingestion.open_meteo_ensemble
"""
import numpy as np
import pandas as pd
import requests

from engine.et0 import et0_daily, extraterrestrial_radiation, sat_vapour_pressure, wind_10m_to_2m

LAT, LON, ELEV = 33.8935, -5.5473, 550.0
URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "shortwave_radiation", "precipitation"]


def fetch(days: int = 15, model: str = "ecmwf_ifs025") -> dict:
    params = {"latitude": LAT, "longitude": LON, "hourly": ",".join(VARS),
              "models": model, "forecast_days": days, "timezone": "GMT"}
    r = requests.get(URL, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def members_frame(js: dict) -> pd.DataFrame:
    """Format long : time, member, une colonne par variable."""
    h = js["hourly"]
    time = pd.to_datetime(h["time"])
    frames = []
    member_ids = sorted({k.split("_member")[1] for k in h if "_member" in k})
    for m in ["00"] + member_ids:                       # "00" = membre de contrôle (sans suffixe)
        cols = {v: h[v if m == "00" else f"{v}_member{m}"] for v in VARS
                if (v if m == "00" else f"{v}_member{m}") in h}
        if len(cols) == len(VARS):
            frames.append(pd.DataFrame({"time": time, "member": int(m), **cols}))
    return pd.concat(frames, ignore_index=True)


def daily_et0_rain(long: pd.DataFrame):
    """Retourne deux tableaux (n_membres, n_jours) : ET0 et pluie journalières."""
    df = long.copy()
    df["date"] = df["time"].dt.floor("D")
    df["ea"] = df["relative_humidity_2m"] / 100 * sat_vapour_pressure(df["temperature_2m"])
    g = df.groupby(["member", "date"])
    d = pd.DataFrame({
        "tmax": g["temperature_2m"].max(),
        "tmin": g["temperature_2m"].min(),
        "ea": g["ea"].mean(),
        "u2": wind_10m_to_2m(g["wind_speed_10m"].mean() / 3.6),
        "rs": g["shortwave_radiation"].sum() * 3600 / 1e6,
        "rain": g["precipitation"].sum(),
        "n": g["temperature_2m"].count(),
    }).reset_index()
    d = d[d["n"] == 24]                                  # jours complets seulement
    d["ra"] = extraterrestrial_radiation(LAT, d["date"].dt.day_of_year)
    d["et0"] = et0_daily(d.tmax, d.tmin, d.ea, d.u2, d.rs, d.ra, ELEV)
    et0 = d.pivot(index="member", columns="date", values="et0").dropna(axis=1)
    rain = d.pivot(index="member", columns="date", values="rain")[et0.columns]
    return et0.to_numpy(), rain.to_numpy(), list(et0.columns)


if __name__ == "__main__":
    js = fetch()
    et0, rain, dates = daily_et0_rain(members_frame(js))
    print(f"{et0.shape[0]} membres × {et0.shape[1]} jours, du {dates[0]:%d/%m} au {dates[-1]:%d/%m}")
    print("ET0 moyenne par jour (mm) :", np.round(et0.mean(axis=0), 1))
    print("Pluie moyenne par jour (mm) :", np.round(rain.mean(axis=0), 1))
    print("Probabilité de pluie > 1 mm :", np.round((rain > 1).mean(axis=0), 2))
