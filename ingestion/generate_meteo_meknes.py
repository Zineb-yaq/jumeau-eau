"""
Générateur de données météo journalières synthétiques pour Meknès (plaine du Saïss).
Période : 2015-01-01 -> 2024-12-31 (10 ans, 3 653 jours).

Les colonnes reprennent les noms de l'API Open-Meteo (archive) pour permettre
un remplacement direct par les vraies données (voir fetch_open_meteo.py).

Calibration (normales mensuelles, sources publiques type climate-data / weather2travel) :
- Tmax janvier ~16 °C, juillet ~34 °C ; Tmin janvier ~5 °C, juillet ~18 °C
- Cumul annuel ~570 mm, saison humide octobre-avril, été quasi sec
ET0 calculée par Penman-Monteith FAO-56 à partir des variables générées.
Humidité du sol simulée par un modèle à réservoir simple (2 couches).
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
LAT, LON, ELEV = 33.8935, -5.5473, 550.0
START, END = "2015-01-01", "2024-12-31"
OUT = Path(__file__).parent

# Normales mensuelles (index 0 = janvier)
TMAX = np.array([16.0, 17.5, 20.0, 22.0, 26.0, 30.5, 34.0, 34.0, 30.0, 25.5, 20.0, 17.0])
TMIN = np.array([5.0, 5.8, 7.5, 9.0, 11.5, 15.0, 18.0, 18.5, 16.5, 13.0, 9.0, 6.5])
PRCP = np.array([77, 81, 72, 71, 38, 13, 3, 3, 12, 45, 79, 83], dtype=float)   # mm/mois
WETD = np.array([8, 8, 9, 8, 5, 2, 0.5, 0.7, 2, 5, 7, 8])                       # jours >= 1 mm
RH = np.array([76, 74, 70, 67, 61, 53, 46, 47, 54, 63, 71, 76], dtype=float)    # %
WIND = np.array([13, 14, 15, 15, 15, 16, 17, 16, 14, 13, 13, 13], dtype=float)  # km/h, max 10 m


def interp_daily(monthly, doy):
    """Interpolation périodique des normales mensuelles au jour près."""
    mid = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    x = np.concatenate([mid - 365, mid, mid + 365])
    y = np.tile(monthly, 3)
    return np.interp(doy, x, y)


def extraterrestrial_radiation(doy, lat_deg):
    """Ra en MJ/m²/jour (FAO-56 éq. 21)."""
    phi = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(phi) * np.tan(delta))
    return 24 * 60 / np.pi * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    ), ws


def et0_penman_monteith(tmax, tmin, rh_mean, u2, rs, ra, elev):
    """ET0 FAO-56 Penman-Monteith journalière (mm/jour)."""
    tmean = (tmax + tmin) / 2
    p = 101.3 * ((293 - 0.0065 * elev) / 293) ** 5.26
    gamma = 0.000665 * p
    es_f = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))
    es = (es_f(tmax) + es_f(tmin)) / 2
    ea = rh_mean / 100 * es
    delta = 4098 * es_f(tmean) / (tmean + 237.3) ** 2
    rso = (0.75 + 2e-5 * elev) * ra
    rns = 0.77 * rs
    sigma = 4.903e-9
    rnl = sigma * (((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2) \
        * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * np.clip(rs / rso, 0.25, 1.0) - 0.35)
    rn = rns - rnl
    num = 0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * (es - ea)
    den = delta + gamma * (1 + 0.34 * u2)
    return np.maximum(num / den, 0.0)


def main():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START, END, freq="D")
    n = len(dates)
    doy = dates.dayofyear.values
    month = dates.month.values - 1
    days_in_month = dates.days_in_month.values

    # ---------- Précipitations : chaîne de Markov + loi gamma ----------
    years = dates.year.unique()
    # Variabilité interannuelle (années sèches / humides), facteur lognormal
    year_factor = dict(zip(years, rng.lognormal(mean=-0.02, sigma=0.28, size=len(years))))
    yf = np.array([year_factor[y] for y in dates.year])

    p_wet = np.clip(WETD[month] / days_in_month, 0.005, 0.6)
    p_ww = np.clip(p_wet + 0.25, 0, 0.85)               # persistance des épisodes pluvieux
    p_dw = np.clip(p_wet * (1 - p_ww) / (1 - p_wet), 0.002, 0.6)
    wet = np.zeros(n, dtype=bool)
    for i in range(1, n):
        p = p_ww[i] if wet[i - 1] else p_dw[i]
        wet[i] = rng.random() < p * min(yf[i], 1.6) ** 0.5
    mean_amount = PRCP[month] / np.maximum(WETD[month], 0.5)
    shape = 0.75
    precip = np.where(wet, rng.gamma(shape, mean_amount * yf ** 0.5 / shape), 0.0)
    precip = np.round(precip, 1)
    precip[precip < 0.1] = 0.0

    # ---------- Températures : cycle saisonnier + anomalies AR(1) ----------
    tmax_n = interp_daily(TMAX, doy)
    tmin_n = interp_daily(TMIN, doy)
    a_max = np.zeros(n)
    a_min = np.zeros(n)
    for i in range(1, n):
        a_max[i] = 0.7 * a_max[i - 1] + rng.normal(0, 1.9)
        a_min[i] = 0.6 * a_min[i - 1] + 0.3 * a_max[i] * 0.5 + rng.normal(0, 1.3)
    trend = 0.04 * (dates.year.values - 2015)          # léger réchauffement (°C/an)
    rain_cool = np.where(precip > 0, -2.5 - 0.05 * np.minimum(precip, 40), 0.0)
    tmax = tmax_n + a_max + trend + rain_cool
    tmin = tmin_n + a_min + trend + np.where(precip > 0, 1.0, 0.0)
    # Épisodes de chergui (vent chaud) en été
    chergui = (month >= 5) & (month <= 8) & (rng.random(n) < 0.03)
    tmax = tmax + np.where(chergui, rng.uniform(4, 8, n), 0.0)
    tmin = np.minimum(tmin, tmax - 3.0)
    tmean = (tmax + tmin) / 2

    # ---------- Humidité, vent, rayonnement ----------
    rh = interp_daily(RH, doy) + np.where(precip > 0, 12, 0) - np.where(chergui, 20, 0) \
        + rng.normal(0, 6, n)
    rh = np.clip(rh, 15, 99)
    wind_max = np.clip(interp_daily(WIND, doy) * rng.lognormal(0, 0.3, n)
                       + np.where(precip > 5, 6, 0), 3, 70)
    ra, ws = extraterrestrial_radiation(doy, LAT)
    n_max = 24 / np.pi * ws
    sun_frac = np.clip(np.where(precip > 0, rng.uniform(0.1, 0.55, n),
                                rng.beta(6, 1.6, n)), 0.0, 1.0)
    rs = (0.25 + 0.50 * sun_frac) * ra                     # Angström
    sunshine_h = sun_frac * n_max

    # ---------- ET0 FAO-56 ----------
    u2 = (wind_max * 0.45) / 3.6 * 4.87 / np.log(67.8 * 10 - 5.42)   # vent moyen 2 m (m/s)
    et0 = et0_penman_monteith(tmax, tmin, rh, u2, rs, ra, ELEV)

    # ---------- Humidité du sol (réservoir 2 couches, m³/m³) ----------
    wp, fc = 0.12, 0.34                                    # sol argilo-limoneux du Saïss
    sm1 = np.empty(n); sm2 = np.empty(n)
    s1, s2 = 0.25, 0.27
    for i in range(n):
        inf1 = precip[i] / 70.0                            # 70 mm = épaisseur 0-7 cm équivalente
        s1 = s1 + inf1 - et0[i] * 0.6 * (s1 - wp) / (fc - wp) / 70.0
        drain = max(s1 - fc, 0) * 0.5
        s1 = np.clip(s1 - drain, wp * 0.7, 0.45)
        s2 = s2 + drain * 70 / 210 - et0[i] * 0.25 * (s2 - wp) / (fc - wp) / 210.0
        s2 = np.clip(s2, wp * 0.8, 0.42)
        sm1[i], sm2[i] = s1, s2

    df = pd.DataFrame({
        "date": dates.date,
        "temperature_2m_max": tmax.round(1),
        "temperature_2m_min": tmin.round(1),
        "temperature_2m_mean": tmean.round(1),
        "precipitation_sum": precip,
        "rain_sum": precip,                                # pas de neige à Meknès
        "precipitation_hours": np.where(precip > 0, np.clip(np.round(precip / 1.8 + rng.uniform(1, 4, n)), 1, 24), 0).astype(int),
        "relative_humidity_2m_mean": rh.round(0).astype(int),
        "wind_speed_10m_max": wind_max.round(1),
        "shortwave_radiation_sum": rs.round(2),
        "sunshine_duration_h": sunshine_h.round(1),
        "et0_fao_evapotranspiration": et0.round(2),
        "soil_moisture_0_to_7cm_mean": sm1.round(3),
        "soil_moisture_7_to_28cm_mean": sm2.round(3),
    })
    df.insert(0, "station_id", 1)
    df["data_source"] = "synthetic_v1"
    return df


def write_outputs(df):
    df.to_csv(OUT / "meteo_meknes_2015_2024.csv", index=False)

    schema = (OUT / "schema.sql").read_text()
    db = OUT / "meteo_meknes.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.executescript(schema.replace("SERIAL", "INTEGER"))
    con.execute("INSERT INTO station (station_id, name, latitude, longitude, elevation_m, timezone) "
                "VALUES (1, 'Meknès - Plaine du Saïss', ?, ?, ?, 'Africa/Casablanca')", (LAT, LON, ELEV))
    df.assign(date=df["date"].astype(str)).to_sql("weather_daily", con, if_exists="append", index=False)
    con.commit()
    con.close()


if __name__ == "__main__":
    data = main()
    write_outputs(data)
    print(data.describe().T[["mean", "min", "max"]].round(2))
