"""
Désagrégation horaire des données météo journalières de Meknès (2015-2024).
Horodatage en UTC (pas de trous ni de doublons liés à l'heure légale marocaine).
Midi solaire à Meknès ~12h22 UTC.

Méthodes :
- Température : courbe sinus (Tmin au lever du soleil, Tmax à 15h solaire),
  décroissance exponentielle la nuit.
- Humidité relative : pression de vapeur constante sur la journée, RH = ea / es(T).
- Rayonnement : répartition du cumul journalier selon la hauteur du soleil (W/m²).
- Pluie : cumul journalier réparti sur 'precipitation_hours' heures consécutives.
- Vent : cycle diurne avec pic l'après-midi.
- ET0 : FAO-56 Penman-Monteith horaire (éq. 53), recalée sur l'ET0 journalière.
- Humidité du sol : réservoir 2 couches au pas horaire.
La table journalière est ensuite recalculée depuis les heures.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from generate_meteo_meknes import ELEV, LAT, LON, SEED, main as generate_daily

OUT = Path(__file__).parent
SOLAR_OFFSET = LON / 15.0          # heures, -0.37 h


def es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def solar_geometry(doy, hour_utc):
    """Hauteur solaire (sin) et rayonnement extraterrestre horaire (MJ/m²/h)."""
    phi = np.radians(LAT)
    b = 2 * np.pi * (doy - 81) / 364
    eot = 0.1645 * np.sin(2 * b) - 0.1255 * np.cos(b) - 0.025 * np.sin(b)
    solar_time = hour_utc + 0.5 + SOLAR_OFFSET + eot   # milieu de l'heure
    omega = np.pi / 12 * (solar_time - 12)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    sin_h = np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.cos(omega)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    ra_h = np.maximum(12 * 60 / np.pi * 0.0820 * dr * sin_h * (np.pi / 12), 0)  # approx. MJ/m²/h
    ws = np.arccos(-np.tan(phi) * np.tan(delta))
    sunrise = 12 - ws * 12 / np.pi - SOLAR_OFFSET - eot  # en heure UTC
    sunset = 12 + ws * 12 / np.pi - SOLAR_OFFSET - eot
    return np.maximum(sin_h, 0), ra_h, sunrise, sunset


def temperature_curve(h, tmin, tmax, tmin_next, tmax_prev, sunrise, sunset):
    """Modèle de Parton & Logan simplifié, h en heure UTC (0..23)."""
    t_peak = 15.0 - SOLAR_OFFSET
    t_set = tmin + (tmax - tmin) * np.sin(np.pi * (sunset - sunrise) / (2 * (t_peak - sunrise) + (sunset - sunrise)) )
    out = np.empty_like(h, dtype=float)
    day = (h >= sunrise) & (h <= sunset)
    # Matin -> pic -> coucher : sinus sur [sunrise, 2*t_peak - sunrise]
    x = (h - sunrise) / (t_peak - sunrise) * (np.pi / 2)
    out[day] = (tmin + (tmax - tmin) * np.sin(np.clip(x, 0, np.pi)))[day]
    # Soirée : décroissance exponentielle vers le Tmin du lendemain
    eve = h > sunset
    out[eve] = (tmin_next + (t_set - tmin_next) * np.exp(-(h - sunset) / 4.0))[eve]
    # Avant le lever : fin de la nuit précédente
    t_set_prev = tmin + (tmax_prev - tmin) * 0.55
    night = h < sunrise
    decay = np.exp(-(h + 24 - sunset) / 4.0)
    decay_end = np.exp(-(sunrise + 24 - sunset) / 4.0)
    frac = (decay - decay_end) / (1 - decay_end)        # 1 au coucher, 0 au lever
    out[night] = (tmin + (t_set_prev - tmin) * frac)[night]
    return out


def main():
    rng = np.random.default_rng(SEED + 1)
    daily = generate_daily()
    nd = len(daily)
    times = pd.date_range(daily["date"].iloc[0], periods=nd * 24, freq="h")
    n = len(times)
    hour = np.tile(np.arange(24), nd).astype(float)
    di = np.repeat(np.arange(nd), 24)
    doy = times.dayofyear.values

    rep = lambda col: daily[col].values[di]
    tmin, tmax = rep("temperature_2m_min"), rep("temperature_2m_max")
    tmin_next = np.r_[daily["temperature_2m_min"].values[1:], daily["temperature_2m_min"].values[-1]][di]
    tmax_prev = np.r_[daily["temperature_2m_max"].values[0], daily["temperature_2m_max"].values[:-1]][di]

    sin_h, ra_h, sunrise, sunset = solar_geometry(doy, hour)

    # ---------- Température ----------
    temp = temperature_curve(hour, tmin, tmax, tmin_next, tmax_prev, sunrise, sunset)
    temp = temp + rng.normal(0, 0.35, n)
    temp = np.clip(temp, tmin - 0.5, tmax + 0.3)

    # ---------- Humidité relative ----------
    tmean_d = rep("temperature_2m_mean")
    ea = rep("relative_humidity_2m_mean") / 100 * es(tmean_d) * 0.92
    ea = np.minimum(ea, es(tmin) * 0.98)
    rh = np.clip(100 * ea / es(temp) + rng.normal(0, 2.5, n), 8, 100)
    dew = 237.3 * np.log(ea / 0.6108) / (17.27 - np.log(ea / 0.6108))

    # ---------- Rayonnement (W/m²) ----------
    rs_day = rep("shortwave_radiation_sum")                       # MJ/m²/jour
    w = sin_h ** 0.9
    wsum = pd.Series(w).groupby(di).transform("sum").values
    rs_h_mj = np.where(wsum > 0, rs_day * w / np.maximum(wsum, 1e-9), 0)
    rs_h_mj = rs_h_mj * rng.uniform(0.95, 1.05, n)
    rs_h_mj = rs_h_mj * np.where(wsum > 0, rs_day / np.maximum(
        pd.Series(rs_h_mj).groupby(di).transform("sum").values, 1e-9), 0)
    shortwave = rs_h_mj * 1e6 / 3600                             # W/m²

    # ---------- Pluie ----------
    precip = np.zeros(n)
    p_day = daily["precipitation_sum"].values
    p_hours = daily["precipitation_hours"].values
    for d in np.nonzero(p_day > 0)[0]:
        k = int(max(p_hours[d], 1))
        start = rng.integers(0, 24 - k + 1)
        wts = rng.gamma(1.2, 1.0, k)
        precip[d * 24 + start: d * 24 + start + k] = p_day[d] * wts / wts.sum()
    precip = np.round(precip, 2)

    # ---------- Vent (km/h, 10 m) ----------
    wmax = rep("wind_speed_10m_max")
    diurnal = 0.45 + 0.55 * np.clip(np.sin(np.pi * (hour + SOLAR_OFFSET - 7) / 14), 0, 1) ** 1.5
    wind = np.clip(wmax * diurnal * rng.lognormal(0, 0.12, n), 0.5, None)
    wind = np.minimum(wind, wmax)
    wind_dir = (rng.normal(0, 1, n).cumsum() * 3 + 270) % 360    # dominance ouest

    # ---------- ET0 horaire FAO-56 (éq. 53) ----------
    p_atm = 101.3 * ((293 - 0.0065 * ELEV) / 293) ** 5.26
    gamma = 0.000665 * p_atm
    delta = 4098 * es(temp) / (temp + 237.3) ** 2
    ea_h = rh / 100 * es(temp)
    rso_h = (0.75 + 2e-5 * ELEV) * ra_h
    ratio = np.where(rso_h > 0.01, np.clip(rs_h_mj / np.maximum(rso_h, 1e-9), 0.25, 1), np.nan)
    ratio = pd.Series(ratio).ffill().fillna(0.6).values           # nuit : dernier ratio diurne
    rnl = 4.903e-9 / 24 * (temp + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(ea_h)) * (1.35 * ratio - 0.35)
    rn = 0.77 * rs_h_mj - rnl
    is_day = rs_h_mj > 0
    g = np.where(is_day, 0.1, 0.5) * rn
    u2 = wind / 3.6 * 4.87 / np.log(67.8 * 10 - 5.42)
    cd = np.where(is_day, 0.24, 0.96)
    et0 = (0.408 * delta * (rn - g) + gamma * 37 / (temp + 273) * u2 * (es(temp) - ea_h)) \
        / (delta + gamma * (1 + cd * u2))
    et0 = np.maximum(et0, 0)
    # Recalage : la somme horaire respecte l'ET0 journalière FAO-56 (référence du bilan hydrique)
    et0_sum = pd.Series(et0).groupby(di).transform("sum").values
    et0 = np.where(et0_sum > 0, et0 * rep("et0_fao_evapotranspiration") / np.maximum(et0_sum, 1e-9), 0)

    # ---------- Humidité du sol (réservoir horaire) ----------
    wp, fc = 0.12, 0.34
    sm1 = np.empty(n); sm2 = np.empty(n)
    s1, s2 = 0.25, 0.27
    for i in range(n):
        s1 += precip[i] / 70.0 - et0[i] * 0.6 * (s1 - wp) / (fc - wp) / 70.0
        drain = max(s1 - fc, 0) * 0.04
        s1 = min(max(s1 - drain, wp * 0.7), 0.45)
        s2 += drain * 70 / 210 - et0[i] * 0.25 * (s2 - wp) / (fc - wp) / 210.0
        s2 = min(max(s2, wp * 0.8), 0.42)
        sm1[i], sm2[i] = s1, s2

    hourly = pd.DataFrame({
        "station_id": 1,
        "time_utc": times,
        "temperature_2m": temp.round(1),
        "relative_humidity_2m": rh.round(0).astype(int),
        "dew_point_2m": dew.round(1),
        "precipitation": precip,
        "rain": precip,
        "wind_speed_10m": wind.round(1),
        "wind_direction_10m": wind_dir.round(0).astype(int),
        "shortwave_radiation": shortwave.round(1),
        "et0_fao_evapotranspiration": et0.round(3),
        "soil_moisture_0_to_7cm": sm1.round(3),
        "soil_moisture_7_to_28cm": sm2.round(3),
        "data_source": "synthetic_v1",
    })
    return hourly


def daily_from_hourly(h):
    """Recalcule la table journalière à partir des heures (cohérence parfaite)."""
    g = h.assign(date=h["time_utc"].dt.date).groupby("date")
    d = pd.DataFrame({
        "temperature_2m_max": g["temperature_2m"].max(),
        "temperature_2m_min": g["temperature_2m"].min(),
        "temperature_2m_mean": g["temperature_2m"].mean().round(1),
        "precipitation_sum": g["precipitation"].sum().round(1),
        "rain_sum": g["rain"].sum().round(1),
        "precipitation_hours": g["precipitation"].apply(lambda s: int((s > 0).sum())),
        "relative_humidity_2m_mean": g["relative_humidity_2m"].mean().round(0).astype(int),
        "wind_speed_10m_max": g["wind_speed_10m"].max(),
        "shortwave_radiation_sum": (g["shortwave_radiation"].sum() * 3600 / 1e6).round(2),
        "sunshine_duration_h": g["shortwave_radiation"].apply(lambda s: int((s > 120).sum())).astype(float),
        "et0_fao_evapotranspiration": g["et0_fao_evapotranspiration"].sum().round(2),
        "soil_moisture_0_to_7cm_mean": g["soil_moisture_0_to_7cm"].mean().round(3),
        "soil_moisture_7_to_28cm_mean": g["soil_moisture_7_to_28cm"].mean().round(3),
    }).reset_index()
    d.insert(0, "station_id", 1)
    d["data_source"] = "synthetic_v1"
    return d


def write_outputs(hourly, daily):
    hourly.assign(time_utc=hourly["time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")) \
        .to_csv(OUT / "meteo_meknes_horaire_2015_2024.csv", index=False)
    daily.to_csv(OUT / "meteo_meknes_2015_2024.csv", index=False)

    db = OUT / "meteo_meknes.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.executescript((OUT / "schema.sql").read_text().replace("SERIAL", "INTEGER"))
    con.execute("INSERT INTO station VALUES (1, 'Meknès - Plaine du Saïss', ?, ?, ?, 'Africa/Casablanca')",
                (LAT, LON, ELEV))
    hourly.assign(time_utc=hourly["time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")) \
        .to_sql("weather_hourly", con, if_exists="append", index=False, chunksize=5000)
    daily.assign(date=daily["date"].astype(str)).to_sql("weather_daily", con, if_exists="append", index=False)
    con.commit()
    con.execute("VACUUM")
    con.close()


if __name__ == "__main__":
    h = main()
    d = daily_from_hourly(h)
    write_outputs(h, d)
    print(len(h), "heures |", len(d), "jours")
