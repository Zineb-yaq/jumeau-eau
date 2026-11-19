"""
ET0 journalière FAO-56 Penman-Monteith (équation 6), à partir de variables journalières.
Sert à transformer chaque membre des prévisions d'ensemble en ET0.
"""
import numpy as np


def sat_vapour_pressure(t):
    """Pression de vapeur saturante (kPa), FAO-56 éq. 11."""
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def extraterrestrial_radiation(lat_deg, doy):
    """Ra (MJ/m²/jour), FAO-56 éq. 21."""
    phi = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(phi) * np.tan(delta))
    return 24 * 60 / np.pi * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))


def wind_10m_to_2m(u10):
    """Vent à 2 m à partir du vent à 10 m (FAO-56 éq. 47)."""
    return u10 * 4.87 / np.log(67.8 * 10 - 5.42)


def et0_daily(tmax, tmin, ea, u2, rs, ra, elevation):
    """
    tmax, tmin : °C | ea : pression de vapeur réelle (kPa) | u2 : vent à 2 m (m/s)
    rs : rayonnement solaire (MJ/m²/jour) | ra : rayonnement extraterrestre | elevation : m
    """
    tmean = (tmax + tmin) / 2
    pressure = 101.3 * ((293 - 0.0065 * elevation) / 293) ** 5.26
    gamma = 0.000665 * pressure
    es = (sat_vapour_pressure(tmax) + sat_vapour_pressure(tmin)) / 2
    delta = 4098 * sat_vapour_pressure(tmean) / (tmean + 237.3) ** 2
    rso = (0.75 + 2e-5 * elevation) * ra
    rns = 0.77 * rs
    rnl = 4.903e-9 * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2 \
        * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * np.clip(rs / rso, 0.0, 1.0) - 0.35)
    rn = rns - rnl
    num = 0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * (es - ea)
    return np.maximum(num / (delta + gamma * (1 + 0.34 * u2)), 0.0)
