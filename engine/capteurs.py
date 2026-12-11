"""
Mesures de capteurs → observations journalières pour le bilan hydrique.

Humidité du sol : chaque sonde représente une couche, des milieux entre sondes voisines,
coupée à la profondeur racinaire Zr du jour :
    Dr = Σ 1000 × (θFC − θ_couche) × épaisseur_couche      borné à [0, TAW]
La valeur retenue pour un jour est la médiane des 3 dernières mesures de la journée locale
(état en fin de journée, comme le Dr du modèle).

Compteur : somme des volumes de la journée, convertie en mm sur la surface de la parcelle.
Pluviomètre : somme de la journée (mm).

Station météo de parcelle (vent à 2 m, humidité relative de l'air) : moyennes de la journée
locale, retenues si au moins 18 heures différentes ont été mesurées. Les jours où le vent et
l'humidité sont mesurés tous les deux, l'ET0 de la parcelle est recalculée (FAO-56 Penman-Monteith)
avec Tmax/Tmin d'Open-Meteo, ea tirée de l'humidité moyenne (éq. 19) et un rayonnement estimé par
l'écart de température (Hargreaves, éq. 50), faute de pyranomètre.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from engine.et0 import et0_daily, extraterrestrial_radiation, sat_vapour_pressure
from engine.water_balance import Crop, Soil, root_depth_curve, season_slice

FUSEAU = "Africa/Casablanca"
LATITUDE, ALTITUDE_M = 33.8935, 550.0          # Meknès (plaine du Saïss)
K_RS = 0.16                                     # Hargreaves, site continental (FAO-56 éq. 50)
HEURES_MIN_STATION = 18                         # heures mesurées pour qu'une moyenne journalière compte

# Surface irriguée de chaque parcelle équipée (ha), pour convertir les m³ du compteur en mm.
SURFACES_HA: dict[str, float] = {"p1": 1.0}

# Poids de la mesure face au modèle lors du recalage de Dr (1 = la mesure remplace le modèle).
GAIN_RECALAGE = 0.8


@dataclass
class Observations:
    """Observations journalières (index : date locale à minuit)."""
    dr_mm: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    irrigation_mm: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    pluie_mm: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    vent_ms: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))   # moyenne du jour, à 2 m
    hr_pct: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))    # moyenne du jour

    SERIES = ("dr_mm", "irrigation_mm", "pluie_mm", "vent_ms", "hr_pct")

    @property
    def vide(self) -> bool:
        return all(getattr(self, k).empty for k in self.SERIES)

    def station(self, jour: pd.Timestamp) -> tuple[float, float] | None:
        """(vent m/s, humidité %) du jour si la station a mesuré les deux, sinon None."""
        u2, hr = self.vent_ms.get(jour), self.hr_pct.get(jour)
        return None if u2 is None or hr is None else (float(u2), float(hr))


def et0_station(jour: pd.Timestamp, tmax: float, tmin: float, hr_pct: float, u2: float) -> float:
    """ET0 (mm/j) de la parcelle : Penman-Monteith avec le vent et l'humidité mesurés."""
    ra = extraterrestrial_radiation(LATITUDE, pd.Timestamp(jour).day_of_year)
    rs = K_RS * np.sqrt(max(tmax - tmin, 0.0)) * ra
    es = (sat_vapour_pressure(tmax) + sat_vapour_pressure(tmin)) / 2
    ea = hr_pct / 100.0 * es
    return float(et0_daily(tmax, tmin, ea, u2, rs, ra, ALTITUDE_M))


def couches(profondeurs_cm: list[int], zr_m: float) -> list[float]:
    """Épaisseur (m) représentée par chaque sonde, dans l'ordre des profondeurs données."""
    ordre = np.argsort(profondeurs_cm)
    d = np.asarray(profondeurs_cm, float)[ordre] / 100.0
    bornes = np.concatenate([[0.0], (d[:-1] + d[1:]) / 2, [np.inf]])
    ep = np.clip(np.minimum(bornes[1:], zr_m) - bornes[:-1], 0.0, None)
    out = np.empty_like(ep)
    out[ordre] = ep
    return out.tolist()


def deficit_mesure(thetas: dict[int, float], zr_m: float, soil: Soil) -> float:
    """Dr (mm) à partir des humidités {profondeur_cm: θ} sur la zone racinaire."""
    prof = list(thetas)
    ep = couches(prof, zr_m)
    dr = sum(1000.0 * (soil.theta_fc - thetas[p]) * e for p, e in zip(prof, ep))
    return float(np.clip(dr, 0.0, soil.available_water * zr_m))


def _date_locale(t_utc: pd.Series) -> pd.Series:
    return t_utc.dt.tz_localize("UTC").dt.tz_convert(FUSEAU).dt.tz_localize(None).dt.normalize()


def _heure_locale(t_utc: pd.Series) -> pd.Series:
    return t_utc.dt.tz_localize("UTC").dt.tz_convert(FUSEAU).dt.hour


def observations_journalieres(mesures: pd.DataFrame, crop: Crop, soil: Soil,
                              semis: pd.Timestamp, parcelle: str) -> Observations:
    """mesures : colonnes capteur, time_utc, valeur (format de iot.stockage.lire)."""
    from iot.contrat import profondeur_cm, type_capteur

    if mesures.empty:
        return Observations()
    m = mesures.copy()
    m["date"] = _date_locale(pd.to_datetime(m["time_utc"]))
    m["type"] = m["capteur"].map(type_capteur)

    obs = Observations()
    sol = m[m.type == "sol"].sort_values("time_utc")
    if not sol.empty:
        fin_jour = (sol.groupby(["date", "capteur"]).valeur
                    .apply(lambda v: float(np.median(v.iloc[-3:]))).unstack("capteur"))
        zr = root_depth_curve(crop)
        dr = {}
        for date, row in fin_jour.iterrows():
            thetas = {profondeur_cm(c): v for c, v in row.items() if pd.notna(v)}
            day = (date - semis).days
            if thetas and day >= 0:
                dr[date] = deficit_mesure(thetas, float(season_slice(zr, day, 1)[0]), soil)
        obs.dr_mm = pd.Series(dr, dtype=float)

    compteur = m[m.type == "compteur"]
    if not compteur.empty:
        surface = SURFACES_HA.get(parcelle)
        if surface is None:
            raise ValueError(f"surface inconnue pour la parcelle {parcelle!r} (engine/capteurs.py)")
        obs.irrigation_mm = compteur.groupby("date").valeur.sum() / (10.0 * surface)

    pluvio = m[m.type == "pluvio"]
    if not pluvio.empty:
        obs.pluie_mm = pluvio.groupby("date").valeur.sum()

    for type_, attr in (("station_vent", "vent_ms"), ("station_hr", "hr_pct")):
        st = m[m.type == type_]
        if st.empty:
            continue
        heure = _heure_locale(pd.to_datetime(st["time_utc"]))
        par_jour = st.assign(heure=heure).groupby("date").agg(moy=("valeur", "mean"), n=("heure", "nunique"))
        setattr(obs, attr, par_jour.moy[par_jour.n >= HEURES_MIN_STATION].astype(float))
    return obs
