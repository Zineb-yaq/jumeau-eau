"""
Mesures de capteurs → observations journalières pour le bilan hydrique.

Humidité du sol : chaque sonde représente une couche, des milieux entre sondes voisines,
coupée à la profondeur racinaire Zr du jour :
    Dr = Σ 1000 × (θFC − θ_couche) × épaisseur_couche      borné à [0, TAW]
La valeur retenue pour un jour est la médiane des 3 dernières mesures de la journée locale
(état en fin de journée, comme le Dr du modèle).

Compteur : somme des volumes de la journée, convertie en mm sur la surface de la parcelle.
Pluviomètre : somme de la journée (mm).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from engine.water_balance import Crop, Soil, root_depth_curve, season_slice

FUSEAU = "Africa/Casablanca"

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

    @property
    def vide(self) -> bool:
        return self.dr_mm.empty and self.irrigation_mm.empty and self.pluie_mm.empty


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
    return obs
