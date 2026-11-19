"""
Jumeau de bilan hydrique de la parcelle (FAO-56, coefficient cultural simple).

Équations (FAO-56, chapitres 6 et 8) :
    ETc   = Kc × ET0
    TAW   = 1000 × (θFC − θWP) × Zr                 réserve utile totale (mm)
    p     = p_tableau + 0,04 × (5 − ETc)             ajustement climatique (tableau 22)
    RAW   = p × TAW                                  réserve facilement utilisable (mm)
    Ks    = (TAW − Dr) / ((1 − p) × TAW)  si Dr > RAW, sinon 1
    ETa   = Ks × ETc
    Dr(j) = Dr(j−1) − Pluie − Irrigation + ETa + DP   avec 0 ≤ Dr ≤ TAW
    Rendement relatif (FAO-33) : Ya/Ym = 1 − Ky × (1 − ΣETa / ΣETc)

Toutes les fonctions acceptent des tableaux de forme (..., n_jours) :
une seule saison, ou 1 000 scénarios d'un coup pour le Monte Carlo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- #
# Paramètres
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Crop:
    """Paramètres FAO-56 d'une culture (tableaux 11, 12, 22, 24)."""
    name: str
    l_ini: int
    l_dev: int
    l_mid: int
    l_late: int
    kc_ini: float
    kc_mid: float
    kc_end: float
    zr_min: float      # profondeur racinaire au semis (m)
    zr_max: float      # profondeur racinaire maximale (m)
    p: float           # fraction de TAW avant stress
    ky: float          # sensibilité du rendement au déficit en eau

    @property
    def season_length(self) -> int:
        return self.l_ini + self.l_dev + self.l_mid + self.l_late


# Valeurs FAO-56. Le blé dur prend les valeurs du blé d'hiver méditerranéen
# (cycle de 240 j, à raccourcir avec des données locales du Saïss).
CROPS: dict[str, Crop] = {
    "ble_dur": Crop("ble_dur", 30, 140, 40, 30, 0.7, 1.15, 0.30, 0.20, 1.50, 0.55, 1.05),
    "tomate": Crop("tomate", 30, 40, 45, 30, 0.6, 1.15, 0.80, 0.20, 1.00, 0.40, 1.05),
    "oignon": Crop("oignon", 15, 25, 70, 40, 0.7, 1.05, 0.75, 0.15, 0.45, 0.30, 1.10),
}


@dataclass(frozen=True)
class Soil:
    """Propriétés hydriques du sol (m³/m³). Hypothèse : limono-argileux du Saïss."""
    theta_fc: float = 0.34
    theta_wp: float = 0.14

    @property
    def available_water(self) -> float:
        """Eau disponible par mètre de sol (mm/m)."""
        return 1000.0 * (self.theta_fc - self.theta_wp)


# --------------------------------------------------------------------------- #
# Courbes de la culture
# --------------------------------------------------------------------------- #
def kc_curve(crop: Crop) -> np.ndarray:
    """Kc jour par jour sur toute la saison (FAO-56, figure 25)."""
    ini = np.full(crop.l_ini, crop.kc_ini)
    dev = np.linspace(crop.kc_ini, crop.kc_mid, crop.l_dev + 1)[1:]
    mid = np.full(crop.l_mid, crop.kc_mid)
    late = np.linspace(crop.kc_mid, crop.kc_end, crop.l_late + 1)[1:]
    return np.concatenate([ini, dev, mid, late])


def root_depth_curve(crop: Crop) -> np.ndarray:
    """Zr jour par jour : croissance linéaire jusqu'à la fin du développement."""
    n_grow = crop.l_ini + crop.l_dev
    grow = np.linspace(crop.zr_min, crop.zr_max, n_grow)
    rest = np.full(crop.l_mid + crop.l_late, crop.zr_max)
    return np.concatenate([grow, rest])


def season_slice(curve: np.ndarray, day0: int, n_days: int) -> np.ndarray:
    """Extrait n_days valeurs à partir du jour day0 après semis (valeur finale prolongée)."""
    idx = np.clip(np.arange(day0, day0 + n_days), 0, len(curve) - 1)
    return curve[idx]


def adjusted_p(p_table: float, etc: np.ndarray) -> np.ndarray:
    """Ajustement de p selon ETc (FAO-56, note du tableau 22), borné à [0,1 ; 0,8]."""
    return np.clip(p_table + 0.04 * (5.0 - etc), 0.1, 0.8)


# --------------------------------------------------------------------------- #
# Un jour de simulation
# --------------------------------------------------------------------------- #
def step(dr_prev, et0, rain, irrigation, kc, zr, crop: Crop, soil: Soil):
    """
    Avance le bilan d'un jour.
    Entrées en mm (tableaux ou scalaires), kc et zr scalaires du jour.
    Retourne un dict : dr, eta, etc, ks, dp, taw, raw, stress.
    """
    taw = soil.available_water * zr
    etc = kc * np.asarray(et0, dtype=float)
    p = adjusted_p(crop.p, etc)
    raw = p * taw
    dr_prev = np.minimum(dr_prev, taw)

    ks = np.where(dr_prev > raw, (taw - dr_prev) / ((1.0 - p) * taw), 1.0)
    ks = np.clip(ks, 0.0, 1.0)
    eta = ks * etc

    dr = dr_prev - rain - irrigation + eta
    dp = np.maximum(-dr, 0.0)               # eau au-delà de la capacité au champ
    dr = np.clip(dr, 0.0, taw)

    return {"dr": dr, "eta": eta, "etc": etc, "ks": ks, "dp": dp,
            "taw": np.broadcast_to(taw, dr.shape), "raw": raw, "stress": dr > raw}


# --------------------------------------------------------------------------- #
# Une période complète (une saison ou une semaine × N scénarios)
# --------------------------------------------------------------------------- #
def simulate(et0, rain, irrigation, crop: Crop, soil: Soil = Soil(),
             dr0=0.0, day0: int = 0) -> dict[str, np.ndarray]:
    """
    Simule le bilan hydrique jour par jour.

    et0, rain, irrigation : mm, forme (..., n_jours), diffusables entre eux
    dr0                   : déficit initial (mm), scalaire ou forme (...)
    day0                  : jour après semis du premier jour simulé

    Retourne des tableaux de forme (..., n_jours).
    """
    et0, rain, irrigation = np.broadcast_arrays(
        np.asarray(et0, float), np.asarray(rain, float), np.asarray(irrigation, float))
    n_days = et0.shape[-1]
    kc = season_slice(kc_curve(crop), day0, n_days)
    zr = season_slice(root_depth_curve(crop), day0, n_days)

    keys = ("dr", "eta", "etc", "ks", "dp", "taw", "raw", "stress")
    out = {k: np.empty(et0.shape, dtype=bool if k == "stress" else float) for k in keys}
    dr = np.broadcast_to(np.asarray(dr0, float), et0.shape[:-1]).copy()

    for t in range(n_days):
        res = step(dr, et0[..., t], rain[..., t], irrigation[..., t], kc[t], zr[t], crop, soil)
        for k in keys:
            out[k][..., t] = res[k]
        dr = res["dr"]
    return out


def relative_yield(eta_sum, etc_sum, ky: float):
    """Rendement relatif Ya/Ym (FAO-33), borné à [0, 1]."""
    ratio = np.divide(eta_sum, etc_sum, out=np.ones_like(np.asarray(eta_sum, float)),
                      where=np.asarray(etc_sum) > 0)
    return np.clip(1.0 - ky * (1.0 - ratio), 0.0, 1.0)
