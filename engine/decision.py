"""
Moteur de décision : évalue chaque volume d'irrigation de la semaine sur N scénarios.

Arbre de décision :
    nœud de décision  : volume de la semaine (0 à 600 m³/ha)
    nœud aléatoire    : scénario météo + prix (1 000 tirages)
    fin de saison     : politique de base (remplir le sol quand Dr dépasse le seuil)

Pour chaque volume, on mesure :
    P(stress)  : part des scénarios avec au moins un jour de stress dans la semaine
    marge      : moyenne, 5 % pires cas (P5) et CVaR 5 % (moyenne des 5 % pires)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.economics import Economics, margin
from engine.water_balance import (Crop, Soil, adjusted_p, kc_curve, relative_yield,
                                  root_depth_curve, season_slice, step)

OPTIONS_M3_HA = (0, 150, 250, 350, 450, 600)
WEEK = 7


def simulate_season_rest(et0, rain, week_irrigation_mm, crop: Crop, soil: Soil, dr0, day0,
                         refill_fraction: float = 1.0, daily: bool = False,
                         anticipate: bool = False):
    """
    Simule de day0 à la fin de saison, pour tous les scénarios d'un coup.
    Semaine 1 : week_irrigation_mm répartis à parts égales sur 7 jours (goutte-à-goutte).
              None = pas de semaine imposée : la politique de base s'applique dès le jour 1.
    Ensuite   : politique de base, on remplit le sol dès que Dr > refill_fraction × RAW.
    anticipate: irriguer dès que le déficit + l'ETc du jour − la pluie du jour dépasserait
                refill_fraction × RAW (la plante n'atteint pas le stress entre deux apports).
    daily     : ajoute le détail jour par jour (irrigation, stress, pluie, ETc), forme (n, jours).
    """
    n_scen, n_days = et0.shape
    kc = season_slice(kc_curve(crop), day0, n_days)
    zr = season_slice(root_depth_curve(crop), day0, n_days)
    dr = np.full(n_scen, float(dr0)) if np.isscalar(dr0) else np.asarray(dr0, float).copy()

    stress_week = np.zeros(n_scen, dtype=bool)
    stress_days_week = np.zeros(n_scen)
    eta_sum = np.zeros(n_scen)
    etc_sum = np.zeros(n_scen)
    irr_rest = np.zeros(n_scen)

    # Besoin en eau restant jusqu'à la récolte, pour ne pas laisser d'eau payée dans le sol
    etc_left = np.cumsum((kc * et0)[:, ::-1], axis=1)[:, ::-1]
    fixed_days = 0 if week_irrigation_mm is None else WEEK
    if daily:
        irr_d, stress_d, etc_d = (np.zeros((n_scen, n_days)) for _ in range(3))

    for t in range(n_days):
        if t < fixed_days:
            irr = np.full(n_scen, week_irrigation_mm / WEEK)
        else:
            taw = soil.available_water * zr[t]
            raw = adjusted_p(crop.p, kc[t] * et0[:, t]) * taw
            # remplir, mais pas plus que nécessaire pour finir la saison avec Dr ≤ RAW
            refill = np.clip(dr + etc_left[:, t] - raw, 0.0, dr)
            level = dr + kc[t] * et0[:, t] - rain[:, t] if anticipate else dr
            refill = np.clip(dr + etc_left[:, t] - raw, 0.0, dr) if not anticipate else                 np.clip(dr + etc_left[:, t] - raw, 0.0, dr + kc[t] * et0[:, t])
            irr = np.where(level > refill_fraction * raw, refill, 0.0)
            irr_rest += irr
        res = step(dr, et0[:, t], rain[:, t], irr, kc[t], zr[t], crop, soil)
        dr = res["dr"]
        eta_sum += res["eta"]
        etc_sum += res["etc"]
        if t < WEEK:
            stress_week |= res["stress"]
            stress_days_week += res["stress"]
        if daily:
            irr_d[:, t], stress_d[:, t], etc_d[:, t] = irr, res["stress"], res["etc"]

    out = {"stress_week": stress_week, "stress_days_week": stress_days_week,
           "eta_sum": eta_sum, "etc_sum": etc_sum, "irr_rest_mm": irr_rest}
    if daily:
        out.update(irr_daily_mm=irr_d, stress_daily=stress_d.astype(bool), etc_daily_mm=etc_d)
    return out


def evaluate_week(et0, rain, prices, crop: Crop, econ: Economics, soil: Soil = Soil(),
                  dr0=0.0, day0: int = 0, options=OPTIONS_M3_HA,
                  past_eta_mm: float = 0.0, past_etc_mm: float = 0.0,
                  past_water_m3_ha: float = 0.0) -> pd.DataFrame:
    """
    Évalue chaque option sur les mêmes scénarios (et0, rain : (n, jours) ; prices : (n,)).
    past_* : ce qui s'est déjà passé depuis le semis (pour le rendement et l'eau de la saison).
    """
    rows = []
    for vol in options:
        r = simulate_season_rest(et0, rain, vol / 10.0, crop, soil, dr0, day0)
        ry = relative_yield(past_eta_mm + r["eta_sum"], past_etc_mm + r["etc_sum"], crop.ky)
        water = past_water_m3_ha + vol + r["irr_rest_mm"] * 10.0
        m = margin(ry, prices, water, econ)
        worst = np.sort(m)[: max(1, int(0.05 * len(m)))]
        rows.append({
            "volume_m3_ha": vol,
            "p_stress": r["stress_week"].mean(),
            "jours_stress": r["stress_days_week"].mean(),
            "eau_saison_m3_ha": water.mean(),
            "rendement_relatif": ry.mean(),
            "marge_moy": m.mean(),
            "marge_p5": np.percentile(m, 5),
            "cvar5": worst.mean(),
        })
    return pd.DataFrame(rows)


def weekly_need_m3_ha(et0, rain, crop: Crop, dr0, day0: int) -> float:
    """
    Besoin net prévu de la semaine (m³/ha) pour finir la semaine avec un sol plein :
    déficit actuel + consommation prévue de la plante − pluie prévue (moyennes des scénarios).
    C'est un repère pour construire le menu, pas la recommandation.
    """
    kc = season_slice(kc_curve(crop), day0, WEEK)
    etc_week = (kc * et0[:, :WEEK]).sum(axis=1).mean()
    rain_week = rain[:, :WEEK].sum(axis=1).mean()
    return max(float(np.mean(dr0)) + etc_week - rain_week, 0.0) * 10.0


def auto_options(need_m3_ha: float, fractions=(0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
                 step: int = 10, minimum: float = 50.0) -> list[int]:
    """Menu de volumes calculé à partir du besoin : 0 %, 25 %, … 150 % du besoin, arrondis à 10 m³/ha."""
    base = max(need_m3_ha, minimum)
    return sorted({int(round(f * base / step) * step) for f in fractions})


def recommend(et0, rain, prices, crop: Crop, econ: Economics, soil: Soil = Soil(),
              dr0=0.0, day0: int = 0, max_p_stress: float = 0.20, step: int = 10, n_fine: int = 10,
              **past):
    """
    Recommandation automatique, sans volumes fournis :
    1. calcule le besoin prévu de la semaine ;
    2. teste un menu grossier (0 % à 150 % du besoin) ;
    3. affine autour du meilleur volume (environ n_fine valeurs, pas minimal de `step` m³/ha).
    Retourne (meilleure option, tableau de toutes les options testées, besoin estimé).
    """
    need = weekly_need_m3_ha(et0, rain, crop, dr0, day0)
    coarse_opts = auto_options(need, step=step)
    coarse = evaluate_week(et0, rain, prices, crop, econ, soil, dr0, day0, coarse_opts, **past)
    best = int(choose(coarse, max_p_stress)["volume_m3_ha"])

    i = coarse_opts.index(best)
    lo = coarse_opts[max(i - 1, 0)]
    hi = coarse_opts[min(i + 1, len(coarse_opts) - 1)]
    fine_step = max(step, int(round((hi - lo) / n_fine / step)) * step)
    fine_opts = [v for v in range(lo, hi + 1, fine_step) if v not in coarse_opts]
    fine = evaluate_week(et0, rain, prices, crop, econ, soil, dr0, day0, fine_opts, **past) \
        if fine_opts else coarse.iloc[0:0]
    table = pd.concat([coarse, fine]).sort_values("volume_m3_ha").reset_index(drop=True)
    return choose(table, max_p_stress), table, need


def choose(results: pd.DataFrame, max_p_stress: float = 0.20, tie_tolerance: float = 0.01) -> pd.Series:
    """
    Règle de choix :
    1. on garde les options avec P(stress) ≤ max_p_stress ;
    2. parmi elles, la meilleure marge moyenne ;
    3. à 1 % de marge près, on prend le plus petit volume (économie d'eau).
    Si aucune option ne respecte le seuil, on prend celle au P(stress) le plus bas.
    """
    ok = results[results["p_stress"] <= max_p_stress]
    if ok.empty:
        return results.sort_values(["p_stress", "volume_m3_ha"]).iloc[0]
    best = ok["marge_moy"].max()
    near = ok[ok["marge_moy"] >= best - tie_tolerance * abs(best)]
    return near.sort_values("volume_m3_ha").iloc[0]
