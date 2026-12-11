"""
Service de recommandation : tout le calcul d'un lundi, prêt pour l'API et le tableau de bord.

1. État du sol aujourd'hui : simulation du semis à la veille, avec la météo observée.
2. Scénarios : météo des autres années (mode backtest) + prix.
3. Choix du volume (automatique, ou parmi des volumes donnés).
4. Détails pour l'affichage : courbe prévue du déficit du sol, distribution de la marge.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.decision import choose, evaluate_week, recommend, simulate_season_rest
from engine.economics import ECONOMICS, margin
from engine.insights import (VEGETABLES, forecast_weeks, history_payload, irrigation_policy,
                             season_history, synth_forecast, synth_history, synth_margin,
                             synth_options, synth_policy, synth_week)
from engine.scenarios import from_history, sample_prices
from engine.water_balance import CROPS, Soil, relative_yield, simulate


class RecommendationError(ValueError):
    """Entrée impossible à traiter (date hors saison, météo manquante…)."""


def load_observations(parcelle: str, crop, soil: Soil, semis: pd.Timestamp, lundi: pd.Timestamp):
    """Mesures de la parcelle du semis à la veille du lundi (heure locale, marge d'un jour)."""
    from engine.capteurs import SURFACES_HA, observations_journalieres
    from iot.stockage import lire
    if parcelle not in SURFACES_HA:
        raise RecommendationError(f"Parcelle inconnue : {parcelle}. Choix : {', '.join(SURFACES_HA)}")
    mesures = lire(parcelle, semis - pd.Timedelta(days=1), lundi + pd.Timedelta(days=1))
    obs = observations_journalieres(mesures, crop, soil, semis, parcelle)
    def garder(s: pd.Series) -> pd.Series:      # une série vide n'a pas d'index de dates
        return s if s.empty else s[(s.index >= semis) & (s.index < lundi)]
    for k in obs.SERIES:
        setattr(obs, k, garder(getattr(obs, k)))
    return obs


def sensor_summary(parcelle, obs, hist: pd.DataFrame, hist_sans: pd.DataFrame | None = None) -> dict:
    """
    Ce que les capteurs ont apporté : jours couverts, dernier recalage de Dr et, jour par jour,
    la comparaison entre le jumeau sans capteur (hist_sans) et le jumeau recalé (hist).
    """
    if obs is None or obs.vide or hist.empty:
        return {"parcelle": parcelle, "utilises": False, "jours_humidite": 0, "jours_compteur": 0,
                "jours_pluvio": 0, "jours_station": 0, "dernier_recalage": None, "comparaison": None}
    mesure = hist.dropna(subset=["dr_mesure"])
    dernier = None
    if len(mesure):
        d = mesure.iloc[-1]
        dernier = {"date": pd.Timestamp(d.date).date().isoformat(), "dr_modele_mm": round(float(d.dr_modele), 1),
                   "dr_mesure_mm": round(float(d.dr_mesure), 1), "dr_retenu_mm": round(float(d.dr), 1)}
    comparaison = None
    if hist_sans is not None and len(hist_sans) == len(hist):
        arrondi = lambda s: [None if pd.isna(v) else round(float(v), 1) for v in s]
        comparaison = {
            "dates": [pd.Timestamp(d).date().isoformat() for d in hist.date],
            "dr_sans_capteur_mm": arrondi(hist_sans.dr),
            "dr_mesure_mm": arrondi(hist.dr_mesure),
            "dr_jumeau_mm": arrondi(hist.dr),
            "seuil_stress_mm": arrondi(hist.raw),
            "irrigation_cumul_supposee_m3_ha": arrondi(hist_sans.irrigation_mm.cumsum() * 10),
            "irrigation_cumul_jumeau_m3_ha": arrondi(hist.irrigation_mm.cumsum() * 10),
            "et0_open_meteo_mm": arrondi(hist_sans.et0),
            "et0_jumeau_mm": arrondi(hist.et0),
            "ecart_moyen_sans_capteur_mm": (round(float((hist_sans.dr - hist.dr_mesure).abs().mean()), 1)
                                            if len(mesure) else None),
            "ecart_moyen_jumeau_mm": (round(float((hist.dr - hist.dr_mesure).abs().mean()), 1)
                                      if len(mesure) else None),
        }
    return {"parcelle": parcelle, "utilises": True, "jours_humidite": int(len(mesure)),
            "jours_compteur": int(hist.irrigation_mesuree.sum()),
            "jours_pluvio": int(hist.date.isin(obs.pluie_mm.index).sum()),
            "jours_station": int(hist.et0_mesuree.sum()),
            "dernier_recalage": dernier, "comparaison": comparaison}


def season_state(daily: pd.DataFrame, crop, soil: Soil, semis: pd.Timestamp, lundi: pd.Timestamp,
                 obs=None):
    """
    Rejoue la saison du semis à la veille du lundi avec la météo observée.
    Irrigation passée supposée : remplir le sol dès que le déficit dépasse le seuil de stress,
    sauf les jours couverts par les capteurs (obs) : irrigation mesurée et Dr recalé.
    Retourne le déficit actuel, les cumuls (ETa, ETc, eau apportée en m³/ha) et l'historique jour par jour.
    """
    try:
        h = season_history(daily, crop, soil, semis, lundi, obs)
    except ValueError:
        raise RecommendationError(
            "Météo observée incomplète entre le semis et ce lundi. Mets à jour la météo "
            "réelle avec : python -m ingestion.update_meteo (Open-Meteo), puis relance l'API.") from None
    dr = float(h.dr.iloc[-1]) if len(h) else 0.0
    return dr, float(h.eta.sum()), float(h.etc.sum()), float(h.irrigation_mm.sum() * 10), h


def weekly_recommendation(culture: str, semis, lundi, seuil_stress: float = 0.20,
                          n_scenarios: int = 1000, volumes: list[int] | None = None,
                          seed: int = 42, daily: pd.DataFrame | None = None,
                          parcelle: str | None = None, obs=None) -> dict:
    """
    parcelle : si elle est équipée de capteurs, leurs mesures du semis à la veille corrigent
               l'état du sol (voir engine.capteurs). obs : observations déjà préparées (tests).
    """
    if culture not in CROPS:
        raise RecommendationError(f"Culture inconnue : {culture}. Choix : {', '.join(CROPS)}")
    from engine.data import is_simulated, load_daily
    daily = load_daily() if daily is None else daily
    crop, econ, soil = CROPS[culture], ECONOMICS[culture], Soil()
    semis, lundi = pd.Timestamp(semis), pd.Timestamp(lundi)
    day0 = (lundi - semis).days
    if not 0 <= day0 < crop.season_length:
        raise RecommendationError(
            f"Le lundi doit tomber pendant la saison : entre le {semis:%d/%m/%Y} et le "
            f"{semis + pd.Timedelta(days=crop.season_length - 1):%d/%m/%Y}.")

    if obs is None and parcelle:
        obs = load_observations(parcelle, crop, soil, semis, lundi)
    dr, eta_p, etc_p, water_p, hist = season_state(daily, crop, soil, semis, lundi, obs)
    hist_sans = None if obs is None or obs.vide else season_history(daily, crop, soil, semis, lundi)
    past = dict(past_eta_mm=eta_p, past_etc_mm=etc_p, past_water_m3_ha=water_p)

    rng = np.random.default_rng(seed)
    n_rest = crop.season_length - day0
    sc = from_history(daily, lundi, n_rest, n_scenarios, rng, exclude_year=lundi.year)
    prices = sample_prices(econ.price_mean_dh_kg, econ.price_cv, n_scenarios, rng)

    if volumes:
        table = evaluate_week(sc.et0, sc.rain, prices, crop, econ, soil, dr, day0,
                              sorted(set(volumes)), **past)
        best, need = choose(table, seuil_stress), None
    else:
        best, table, need = recommend(sc.et0, sc.rain, prices, crop, econ, soil, dr0=dr,
                                      day0=day0, max_p_stress=seuil_stress, **past)
    vol = int(best["volume_m3_ha"])

    # Réserve d'eau avant stress, jour par jour, avec le volume recommandé
    week = simulate(sc.et0[:, :7], sc.rain[:, :7], vol / 10.0 / 7, crop, soil, dr0=dr, day0=day0)
    dates = pd.date_range(lundi, periods=7, freq="D")
    buffer = week["raw"] - week["dr"]

    # Distribution de la marge avec le volume recommandé
    rest = simulate_season_rest(sc.et0, sc.rain, vol / 10.0, crop, soil, dr, day0)
    ry = relative_yield(eta_p + rest["eta_sum"], etc_p + rest["etc_sum"], crop.ky)
    margins = margin(ry, prices, water_p + vol + rest["irr_rest_mm"] * 10.0, econ)

    prevision_reserve = {                          # réserve avant stress = RAW − Dr (< 0 : stress)
        "dates": [d.date().isoformat() for d in dates],
        "p10": np.percentile(buffer, 10, axis=0).round(1).tolist(),
        "p50": np.percentile(buffer, 50, axis=0).round(1).tolist(),
        "p90": np.percentile(buffer, 90, axis=0).round(1).tolist(),
        "p_stress_jour": week["stress"].mean(axis=0).round(3).tolist(),
    }
    reco = {
        "volume_m3_ha": vol,
        "volume_par_jour_m3_ha": round(vol / 7),
        "irriguer": vol > 0,
        "p_stress": round(float(best["p_stress"]), 3),
        "jours_stress": round(float(best["jours_stress"]), 2),
        "marge_moy_dh_ha": round(float(best["marge_moy"])),
        "marge_p5_dh_ha": round(float(best["marge_p5"])),
        "cvar5_dh_ha": round(float(best["cvar5"])),
    }
    options = table.round(3).to_dict(orient="records")
    semaines = forecast_weeks(sc.et0, sc.rain, vol, crop, soil, dr, day0, lundi, n_weeks=4)
    politique = irrigation_policy(daily, crop, soil, semis)
    nom = {"tomate": "tomate", "oignon": "culture d'oignon", "ble_dur": "culture de blé dur"}[culture]

    return {
        "culture": culture,
        "semis": semis.date().isoformat(),
        "lundi": lundi.date().isoformat(),
        "jour_de_saison": day0,
        "duree_saison": crop.season_length,
        "deficit_sol_mm": round(dr, 1),
        "besoin_estime_m3_ha": None if need is None else round(need),
        "seuil_stress": seuil_stress,
        "n_scenarios": n_scenarios,
        "recommandation": reco,
        "options": options,
        "prevision_reserve": prevision_reserve,
        "historique": history_payload(hist),
        "prevision_4_semaines": semaines,
        "politique": {"legume": culture in VEGETABLES, "stades": politique},
        "syntheses": {
            "historique": synth_history(hist),
            "semaine": synth_week(prevision_reserve, seuil_stress),
            "volumes": synth_options(options, reco, seuil_stress),
            "prevision_4_semaines": synth_forecast(semaines),
            "marge": synth_margin(margins, econ.price_cv),
            "politique": synth_policy(politique, nom),
        },
        "capteurs": sensor_summary(parcelle, obs, hist, hist_sans),
        "marges_dh_ha": np.round(margins, -1).tolist(),
        "avertissement": ("Météo simulée de démonstration et paramètres économiques provisoires."
                          if is_simulated() else
                          "Météo réelle Open-Meteo. Paramètres économiques provisoires."),
    }
