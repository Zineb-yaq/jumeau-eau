"""
Compléments de la recommandation, pour le tableau de bord :

- historique  : la saison du semis à la veille, jour par jour, avec la météo observée ;
- prévision   : l'irrigation et le risque de stress attendus sur les 4 semaines suivantes ;
- politique   : la règle d'irrigation de la culture, stade par stade (seuil, dose, fréquence) ;
- synthèses   : une phrase de lecture sous chaque graphique.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.decision import simulate_season_rest
from engine.scenarios import from_history
from engine.water_balance import Crop, Soil, kc_curve, root_depth_curve, simulate

VEGETABLES = {"tomate", "oignon"}
# Politique conseillée : irrigation anticipée. On irrigue dès que le déficit du sol,
# plus la consommation du jour, dépasserait la RAW : la plante ne passe pas en stress
# entre deux apports, même pour une culture à racines courtes comme l'oignon.
STAGES = ("Initial", "Développement", "Mi-saison", "Arrière-saison")


def fr(x, dec: int = 0) -> str:
    """Nombre au format français : 1 234,5."""
    return f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")


# --------------------------------------------------------------------------- #
# Historique de la saison
# --------------------------------------------------------------------------- #
def season_history(daily: pd.DataFrame, crop: Crop, soil: Soil,
                   semis: pd.Timestamp, lundi: pd.Timestamp, obs=None) -> pd.DataFrame:
    """
    Rejoue la saison du semis à la veille du lundi avec la météo observée.
    Sans capteur, irrigation passée supposée : remplir le sol dès que le déficit dépasse la RAW.

    obs (engine.capteurs.Observations, facultatif), pour chaque jour où il y a une mesure :
    - pluviomètre : remplace la pluie Open-Meteo ;
    - station     : vent et humidité mesurés → ET0 de la parcelle à la place de l'ET0 Open-Meteo
                    (il faut aussi Tmax/Tmin dans daily) ;
    - compteur    : irrigation réellement apportée, à la place de l'irrigation supposée ;
    - sondes      : recale Dr en fin de journée : Dr ← Dr_modèle + GAIN × (Dr_mesuré − Dr_modèle).

    Une ligne par jour : date, pluie, ET0, ETc, ETa, irrigation (mm), déficit Dr, RAW,
    réserve avant stress (RAW − Dr), stress, Dr du modèle avant recalage, Dr mesuré (NaN sans
    mesure), irrigation_mesuree et et0_mesuree.
    Lève ValueError si la météo observée est incomplète.
    """
    from engine.capteurs import GAIN_RECALAGE, et0_station

    passe = daily[(daily.date >= semis) & (daily.date < lundi)]
    if len(passe) != (lundi - semis).days:
        raise ValueError("météo incomplète")
    et0 = passe.et0_fao_evapotranspiration.to_numpy(dtype=float, copy=True)
    rain = passe.precipitation_sum.to_numpy()
    dates = pd.to_datetime(passe.date).to_numpy()
    temperatures = {"temperature_2m_max", "temperature_2m_min"} <= set(passe.columns)
    tmax = passe.temperature_2m_max.to_numpy(dtype=float) if temperatures else None
    tmin = passe.temperature_2m_min.to_numpy(dtype=float) if temperatures else None
    rows, dr = [], 0.0
    for t in range(len(passe)):
        jour = pd.Timestamp(dates[t])
        pluie = rain[t]
        irr_mes = dr_mes = None
        et0_mes = False
        if obs is not None:
            pluie = float(obs.pluie_mm.get(jour, pluie))
            irr_mes = obs.irrigation_mm.get(jour)
            dr_mes = obs.dr_mm.get(jour)
            station = obs.station(jour)
            if station is not None and temperatures and not np.isnan(tmax[t] + tmin[t]):
                et0[t] = et0_station(jour, tmax[t], tmin[t], station[1], station[0])
                et0_mes = True
        pluie_t = np.array([pluie])

        if irr_mes is not None:
            irr = float(irr_mes)
            r = simulate(et0[t:t + 1], pluie_t, irr, crop, soil, dr0=dr, day0=t)
        else:
            irr = 0.0
            r = simulate(et0[t:t + 1], pluie_t, 0.0, crop, soil, dr0=dr, day0=t)
            if r["dr"][0] > r["raw"][0]:
                irr = float(r["dr"][0])
                r = simulate(et0[t:t + 1], pluie_t, irr, crop, soil, dr0=dr, day0=t)
        dr_modele = float(r["dr"][0])
        raw = float(r["raw"][0])
        dr = dr_modele if dr_mes is None else dr_modele + GAIN_RECALAGE * (float(dr_mes) - dr_modele)
        rows.append({"et0": et0[t], "pluie": pluie, "etc": float(r["etc"][0]),
                     "eta": float(r["eta"][0]), "irrigation_mm": irr, "dr": dr,
                     "raw": raw, "stress": dr > raw, "dr_modele": dr_modele,
                     "dr_mesure": np.nan if dr_mes is None else float(dr_mes),
                     "irrigation_mesuree": irr_mes is not None, "et0_mesuree": et0_mes})
    h = pd.DataFrame(rows, columns=["et0", "pluie", "etc", "eta", "irrigation_mm", "dr", "raw", "stress",
                                    "dr_modele", "dr_mesure", "irrigation_mesuree", "et0_mesuree"])
    h.insert(0, "date", passe.date.to_numpy())
    h["reserve_mm"] = h["raw"] - h["dr"]
    return h


def history_payload(h: pd.DataFrame) -> dict:
    return {
        "dates": [d.date().isoformat() for d in pd.to_datetime(h.date)],
        "pluie_mm": h.pluie.round(1).tolist(),
        "et0_mm": h.et0.round(2).tolist(),
        "irrigation_m3_ha": (h.irrigation_mm * 10).round().tolist(),
        "reserve_mm": h.reserve_mm.round(1).tolist(),
        "stress": h.stress.tolist(),
    }


# --------------------------------------------------------------------------- #
# Prévision sur les semaines suivantes
# --------------------------------------------------------------------------- #
def forecast_weeks(et0, rain, volume_m3_ha: int, crop: Crop, soil: Soil, dr0: float, day0: int,
                   lundi: pd.Timestamp, n_weeks: int = 4) -> list[dict]:
    """
    Semaine 1 : le volume recommandé. Semaines suivantes : la politique de base
    anticipée (remplir le sol dès que Dr + ETc du jour > RAW). Pour chaque semaine, sur tous les scénarios :
    irrigation (P10, médiane, P90), probabilité de stress, pluie et ETc moyennes.
    S'arrête à la fin de la saison.
    """
    r = simulate_season_rest(et0, rain, volume_m3_ha / 10.0, crop, soil, dr0, day0,
                             daily=True, anticipate=True)
    n_days = et0.shape[1]
    weeks = []
    for w in range(n_weeks):
        a, b = 7 * w, min(7 * (w + 1), n_days)
        if a >= n_days:
            break
        irr = r["irr_daily_mm"][:, a:b].sum(axis=1) * 10
        weeks.append({
            "semaine": w + 1,
            "debut": (lundi + pd.Timedelta(days=a)).date().isoformat(),
            "fin": (lundi + pd.Timedelta(days=b - 1)).date().isoformat(),
            "jours": b - a,
            "irrigation_p10_m3_ha": round(float(np.percentile(irr, 10))),
            "irrigation_p50_m3_ha": round(float(np.percentile(irr, 50))),
            "irrigation_p90_m3_ha": round(float(np.percentile(irr, 90))),
            "irrigation_moy_m3_ha": round(float(irr.mean())),
            "p_stress": round(float(r["stress_daily"][:, a:b].any(axis=1).mean()), 3),
            "pluie_moy_mm": round(float(rain[:, a:b].sum(axis=1).mean()), 1),
            "etc_moy_mm": round(float(r["etc_daily_mm"][:, a:b].sum(axis=1).mean()), 1),
            "fixe": w == 0,
        })
    return weeks


# --------------------------------------------------------------------------- #
# Politique d'irrigation par stade
# --------------------------------------------------------------------------- #
def irrigation_policy(daily: pd.DataFrame, crop: Crop, soil: Soil, semis: pd.Timestamp,
                      n_scenarios: int = 300, seed: int = 7) -> list[dict]:
    """
    Règle d'irrigation de la saison, stade par stade, tirée de la météo des autres années :
    la politique « remplir le sol dès que le déficit + l'ETc du jour dépasserait la RAW » est simulée du semis
    à la récolte sur n_scenarios années possibles (l'année du semis est exclue).
    """
    rng = np.random.default_rng(seed)
    n = crop.season_length
    sc = from_history(daily, semis, n, n_scenarios, rng, exclude_year=semis.year)
    r = simulate_season_rest(sc.et0, sc.rain, None, crop, soil, 0.0, 0,
                             daily=True, anticipate=True)
    kc, zr = kc_curve(crop), root_depth_curve(crop)
    bounds = np.cumsum([0, crop.l_ini, crop.l_dev, crop.l_mid, crop.l_late])
    rows = []
    for name, a, b in zip(STAGES, bounds[:-1], bounds[1:]):
        irr = r["irr_daily_mm"][:, a:b]
        events = (irr > 0).sum(axis=1)
        total = irr.sum(axis=1) * 10
        etc_day = float(np.median(r["etc_daily_mm"][:, a:b].mean(axis=1)))
        zr_end = float(zr[b - 1])
        taw = soil.available_water * zr_end
        p = float(np.clip(crop.p + 0.04 * (5.0 - etc_day), 0.1, 0.8))
        raw = p * taw
        n_ev = float(np.median(events))
        dose = float(np.median(total[events > 0] / events[events > 0])) if (events > 0).any() else 0.0
        rows.append({
            "stade": name,
            "debut": (semis + pd.Timedelta(days=int(a))).date().isoformat(),
            "fin": (semis + pd.Timedelta(days=int(b) - 1)).date().isoformat(),
            "jours": int(b - a),
            "kc": f"{kc[a]:.2f} → {kc[b - 1]:.2f}" if abs(kc[a] - kc[b - 1]) > 1e-9 else f"{kc[a]:.2f}",
            "racines_m": round(zr_end, 2),
            "etc_mm_j": round(etc_day, 1),
            "seuil_deficit_mm": round(max(raw - etc_day, 0.0)),
            "p_stress": round(float(r["stress_daily"][:, a:b].any(axis=1).mean()), 3),
            "dose_m3_ha": float(round(dose, -1)),
            "apports": round(n_ev),
            "intervalle_j": round((b - a) / n_ev) if n_ev >= 1 else None,
            "volume_semaine_m3_ha": float(round(float(np.median(total)) * 7 / (b - a), -1)),
            "volume_stade_m3_ha": float(round(float(np.median(total)), -1)),
        })
    return rows


# --------------------------------------------------------------------------- #
# Synthèses (une phrase de lecture par graphique)
# --------------------------------------------------------------------------- #
def synth_history(h: pd.DataFrame) -> str:
    if h.empty:
        return "La saison commence ce lundi : pas encore d'historique."
    n_irr = int((h.irrigation_mm > 0).sum())
    vol = h.irrigation_mm.sum() * 10
    n_stress = int(h.stress.sum())
    mesuree = "irrigation_mesuree" in h and bool(h.irrigation_mesuree.any())
    txt = (f"Depuis le semis ({len(h)} jours) : {fr(h.pluie.sum())} mm de pluie pour "
           f"{fr(h.etc.sum())} mm consommés par la culture (ETc). ")
    if mesuree:
        txt += f"Le compteur d'eau a enregistré {n_irr} irrigations, soit {fr(vol)} m³/ha. "
    else:
        txt += f"La politique de base aurait demandé {n_irr} irrigations, soit {fr(vol)} m³/ha. "
    last = h.tail(7)
    txt += (f"La semaine passée : {fr(last.pluie.sum())} mm de pluie, "
            f"{fr(last.irrigation_mm.sum() * 10)} m³/ha d'irrigation. ")
    if not n_stress:
        return txt + "Aucun jour de stress."
    if mesuree:
        return txt + (f"{n_stress} jour(s) de stress : l'irrigation réellement apportée n'a pas suffi "
                      f"à garder le sol sous le seuil.")
    return txt + f"{n_stress} jour(s) de stress, juste avant chaque apport."


def synth_week(prev: dict, seuil: float) -> str:
    p50, p10, p_day = prev["p50"], prev["p10"], prev["p_stress_jour"]
    jours = pd.to_datetime(prev["dates"])
    txt = (f"Avec le volume recommandé, la réserve médiane passe de {fr(p50[0], 1)} mm lundi "
           f"à {fr(p50[-1], 1)} mm dimanche. ")
    first = next((i for i, v in enumerate(p10) if v < 0), None)
    if first is None:
        txt += "Même dans les 10 % de scénarios les plus secs, la culture ne passe pas sous le seuil de stress."
    else:
        txt += (f"Dans les 10 % de scénarios les plus secs, le stress apparaît à partir du "
                f"{jours[first]:%d/%m}. ")
    txt += f" Le risque le plus fort est le dernier jour : {fr(max(p_day) * 100)} %."
    return txt.replace("  ", " ")


def synth_options(options: list[dict], reco: dict, seuil: float) -> str:
    o = pd.DataFrame(options).sort_values("volume_m3_ha")
    zero = o[o.volume_m3_ha == o.volume_m3_ha.min()].iloc[0]
    sure = o[o.p_stress <= 0.01]
    txt = (f"Sans irrigation ({int(zero.volume_m3_ha)} m³/ha), le risque de stress est de "
           f"{fr(zero.p_stress * 100)} %. Le volume recommandé, {reco['volume_m3_ha']} m³/ha, "
           f"le ramène à {fr(reco['p_stress'] * 100)} % (seuil accepté : {fr(seuil * 100)} %). ")
    if not sure.empty:
        txt += (f"Il faudrait {int(sure.volume_m3_ha.min())} m³/ha pour un risque quasi nul (≤ 1 %). ")
    spread = (o.marge_moy.max() - o.marge_moy.min()) / abs(o.marge_moy.max()) * 100
    txt += f"La marge moyenne varie de seulement {fr(spread, 1)} % entre les volumes testés."
    return txt


def synth_forecast(weeks: list[dict]) -> str:
    if not weeks:
        return "La saison se termine cette semaine."
    tot = sum(w["irrigation_p50_m3_ha"] for w in weeks)
    lo = sum(w["irrigation_p10_m3_ha"] for w in weeks)
    hi = sum(w["irrigation_p90_m3_ha"] for w in weeks)
    peak = max(weeks, key=lambda w: w["irrigation_p50_m3_ha"])
    risky = max(weeks, key=lambda w: w["p_stress"])
    if tot == 0:
        txt = (f"Sur les {len(weeks)} prochaines semaines, aucune irrigation n'est nécessaire dans le "
               f"scénario médian : la pluie et la réserve du sol suffisent. Dans les 10 % de scénarios "
               f"les plus secs, il faudrait jusqu'à {fr(hi)} m³/ha. ")
    else:
        txt = (f"Sur les {len(weeks)} prochaines semaines, il faut prévoir environ {fr(tot)} m³/ha "
               f"(entre {fr(lo)} et {fr(hi)} m³/ha selon la météo). "
               f"La semaine la plus chargée est la semaine {peak['semaine']} "
               f"({fr(peak['irrigation_p50_m3_ha'])} m³/ha en médiane). ")
    if risky["p_stress"] < 0.005:
        return txt + "Aucun risque de stress avec cette conduite."
    txt += (f"Le risque de stress le plus élevé est en semaine {risky['semaine']} "
            f"({fr(risky['p_stress'] * 100)} %).")
    return txt


def synth_margin(margins, econ_price_cv: float) -> str:
    m = np.asarray(margins, float)
    neg = (m < 0).mean() * 100
    txt = (f"Marge moyenne : {fr(m.mean())} DH/ha. Dans 90 % des scénarios, elle est comprise entre "
           f"{fr(np.percentile(m, 5))} et {fr(np.percentile(m, 95))} DH/ha. ")
    txt += (f"Probabilité de perte : {fr(neg)} %. " if neg >= 0.5 else "Le risque de perte est quasi nul. ")
    txt += (f"L'écart vient surtout du prix de vente (variabilité de {fr(econ_price_cv * 100)} %), "
            "pas de l'irrigation.")
    return txt


def synth_policy(rows: list[dict], culture: str) -> str:
    total = sum(r["volume_stade_m3_ha"] for r in rows)
    peak = max(rows, key=lambda r: r["volume_semaine_m3_ha"])
    txt = (f"Règle : irriguer dès que le déficit du sol atteint le seuil du stade, et apporter la dose "
           f"indiquée (goutte-à-goutte). Sur une saison type, la {culture} demande environ "
           f"{fr(total)} m³/ha. ")
    txt += (f"La période critique est la {peak['stade'].lower()} : environ "
            f"{fr(peak['volume_semaine_m3_ha'])} m³/ha par semaine")
    if peak["intervalle_j"]:
        txt += f", un apport tous les {peak['intervalle_j']} jours environ"
    return txt + "."
