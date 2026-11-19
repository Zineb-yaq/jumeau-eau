"""
Démo : la recommandation d'irrigation d'un lundi donné, en mode backtest.

    python -m backtest.demo_recommandation
    python -m backtest.demo_recommandation --culture oignon --semis 2021-04-01 --lundi 2021-06-07

En backtest, les « prévisions » sont remplacées par des scénarios tirés des AUTRES années
de l'historique (l'année testée est exclue pour ne pas voir le futur).
En production, les 15 premiers jours viennent des prévisions d'ensemble Open-Meteo.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engine.decision import choose, evaluate_week, recommend
from engine.economics import ECONOMICS
from engine.scenarios import from_history, sample_prices
from engine.water_balance import CROPS, Soil, simulate

DATA = Path(__file__).resolve().parents[1] / "data" / "meteo_meknes_2015_2024.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--culture", default="tomate", choices=list(CROPS))
    ap.add_argument("--semis", default="2022-04-15")
    ap.add_argument("--lundi", default="2022-07-04")
    ap.add_argument("--scenarios", type=int, default=1000)
    ap.add_argument("--seuil-stress", type=float, default=0.20)
    ap.add_argument("--volumes", default=None,
                    help="volumes à tester (m³/ha, séparés par des virgules). Sans cette option, "
                         "le modèle calcule lui-même les volumes à tester.")
    args = ap.parse_args()

    crop, econ, soil = CROPS[args.culture], ECONOMICS[args.culture], Soil()
    rng = np.random.default_rng(42)
    meteo = pd.read_csv(DATA, parse_dates=["date"])
    semis, lundi = pd.Timestamp(args.semis), pd.Timestamp(args.lundi)
    day0 = (lundi - semis).days
    n_rest = crop.season_length - day0
    if not 0 <= day0 < crop.season_length:
        raise SystemExit("Le lundi doit tomber pendant la saison de la culture.")

    # 1. Passé : du semis au dimanche, avec la météo observée et une irrigation au seuil
    passe = meteo[(meteo.date >= semis) & (meteo.date < lundi)]
    et0_p = passe.et0_fao_evapotranspiration.to_numpy()
    rain_p = passe.precipitation_sum.to_numpy()
    dr, eta_p, etc_p, water_p = 0.0, 0.0, 0.0, 0.0
    for t in range(len(passe)):                         # irrigation passée : remplir si stress proche
        r = simulate(et0_p[t:t + 1], rain_p[t:t + 1], 0.0, crop, soil, dr0=dr, day0=t)
        if r["dr"][0] > r["raw"][0]:
            water_p += r["dr"][0] * 10
            r = simulate(et0_p[t:t + 1], rain_p[t:t + 1], r["dr"][:1], crop, soil, dr0=dr, day0=t)
        dr, eta_p, etc_p = float(r["dr"][0]), eta_p + r["eta"][0], etc_p + r["etc"][0]

    # 2. Scénarios : météo des autres années + prix
    t0 = time.perf_counter()
    sc = from_history(meteo, lundi, n_rest, args.scenarios, rng, exclude_year=lundi.year)
    prices = sample_prices(econ.price_mean_dh_kg, econ.price_cv, args.scenarios, rng)

    # 3. Évaluation des 4 volumes et choix
    past = dict(past_eta_mm=eta_p, past_etc_mm=etc_p, past_water_m3_ha=water_p)
    if args.volumes:
        res = evaluate_week(sc.et0, sc.rain, prices, crop, econ, soil, dr0=dr, day0=day0,
                            options=[int(v) for v in args.volumes.split(",")], **past)
        best, need = choose(res, max_p_stress=args.seuil_stress), None
    else:
        best, res, need = recommend(sc.et0, sc.rain, prices, crop, econ, soil, dr0=dr, day0=day0,
                                    max_p_stress=args.seuil_stress, **past)
    dt = time.perf_counter() - t0

    # 4. Affichage
    print(f"\n{crop.name} | semis {semis:%d/%m/%Y} | semaine du {lundi:%d/%m/%Y} "
          f"(jour {day0} sur {crop.season_length})")
    print(f"Déficit du sol aujourd'hui : {dr:.1f} mm | {args.scenarios} scénarios | calcul {dt:.2f} s")
    if need is not None:
        print(f"Mode automatique : besoin prévu de la semaine ≈ {need:.0f} m³/ha, "
              f"{len(res)} volumes testés")
    print()
    show = res.assign(
        p_stress=lambda d: (d.p_stress * 100).round(0).astype(int).astype(str) + " %",
        jours_stress=lambda d: d.jours_stress.round(1),
        eau_saison_m3_ha=lambda d: d.eau_saison_m3_ha.round(-1).astype(int),
        marge_moy=lambda d: d.marge_moy.round(-2).astype(int),
        marge_p5=lambda d: d.marge_p5.round(-2).astype(int),
    )[["volume_m3_ha", "p_stress", "jours_stress", "eau_saison_m3_ha", "marge_moy", "marge_p5"]]
    show.columns = ["Volume (m³/ha)", "P(stress)", "Jours stress", "Eau saison (m³/ha)",
                    "Marge moy. (DH/ha)", "Marge 5 % pires (DH/ha)"]
    print(show.to_string(index=False))
    v = int(best["volume_m3_ha"])
    print(f"\n➡  Recommandation : {'ne pas irriguer' if v == 0 else f'irriguer {v} m³/ha'} cette semaine"
          f" (P(stress) = {best['p_stress']:.0%})")
    print("   Marges calculées avec des paramètres économiques PROVISOIRES (engine/economics.py).")


if __name__ == "__main__":
    main()
