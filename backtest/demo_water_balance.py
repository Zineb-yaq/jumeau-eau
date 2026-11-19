"""
Démo du jumeau : une saison de tomate 2022 à Meknès, 3 stratégies simples.

    python -m backtest.demo_water_balance
    python -m backtest.demo_water_balance --culture oignon --semis 2021-04-01
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.water_balance import CROPS, Soil, kc_curve, relative_yield, root_depth_curve, step

DATA = Path(__file__).resolve().parents[1] / "data" / "meteo_meknes_2015_2024.csv"


def run(policy, et0, rain, crop, soil, mondays):
    kc, zr = kc_curve(crop), root_depth_curve(crop)
    dr, raw_prev = 0.0, 0.0
    log = {"irr": [], "eta": [], "etc": [], "stress": [], "dr": []}
    for t in range(len(et0)):
        irr = policy(t, dr, raw_prev, soil.available_water * zr[t], mondays[t])
        res = step(dr, et0[t], rain[t], irr, kc[t], zr[t], crop, soil)
        dr, raw_prev = float(res["dr"]), float(res["raw"])
        for k, v in (("irr", irr), ("eta", res["eta"]), ("etc", res["etc"]),
                     ("stress", res["stress"]), ("dr", dr)):
            log[k].append(float(v))
    return {k: np.array(v) for k, v in log.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--culture", default="tomate", choices=list(CROPS))
    ap.add_argument("--semis", default="2022-04-15")
    ap.add_argument("--csv", default=str(DATA))
    args = ap.parse_args()

    crop, soil = CROPS[args.culture], Soil()
    meteo = pd.read_csv(args.csv, parse_dates=["date"]).set_index("date")
    saison = meteo.loc[args.semis:].iloc[:crop.season_length]
    et0 = saison["et0_fao_evapotranspiration"].to_numpy()
    rain = saison["precipitation_sum"].to_numpy()
    mondays = (saison.index.day_of_week == 0)

    strategies = {
        "Sans irrigation": lambda t, dr, raw, taw, mon: 0.0,
        "Calendrier fixe (40 mm/lundi)": lambda t, dr, raw, taw, mon: 40.0 if mon else 0.0,
        "Seuil (remplir si Dr > 80 % RAW)": lambda t, dr, raw, taw, mon: dr if dr > 0.8 * raw > 0 else 0.0,
    }

    rows = []
    for name, pol in strategies.items():
        r = run(pol, et0, rain, crop, soil, mondays)
        rows.append({
            "Stratégie": name,
            "Eau (m³/ha)": round(r["irr"].sum() * 10),
            "Jours de stress": int(r["stress"].sum()),
            "Rendement relatif": round(float(relative_yield(r["eta"].sum(), r["etc"].sum(), crop.ky)), 3),
        })

    print(f"\n{crop.name} | semis {args.semis} | {crop.season_length} jours | "
          f"pluie {rain.sum():.0f} mm | ET0 {et0.sum():.0f} mm\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
