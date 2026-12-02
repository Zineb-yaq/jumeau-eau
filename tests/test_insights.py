import numpy as np
import pandas as pd

from engine.decision import simulate_season_rest
from engine.insights import (forecast_weeks, irrigation_policy, season_history, synth_forecast,
                             synth_history)
from engine.water_balance import CROPS, Soil

TOMATE, OIGNON, SOL = CROPS["tomate"], CROPS["oignon"], Soil()


def _daily(et0=6.0, rain=0.0, start="2015-01-01", end="2024-12-31"):
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame({"date": dates, "et0_fao_evapotranspiration": np.full(len(dates), et0),
                         "precipitation_sum": np.full(len(dates), rain)})


def test_historique_une_ligne_par_jour_et_irrigation_sans_stress():
    semis, lundi = pd.Timestamp("2022-04-15"), pd.Timestamp("2022-07-04")
    h = season_history(_daily(), TOMATE, SOL, semis, lundi)
    assert len(h) == (lundi - semis).days
    assert h.irrigation_mm.sum() > 0
    assert not h.stress.any()                        # le sol est rempli le jour où il atteint le seuil
    assert "jours" in synth_history(h)


def test_historique_vide_le_jour_du_semis():
    h = season_history(_daily(), TOMATE, SOL, pd.Timestamp("2022-04-15"), pd.Timestamp("2022-04-15"))
    assert h.empty
    assert "pas encore" in synth_history(h)


def test_anticipation_evite_le_stress_meme_pour_l_oignon():
    n = 60
    et0, rain = np.full((50, n), 7.0), np.zeros((50, n))
    base = simulate_season_rest(et0, rain, None, OIGNON, SOL, 0.0, 40, daily=True)
    anticipe = simulate_season_rest(et0, rain, None, OIGNON, SOL, 0.0, 40, daily=True, anticipate=True)
    assert base["stress_daily"].any()
    assert not anticipe["stress_daily"].any()


def test_prevision_4_semaines():
    et0, rain = np.full((100, 60), 6.0), np.zeros((100, 60))
    w = forecast_weeks(et0, rain, 300, TOMATE, SOL, 10.0, 80, pd.Timestamp("2022-07-04"))
    assert [x["semaine"] for x in w] == [1, 2, 3, 4]
    assert w[0]["irrigation_p50_m3_ha"] == 300 and w[0]["fixe"]
    assert all(x["irrigation_p10_m3_ha"] <= x["irrigation_p50_m3_ha"] <= x["irrigation_p90_m3_ha"] for x in w)
    assert all(x["p_stress"] == 0 for x in w[1:])
    assert "m³/ha" in synth_forecast(w)


def test_prevision_coupee_en_fin_de_saison():
    et0, rain = np.full((20, 10), 6.0), np.zeros((20, 10))
    w = forecast_weeks(et0, rain, 0, TOMATE, SOL, 0.0, 135, pd.Timestamp("2022-09-01"))
    assert len(w) == 2 and w[1]["jours"] == 3


def test_semaines_pluvieuses_pas_d_irrigation():
    et0, rain = np.full((20, 28), 2.0), np.full((20, 28), 10.0)
    w = forecast_weeks(et0, rain, 0, TOMATE, SOL, 0.0, 60, pd.Timestamp("2022-06-13"))
    assert sum(x["irrigation_p90_m3_ha"] for x in w) == 0
    assert "aucune irrigation" in synth_forecast(w)


def test_politique_quatre_stades_et_bilan_de_saison():
    rows = irrigation_policy(_daily(), TOMATE, SOL, pd.Timestamp("2022-04-15"), n_scenarios=50)
    assert [r["stade"] for r in rows] == ["Initial", "Développement", "Mi-saison", "Arrière-saison"]
    assert sum(r["jours"] for r in rows) == TOMATE.season_length
    assert all(r["p_stress"] == 0 for r in rows)
    # Sans pluie, l'eau apportée = la consommation de la saison, au déficit final près (≤ RAW)
    etc_saison = sum(r["etc_mm_j"] * r["jours"] for r in rows) * 10
    assert etc_saison - 1000 <= sum(r["volume_stade_m3_ha"] for r in rows) <= etc_saison + 100
    assert rows[0]["volume_semaine_m3_ha"] < min(r["volume_semaine_m3_ha"] for r in rows[1:])
