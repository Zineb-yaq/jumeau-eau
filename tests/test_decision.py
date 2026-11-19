import time

import numpy as np
import pandas as pd
import pytest

from engine.decision import choose, evaluate_week
from engine.economics import ECONOMICS, Economics, margin
from engine.et0 import et0_daily, extraterrestrial_radiation, sat_vapour_pressure, wind_10m_to_2m
from engine.scenarios import concat, from_ensemble, from_history, sample_prices
from engine.water_balance import CROPS
from ingestion.open_meteo_ensemble import daily_et0_rain, members_frame

TOMATE = CROPS["tomate"]
ECO = ECONOMICS["tomate"]
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ ET0
def test_et0_exemple_18_fao56():
    """FAO-56, exemple 18 (Bruxelles, 6 juillet) : ET0 = 3,9 mm/jour."""
    ea = (sat_vapour_pressure(12.3) * 84 + sat_vapour_pressure(21.5) * 63) / 200
    ra = extraterrestrial_radiation(50.8, 187)
    assert ra == pytest.approx(41.09, abs=0.1)
    et0 = et0_daily(21.5, 12.3, ea, 2.078, 22.07, ra, 100)
    assert et0 == pytest.approx(3.9, abs=0.1)


def test_vent_10m_vers_2m():
    assert wind_10m_to_2m(10 / 3.6) == pytest.approx(2.078, abs=0.01)


# ------------------------------------------------------------------ scénarios
def _history():
    dates = pd.date_range("2015-01-01", "2024-12-31", freq="D")
    return pd.DataFrame({"date": dates,
                         "et0_fao_evapotranspiration": dates.year.to_numpy() - 2010.0,
                         "precipitation_sum": np.zeros(len(dates))})


def test_historique_forme_et_annee_exclue():
    s = from_history(_history(), "2022-07-01", 30, 500, RNG, exclude_year=2022)
    assert s.shape == (500, 30)
    assert not np.any(s.et0 == 12.0)            # 12 = 2022 − 2010 : jamais tiré


def test_prix_lognormaux():
    p = sample_prices(2.5, 0.35, 200_000, RNG)
    assert p.mean() == pytest.approx(2.5, rel=0.01)
    assert p.std() / p.mean() == pytest.approx(0.35, rel=0.03)
    assert p.min() > 0


def test_ensemble_puis_historique():
    ens = from_ensemble(np.ones((50, 15)), np.zeros((50, 15)), 1000, RNG)
    hist = from_history(_history(), "2022-07-16", 20, 1000, RNG)
    s = concat(ens, hist)
    assert s.shape == (1000, 35)


# ------------------------------------------------------------------ décision
def _scenarios(et0, rain, n=1000, days=60):
    return np.full((n, days), et0), np.full((n, days), rain), sample_prices(2.5, 0.35, n, RNG)


def test_plus_d_eau_moins_de_stress():
    et0, rain, prices = _scenarios(7.0, 0.0)
    r = evaluate_week(et0, rain, prices, TOMATE, ECO, dr0=40, day0=90)
    assert r["p_stress"].is_monotonic_decreasing
    assert r.loc[0, "p_stress"] == 1.0           # 0 m³/ha par forte chaleur : stress certain


def test_semaine_pluvieuse_pas_d_irrigation():
    et0, rain, prices = _scenarios(3.0, 15.0)
    r = evaluate_week(et0, rain, prices, TOMATE, ECO, dr0=0, day0=90)
    assert choose(r)["volume_m3_ha"] == 0


def test_regle_de_choix():
    r = pd.DataFrame({"volume_m3_ha": [0, 150, 250, 350],
                      "p_stress": [0.9, 0.4, 0.15, 0.05],
                      "marge_moy": [10_000, 50_000, 80_000, 80_500]})
    assert choose(r)["volume_m3_ha"] == 250      # 350 ne gagne que 0,6 % : on économise l'eau
    r2 = r.assign(p_stress=[0.9, 0.8, 0.7, 0.6])
    assert choose(r2)["volume_m3_ha"] == 350     # aucune option sous 20 % : le moins risqué


def test_eau_chere_reduit_le_volume():
    et0, rain, prices = _scenarios(5.0, 0.0)
    cheap = evaluate_week(et0, rain, prices, TOMATE, ECO, dr0=20, day0=90)
    dear = evaluate_week(et0, rain, prices, TOMATE,
                         Economics(70, 2.5, 0.35, 200.0, 60_000), dr0=20, day0=90)
    assert choose(dear, max_p_stress=1.0)["volume_m3_ha"] <= choose(cheap, max_p_stress=1.0)["volume_m3_ha"]


def test_marge():
    assert margin(1.0, 2.5, 7000, ECO) == pytest.approx(70_000 * 2.5 - 7000 - 60_000)


def test_temps_de_calcul_sous_2_secondes():
    rng = np.random.default_rng(1)
    et0 = rng.uniform(4, 8, (1000, 120))
    rain = np.where(rng.random((1000, 120)) < 0.05, rng.uniform(1, 20, (1000, 120)), 0)
    t = time.perf_counter()
    evaluate_week(et0, rain, sample_prices(2.5, 0.35, 1000, rng), TOMATE, ECO, dr0=30, day0=25)
    assert time.perf_counter() - t < 2.0


# ------------------------------------------------------------------ connecteur (hors ligne)
def test_lecture_reponse_ensemble():
    hours = pd.date_range("2026-07-01", periods=48, freq="h")
    base = {"temperature_2m": 25 + 8 * np.sin(np.arange(48) / 24 * 2 * np.pi),
            "relative_humidity_2m": np.full(48, 40.0), "wind_speed_10m": np.full(48, 12.0),
            "shortwave_radiation": np.clip(800 * np.sin((np.arange(48) % 24 - 6) / 12 * np.pi), 0, None),
            "precipitation": np.zeros(48)}
    hourly = {"time": [h.isoformat() for h in hours]}
    for v, arr in base.items():
        hourly[v] = list(arr)
        hourly[f"{v}_member01"] = list(arr)
    et0, rain, dates = daily_et0_rain(members_frame({"hourly": hourly}))
    assert et0.shape == (2, 2)
    assert np.all((et0 > 3) & (et0 < 10))


# ------------------------------------------------------------------ mode automatique
from engine.decision import auto_options, recommend, weekly_need_m3_ha  # noqa: E402


def test_besoin_de_la_semaine():
    et0, rain = np.full((100, 30), 5.0), np.zeros((100, 30))
    kc_mid = TOMATE.kc_mid
    need = weekly_need_m3_ha(et0, rain, TOMATE, dr0=20, day0=90)   # jour 90 = mi-saison
    assert need == pytest.approx((20 + kc_mid * 5 * 7) * 10)


def test_menu_automatique():
    assert auto_options(400) == [0, 100, 200, 300, 400, 500, 600]
    assert auto_options(0) == [0, 10, 20, 40, 50, 60, 80]           # minimum de 50 m³/ha comme base


def test_recommandation_auto_semaine_pluvieuse():
    et0, rain, prices = _scenarios(3.0, 15.0)
    best, table, need = recommend(et0, rain, prices, TOMATE, ECO, dr0=0, day0=90)
    assert best["volume_m3_ha"] == 0


def test_recommandation_auto_respecte_le_seuil_de_risque():
    rng = np.random.default_rng(3)
    et0 = rng.uniform(5, 8, (1000, 60))
    rain = np.zeros((1000, 60))
    prices = sample_prices(2.5, 0.35, 1000, rng)
    best, table, _ = recommend(et0, rain, prices, TOMATE, ECO, dr0=40, day0=90, max_p_stress=0.2)
    assert best["p_stress"] <= 0.2
    plus_petits = table[table["volume_m3_ha"] < best["volume_m3_ha"]]
    assert (plus_petits["p_stress"] > 0.2).all()                     # aucun volume plus petit n'est assez sûr
