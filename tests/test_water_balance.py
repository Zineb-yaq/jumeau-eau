import numpy as np
import pytest

from engine.water_balance import (CROPS, Soil, adjusted_p, kc_curve, relative_yield,
                                  root_depth_curve, simulate, step)

TOMATE = CROPS["tomate"]
SOL = Soil()


def test_kc_curve_forme_et_valeurs():
    kc = kc_curve(TOMATE)
    assert len(kc) == TOMATE.season_length == 145
    assert kc[0] == pytest.approx(0.6)                                   # stade initial
    assert kc[TOMATE.l_ini + TOMATE.l_dev] == pytest.approx(1.15)        # mi-saison
    assert kc[-1] == pytest.approx(0.8)                                  # fin de saison
    assert np.all(np.diff(kc[:TOMATE.l_ini + TOMATE.l_dev]) >= 0)        # monte pendant le dev


def test_profondeur_racinaire_croissante_puis_constante():
    zr = root_depth_curve(TOMATE)
    assert zr[0] == pytest.approx(TOMATE.zr_min)
    assert zr[-1] == pytest.approx(TOMATE.zr_max)
    assert np.all(np.diff(zr) >= 0)


def test_p_ajuste_baisse_par_temps_chaud():
    assert adjusted_p(0.40, np.array(5.0)) == pytest.approx(0.40)
    assert adjusted_p(0.40, np.array(8.0)) == pytest.approx(0.28)


def test_sans_eau_le_stress_apparait():
    n = 30
    res = simulate(np.full(n, 6.0), np.zeros(n), np.zeros(n), TOMATE, SOL, dr0=0, day0=80)
    assert res["stress"].any()
    assert res["dr"][-1] > res["dr"][0]


def test_ks_vaut_1_sous_le_seuil():
    res = step(dr_prev=5.0, et0=5.0, rain=0, irrigation=0, kc=1.0, zr=1.0, crop=TOMATE, soil=SOL)
    assert res["ks"] == pytest.approx(1.0)
    assert res["eta"] == pytest.approx(5.0)


def test_ks_baisse_au_dela_du_seuil():
    # TAW = 200 mm, p = 0.40 -> RAW = 80 mm ; Dr = 140 -> Ks = 60 / 120 = 0.5
    res = step(dr_prev=140.0, et0=5.0, rain=0, irrigation=0, kc=1.0, zr=1.0, crop=TOMATE, soil=SOL)
    assert res["ks"] == pytest.approx(0.5)


def test_grosse_irrigation_remplit_le_sol_et_percole():
    res = step(dr_prev=30.0, et0=5.0, rain=0, irrigation=60.0, kc=1.0, zr=1.0, crop=TOMATE, soil=SOL)
    assert res["dr"] == pytest.approx(0.0)
    assert res["dp"] == pytest.approx(25.0)          # 60 − 30 − 5


def test_bilan_ferme_sur_une_saison():
    rng = np.random.default_rng(0)
    n = TOMATE.season_length
    et0 = rng.uniform(2, 8, n)
    rain = np.where(rng.random(n) < 0.1, rng.uniform(1, 30, n), 0.0)
    irr = np.where(np.arange(n) % 7 == 0, 25.0, 0.0)
    dr0 = 10.0
    res = simulate(et0, rain, irr, TOMATE, SOL, dr0=dr0)
    entree = rain.sum() + irr.sum()
    sortie = res["eta"].sum() + res["dp"].sum()
    assert res["dr"][-1] - dr0 == pytest.approx(sortie - entree, abs=1e-6)


def test_vectorise_egal_scenario_unique():
    rng = np.random.default_rng(1)
    et0 = rng.uniform(3, 8, (1000, 7))
    rain = rng.uniform(0, 5, (1000, 7))
    vec = simulate(et0, rain, 0.0, TOMATE, SOL, dr0=20, day0=90)
    one = simulate(et0[42], rain[42], 0.0, TOMATE, SOL, dr0=20, day0=90)
    np.testing.assert_allclose(vec["dr"][42], one["dr"])
    assert vec["dr"].shape == (1000, 7)


def test_rendement_relatif():
    assert relative_yield(500.0, 500.0, 1.05) == pytest.approx(1.0)
    assert relative_yield(400.0, 500.0, 1.05) == pytest.approx(1 - 1.05 * 0.2)
    assert relative_yield(0.0, 500.0, 1.1) == pytest.approx(0.0)
