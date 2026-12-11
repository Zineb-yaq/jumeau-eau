import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from engine.capteurs import Observations, couches, deficit_mesure, observations_journalieres
from engine.insights import season_history
from engine.service import weekly_recommendation
from engine.water_balance import CROPS, Soil
from iot.abonne import Tampon
from iot.contrat import Mesure, decoder, encoder, topic
from iot.simulateur import mesures, saison_reelle
from iot.stockage import dernieres, enregistrer, lire, moteur

TOMATE, SOL = CROPS["tomate"], Soil()
SEMIS, LUNDI = pd.Timestamp("2022-04-15"), pd.Timestamp("2022-07-04")


def _daily(et0=6.0, rain=0.0, start="2015-01-01", end="2024-12-31"):
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame({"date": dates, "et0_fao_evapotranspiration": np.full(len(dates), et0),
                         "precipitation_sum": np.full(len(dates), rain)})


def _mesure(**kw):
    m = dict(parcelle="p1", capteur="sol_20cm", time_utc=datetime(2022, 7, 1, 8), valeur=0.25,
             unite="m3/m3", batterie=3.9)
    m.update(kw)
    return Mesure(**m)


# --------------------------------------------------------------------------- contrat MQTT
def test_aller_retour_message():
    m = _mesure()
    assert decoder(topic("p1", "sol_20cm"), encoder(m)) == m


def test_heure_convertie_en_utc():
    m = decoder("jumeau/p1/pluvio/mesure", json.dumps({"ts": "2022-07-01T10:00:00+01:00", "valeur": 2}))
    assert m.time_utc == datetime(2022, 7, 1, 9) and m.unite == "mm"


@pytest.mark.parametrize("topic_, payload", [
    ("jumeau/p1/sol_20cm/mesure", '{"ts": "2022-07-01T08:00:00Z", "valeur": 0.9}'),       # hors bornes
    ("jumeau/p1/sol_20cm/mesure", '{"ts": "2022-07-01T08:00:00Z", "valeur": 0.2, "unite": "%"}'),
    ("jumeau/p1/sol_20cm/mesure", '{"ts": "2022-07-01T08:00:00", "valeur": 0.2}'),         # sans fuseau
    ("jumeau/p1/thermo/mesure", '{"ts": "2022-07-01T08:00:00Z", "valeur": 20}'),           # capteur inconnu
    ("jumeau/p1/compteur/mesure", '{"ts": "2022-07-01T08:00:00Z", "valeur": -1}'),
    ("jumeau/p1/sol_20cm", '{"ts": "2022-07-01T08:00:00Z", "valeur": 0.2}'),
    ("jumeau/p1/sol_20cm/mesure", "pas du json"),
    ("jumeau/p1/sol_20cm/mesure", '{"valeur": 0.2}'),
])
def test_messages_invalides_rejetes(topic_, payload):
    with pytest.raises(ValueError):
        decoder(topic_, payload)


# --------------------------------------------------------------------------- stockage
def test_stockage_ignore_les_doublons(tmp_path):
    e = moteur(f"sqlite:///{tmp_path / 'c.sqlite'}")
    a = _mesure()
    b = _mesure(capteur="compteur", valeur=12.0, unite="m3", time_utc=datetime(2022, 7, 1, 9))
    enregistrer([a, b], e)
    enregistrer([a], e)                                             # QoS 1 : message reçu deux fois
    df = lire("p1", e=e)
    assert len(df) == 2
    assert set(dernieres("p1", e=e).capteur) == {"sol_20cm", "compteur"}
    assert lire("p1", debut_utc="2022-07-01 08:30", e=e).capteur.tolist() == ["compteur"]


def test_abonne_rejette_sans_bloquer():
    ecrit = []
    t = Tampon(ecrit.extend, taille=2)
    t.recevoir("jumeau/p1/sol_20cm/mesure", encoder(_mesure()).encode())
    t.recevoir("jumeau/p1/sol_20cm/mesure", b"n'importe quoi")
    t.recevoir("jumeau/p1/sol_50cm/mesure", encoder(_mesure(capteur="sol_50cm")).encode())
    assert len(ecrit) == 2 and t.n_rejet == 1


def test_abonne_garde_le_lot_si_la_base_tombe():
    def panne(lot):
        raise ConnectionError
    t = Tampon(panne, taille=1)
    t.recevoir("jumeau/p1/sol_20cm/mesure", encoder(_mesure()).encode())
    assert len(t._lot) == 1


# --------------------------------------------------------------------------- θ → Dr
def test_couches_coupees_a_la_zone_racinaire():
    assert couches([20, 50], 1.0) == pytest.approx([0.35, 0.65])
    assert couches([50, 20], 1.0) == pytest.approx([0.65, 0.35])   # ordre des sondes indifférent
    assert couches([20, 50], 0.3) == pytest.approx([0.30, 0.0])    # racines au-dessus de la 2e sonde


def test_deficit_mesure():
    assert deficit_mesure({20: SOL.theta_fc, 50: SOL.theta_fc}, 1.0, SOL) == 0.0
    assert deficit_mesure({20: 0.24, 50: 0.34}, 1.0, SOL) == pytest.approx(1000 * 0.10 * 0.35)
    assert deficit_mesure({20: 0.0, 50: 0.0}, 1.0, SOL) == pytest.approx(SOL.available_water)  # borné à TAW
    assert deficit_mesure({20: 0.40}, 0.5, SOL) == 0.0                                          # sol saturé


def test_observations_journalieres():
    df = pd.DataFrame([
        # 01/07 en heure locale (UTC+1) : la médiane des 3 dernières mesures fait foi
        dict(capteur="sol_20cm", time_utc="2022-07-01 18:00", valeur=0.10),
        dict(capteur="sol_20cm", time_utc="2022-07-01 20:00", valeur=0.24),
        dict(capteur="sol_20cm", time_utc="2022-07-01 21:00", valeur=0.24),
        dict(capteur="sol_20cm", time_utc="2022-07-01 22:00", valeur=0.30),
        dict(capteur="sol_20cm", time_utc="2022-07-01 23:30", valeur=0.0),   # déjà le 02/07 en local
        dict(capteur="compteur", time_utc="2022-07-01 05:00", valeur=150.0),
        dict(capteur="compteur", time_utc="2022-07-01 15:00", valeur=50.0),
        dict(capteur="pluvio", time_utc="2022-07-01 22:00", valeur=3.0),
    ])
    df["time_utc"] = pd.to_datetime(df["time_utc"])
    obs = observations_journalieres(df, TOMATE, SOL, SEMIS, "p1")
    j = pd.Timestamp("2022-07-01")
    zr = TOMATE.zr_max                                               # J77 : racines au maximum
    assert obs.dr_mm[j] == pytest.approx(1000 * (SOL.theta_fc - 0.24) * zr)
    assert obs.irrigation_mm[j] == pytest.approx(20.0)              # 200 m³ sur 1 ha
    assert obs.pluie_mm[j] == 3.0
    assert pd.Timestamp("2022-07-02") in obs.dr_mm.index


# --------------------------------------------------------------------------- assimilation
def test_sans_capteur_rien_ne_change():
    a = season_history(_daily(), TOMATE, SOL, SEMIS, LUNDI)
    b = season_history(_daily(), TOMATE, SOL, SEMIS, LUNDI, Observations())
    pd.testing.assert_frame_equal(a, b)
    assert a.dr_mesure.isna().all() and not a.irrigation_mesuree.any()


def test_compteur_remplace_irrigation_supposee():
    jours = pd.date_range(SEMIS, LUNDI - pd.Timedelta(days=1))
    obs = Observations(irrigation_mm=pd.Series(0.0, index=jours))   # l'agriculteur n'a rien apporté
    h = season_history(_daily(), TOMATE, SOL, SEMIS, LUNDI, obs)
    assert h.irrigation_mm.sum() == 0 and h.irrigation_mesuree.all()
    assert h.stress.any()                                           # le sol a donc séché


def test_recalage_sur_la_mesure():
    from engine.capteurs import GAIN_RECALAGE
    veille = LUNDI - pd.Timedelta(days=1)
    h = season_history(_daily(), TOMATE, SOL, SEMIS, LUNDI, Observations(dr_mm=pd.Series({veille: 90.0})))
    d = h.iloc[-1]
    assert d.dr == pytest.approx(d.dr_modele + GAIN_RECALAGE * (90.0 - d.dr_modele))


def test_capteurs_rapprochent_le_jumeau_de_la_realite():
    daily = _daily(et0=5.0)
    verite = saison_reelle(daily, TOMATE, SOL, SEMIS, LUNDI, biais_et0=1.3)
    df = pd.DataFrame([vars(m) for m in mesures(verite, SOL, seed=1)])
    obs = observations_journalieres(df, TOMATE, SOL, SEMIS, "p1")
    sans = season_history(daily, TOMATE, SOL, SEMIS, LUNDI)
    avec = season_history(daily, TOMATE, SOL, SEMIS, LUNDI, obs)
    vrai = verite.dr.to_numpy()
    err_sans = np.abs(sans.dr.to_numpy() - vrai).mean()
    err_avec = np.abs(avec.dr.to_numpy() - vrai).mean()
    assert err_avec < 3.0 < err_sans
    assert avec.irrigation_mm.sum() == pytest.approx(verite.irrigation_mm.sum())


def test_parcelle_sans_mesure_pour_cette_saison(monkeypatch):
    """Capteurs activés mais aucune mesure sur la période : même résultat que sans capteur, pas d'erreur."""
    import iot.stockage
    vide = pd.DataFrame(columns=["parcelle", "capteur", "time_utc", "valeur", "unite", "batterie"])
    monkeypatch.setattr(iot.stockage, "lire", lambda *a, **k: vide)
    daily = _daily()
    oignon = pd.Timestamp("2021-04-01"), pd.Timestamp("2021-06-07")
    r = weekly_recommendation("oignon", *oignon, n_scenarios=200, daily=daily, parcelle="p1")
    sans = weekly_recommendation("oignon", *oignon, n_scenarios=200, daily=daily)
    assert not r["capteurs"]["utilises"]
    assert r["deficit_sol_mm"] == sans["deficit_sol_mm"]


def test_recommandation_avec_capteurs():
    daily = _daily()
    verite = saison_reelle(daily, TOMATE, SOL, SEMIS, LUNDI)
    obs = observations_journalieres(pd.DataFrame([vars(m) for m in mesures(verite, SOL)]),
                                    TOMATE, SOL, SEMIS, "p1")
    obs.dr_mm = obs.dr_mm[obs.dr_mm.index < LUNDI]
    r = weekly_recommendation("tomate", SEMIS, LUNDI, n_scenarios=200, daily=daily, parcelle="p1", obs=obs)
    c = r["capteurs"]
    assert c["utilises"] and c["jours_humidite"] == (LUNDI - SEMIS).days
    assert abs(r["deficit_sol_mm"] - verite.dr.iloc[-1]) < 5
    cmp_ = c["comparaison"]
    n = (LUNDI - SEMIS).days
    assert all(len(cmp_[k]) == n for k in ("dates", "dr_sans_capteur_mm", "dr_mesure_mm", "dr_jumeau_mm",
                                            "seuil_stress_mm", "irrigation_cumul_supposee_m3_ha",
                                            "irrigation_cumul_jumeau_m3_ha"))
    assert cmp_["ecart_moyen_jumeau_mm"] < cmp_["ecart_moyen_sans_capteur_mm"]
    assert cmp_["irrigation_cumul_jumeau_m3_ha"][-1] == pytest.approx(verite.irrigation_mm.sum() * 10, abs=1)
    sans = weekly_recommendation("tomate", SEMIS, LUNDI, n_scenarios=200, daily=daily)
    assert not sans["capteurs"]["utilises"] and sans["capteurs"]["comparaison"] is None


# --------------------------------------------------------------------------- temps réel
from iot.simulateur import (PROFONDEURS_CM, ParcelleTempsReel, completer_meteo, heure_locale,
                            semis_saison_en_cours)

BLE = CROPS["ble_dur"]


def test_completer_meteo_avec_la_climatologie():
    daily = _daily(et0=2.0, end="2026-11-28")
    ext = completer_meteo(daily, pd.Timestamp("2026-11-30"))
    assert ext.date.max() == pd.Timestamp("2026-11-30") and len(ext) == len(daily) + 2
    assert ext.et0_fao_evapotranspiration.iloc[-1] == pytest.approx(2.0)
    assert ext.precipitation_sum.iloc[-1] == 0.0
    assert completer_meteo(daily, pd.Timestamp("2026-11-01")) is daily


def test_semis_saison_en_cours():
    assert semis_saison_en_cours("ble_dur", pd.Timestamp("2026-11-30")) == pd.Timestamp("2026-11-15")
    assert semis_saison_en_cours("ble_dur", pd.Timestamp("2026-03-01")) == pd.Timestamp("2025-11-15")
    assert semis_saison_en_cours("tomate", pd.Timestamp("2026-11-30")) == pd.Timestamp("2026-04-15")


def _parcelle():
    return ParcelleTempsReel(_daily(et0=3.0, end="2026-11-29"), BLE, SOL, pd.Timestamp("2026-11-15"))


def test_rattrapage_jusqu_a_maintenant_sans_futur():
    now = datetime(2026, 11, 30, 14, 20)                      # après 6 h et avant 23 h à Meknès
    liste = _parcelle().rattrapage(now)
    assert max(m.time_utc for m in liste) <= now
    jours_compteur = {heure_locale(m.time_utc).normalize() for m in liste if m.capteur == "compteur"}
    assert len(jours_compteur) == 16                          # du 15/11 au 30/11 (6 h passées)
    assert not any(m.capteur == "pluvio" and heure_locale(m.time_utc).day == 30 for m in liste)


def test_tick_mesure_maintenant_et_evenements_echus():
    p = _parcelle()
    from iot.simulateur import _utc
    h23 = _utc(pd.Timestamp("2026-11-30"), 23).to_pydatetime()          # 23 h locales, quel que soit le décalage
    avant, apres = h23 - pd.Timedelta(minutes=5), h23 + pd.Timedelta(minutes=5)
    sondes = {f"sol_{p}cm" for p in PROFONDEURS_CM}
    lot = p.tick(avant, apres)
    assert {m.capteur for m in lot} == sondes | {"pluvio"}
    assert all(m.time_utc <= apres for m in lot)
    lot = p.tick(datetime(2026, 11, 30, 10, 0), datetime(2026, 11, 30, 10, 0, 10))
    assert {m.capteur for m in lot} == sondes


def test_theta_continu_entre_le_rattrapage_et_le_direct():
    p = _parcelle()
    now = datetime(2026, 11, 30, 14, 0)
    derniere = [m for m in p.rattrapage(now) if m.capteur == "sol_20cm"][-1]
    assert abs(p.theta_maintenant(now) - derniere.valeur) < 0.04          # même courbe, au bruit près


def test_recommandation_du_jour_avec_capteurs_temps_reel():
    daily = _daily(et0=3.0, end="2026-11-29")
    p = ParcelleTempsReel(daily, BLE, SOL, pd.Timestamp("2026-11-15"))
    df = pd.DataFrame([vars(m) for m in p.rattrapage(datetime(2026, 11, 30, 14, 0))])
    semis, lundi = pd.Timestamp("2026-11-15"), pd.Timestamp("2026-11-30")
    obs = observations_journalieres(df, BLE, SOL, semis, "p1")
    obs.dr_mm, obs.irrigation_mm, obs.pluie_mm = (s[s.index < lundi] for s in (obs.dr_mm, obs.irrigation_mm, obs.pluie_mm))
    r = weekly_recommendation("ble_dur", semis, lundi, n_scenarios=200, daily=daily, parcelle="p1", obs=obs)
    assert r["capteurs"]["utilises"] and r["capteurs"]["jours_humidite"] == 15


# --------------------------------------------------------------------------- sondes tous les 20 cm, station météo
from engine.capteurs import et0_station
from iot.simulateur import air_a_l_heure


def _daily_temp(et0=6.0, **kw):
    d = _daily(et0, **kw)
    doy = d.date.dt.day_of_year.to_numpy()
    d["temperature_2m_max"] = 24 + 10 * np.cos(2 * np.pi * (doy - 200) / 365)
    d["temperature_2m_min"] = d["temperature_2m_max"] - 15
    return d


def test_sondes_tous_les_20_cm():
    assert PROFONDEURS_CM == (20, 40, 60, 80, 100, 120, 140)
    assert sum(couches(list(PROFONDEURS_CM), 1.5)) == pytest.approx(1.5)
    assert couches(list(PROFONDEURS_CM), 0.5) == pytest.approx([0.3, 0.2, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("capteur, valeur, unite", [("station_vent", 3.2, "m/s"), ("station_hr", 55.0, "%")])
def test_station_dans_le_contrat(capteur, valeur, unite):
    m = _mesure(capteur=capteur, valeur=valeur, unite=unite)
    assert decoder(topic("p1", capteur), encoder(m)) == m
    with pytest.raises(ValueError):
        decoder(topic("p1", capteur), encoder(_mesure(capteur=capteur, valeur=150.0, unite=unite)))


def test_et0_station_suit_le_vent_et_l_air_sec():
    j = pd.Timestamp("2022-07-01")
    base = et0_station(j, 34, 16, 50, 2.0)
    assert 5 < base < 9
    assert et0_station(j, 34, 16, 30, 2.0) > base                     # air plus sec
    assert et0_station(j, 34, 16, 50, 4.0) > base                     # plus de vent


def test_cycle_jour_nuit_garde_la_moyenne():
    hr, vent = zip(*(air_a_l_heure(60.0, 3.0, h + 0.5) for h in range(24)))
    assert np.mean(hr) == pytest.approx(60.0) and np.mean(vent) == pytest.approx(3.0)
    assert np.argmax(hr) < 8 and 12 <= np.argmax(vent) <= 17


def test_station_journee_incomplete_ignoree():
    t = pd.date_range("2022-07-01 00:30", periods=10, freq="h")      # 10 h mesurées seulement
    df = pd.DataFrame({"capteur": "station_vent", "time_utc": t, "valeur": 2.0})
    assert observations_journalieres(df, TOMATE, SOL, SEMIS, "p1").vent_ms.empty


def test_station_corrige_l_et0():
    daily = _daily_temp(et0=5.0)
    verite = saison_reelle(daily, TOMATE, SOL, SEMIS, LUNDI, biais_et0=1.3)
    assert verite.hr.notna().all() and verite.vent.notna().all()
    df = pd.DataFrame([vars(m) for m in mesures(verite, SOL, seed=1)])
    assert {"station_vent", "station_hr"} <= set(df.capteur)
    obs = observations_journalieres(df, TOMATE, SOL, SEMIS, "p1")
    seule = Observations(vent_ms=obs.vent_ms, hr_pct=obs.hr_pct)  # la station sans les sondes ni le compteur
    sans = season_history(daily, TOMATE, SOL, SEMIS, LUNDI)
    avec = season_history(daily, TOMATE, SOL, SEMIS, LUNDI, seule)
    vrai = verite.et0.to_numpy()
    assert avec.et0_mesuree.all() and not sans.et0_mesuree.any()
    assert np.abs(avec.et0 - vrai).mean() < 0.3 < np.abs(sans.et0 - vrai).mean()
