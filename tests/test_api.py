from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
REQ = {"culture": "tomate", "semis": "2022-04-15", "lundi": "2022-07-04", "n_scenarios": 300}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_cultures():
    assert set(client.get("/cultures").json()) == {"ble_dur", "tomate", "oignon"}


def test_meteo_periode():
    r = client.get("/meteo", params={"debut": "2022-07-01", "fin": "2022-07-07"})
    assert r.status_code == 200
    assert len(r.json()) == 7


def test_recommandation_auto():
    r = client.post("/recommandation", json=REQ)
    assert r.status_code == 200
    body = r.json()
    reco = body["recommandation"]
    assert reco["p_stress"] <= 0.20
    assert body["besoin_estime_m3_ha"] > 0
    assert len(body["prevision_reserve"]["p50"]) == 7
    assert len(body["marges_dh_ha"]) == 300
    assert len(body["historique"]["dates"]) == 80
    assert len(body["prevision_4_semaines"]) == 4
    assert len(body["politique"]["stades"]) == 4 and body["politique"]["legume"]
    assert set(body["syntheses"]) == {"historique", "semaine", "volumes", "prevision_4_semaines",
                                      "marge", "politique"}


def test_recommandation_volumes_donnes():
    r = client.post("/recommandation", json={**REQ, "volumes": [0, 300, 600, 900]})
    assert r.status_code == 200
    assert {o["volume_m3_ha"] for o in r.json()["options"]} == {0, 300, 600, 900}


def test_lundi_hors_saison():
    r = client.post("/recommandation", json={**REQ, "lundi": "2022-12-05"})
    assert r.status_code == 422
    assert "saison" in r.json()["detail"]


def test_meteo_manquante():
    r = client.post("/recommandation", json={**REQ, "semis": "2035-04-15", "lundi": "2035-07-02"})
    assert r.status_code == 422
    assert "Open-Meteo" in r.json()["detail"]


def test_culture_inconnue():
    r = client.post("/recommandation", json={**REQ, "culture": "mais"})
    assert r.status_code == 422


def test_capteurs_parcelle_inconnue():
    assert client.get("/capteurs/inconnue").status_code == 404
