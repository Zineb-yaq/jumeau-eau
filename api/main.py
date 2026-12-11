"""
API REST du jumeau décisionnel.

Lancer :
    uvicorn api.main:app --reload
Documentation interactive :
    http://localhost:8000/docs
"""
from datetime import date

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from engine.data import load_daily, source_name
from engine.service import RecommendationError, weekly_recommendation
from engine.water_balance import CROPS

app = FastAPI(title="Jumeau décisionnel pour l'eau",
              description="Recommandation hebdomadaire d'irrigation sous incertitude (FAO-56 + Monte Carlo)",
              version="0.1.0")


class RecommendationRequest(BaseModel):
    culture: str = Field("tomate", examples=["tomate"])
    semis: date = Field(..., examples=["2022-04-15"])
    lundi: date = Field(..., examples=["2022-07-04"])
    seuil_stress: float = Field(0.20, ge=0.0, le=1.0, description="P(stress) maximale acceptée")
    n_scenarios: int = Field(1000, ge=100, le=5000)
    volumes: list[int] | None = Field(None, description="Volumes à tester (m³/ha). Vide = mode automatique")
    parcelle: str | None = Field(None, examples=["p1"],
                                 description="Parcelle équipée de capteurs : leurs mesures recalent l'état du sol")


@app.get("/health")
def health():
    d = load_daily()
    return {"status": "ok", "source_meteo": source_name(),
            "meteo_du": d.date.min().date().isoformat(), "meteo_au": d.date.max().date().isoformat()}


@app.get("/cultures")
def cultures():
    return {name: {"duree_saison_jours": c.season_length, "kc_mi_saison": c.kc_mid,
                   "profondeur_racinaire_max_m": c.zr_max, "fraction_p": c.p, "ky": c.ky}
            for name, c in CROPS.items()}


@app.get("/meteo")
def meteo(debut: date = Query(..., examples=["2022-07-01"]), fin: date = Query(..., examples=["2022-07-31"])):
    if fin < debut:
        raise HTTPException(422, "La date de fin précède la date de début.")
    d = load_daily()
    w = d[(d.date >= str(debut)) & (d.date <= str(fin))].copy()
    w["date"] = w["date"].dt.date.astype(str)
    return w.round(2).to_dict(orient="records")


@app.post("/recommandation")
def recommandation(req: RecommendationRequest):
    try:
        return weekly_recommendation(req.culture, req.semis, req.lundi, req.seuil_stress,
                                     req.n_scenarios, req.volumes, parcelle=req.parcelle)
    except RecommendationError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/capteurs/{parcelle}")
def capteurs(parcelle: str, hors_ligne_apres_h: float = Query(3.0, gt=0, description="Sondes et station")):
    """
    Dernière mesure de chaque capteur de la parcelle, et ceux qui ne répondent plus.
    Sondes de sol et station météo : hors ligne après hors_ligne_apres_h sans mesure. Compteur et
    pluviomètre, qui n'envoient qu'un message par jour : hors ligne après 26 h.
    """
    from datetime import datetime, timezone

    from engine.capteurs import SURFACES_HA
    from iot.contrat import CAPTEURS_JOURNALIERS
    from iot.stockage import dernieres
    if parcelle not in SURFACES_HA:
        raise HTTPException(404, f"Parcelle inconnue : {parcelle}")
    d = dernieres(parcelle)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    return {"parcelle": parcelle, "surface_ha": SURFACES_HA[parcelle], "capteurs": [
        {"capteur": r.capteur, "time_utc": r.time_utc.isoformat() + "Z", "valeur": r.valeur, "unite": r.unite,
         "batterie": None if r.batterie != r.batterie else r.batterie,
         "en_ligne": (now - r.time_utc.to_pydatetime()).total_seconds()
                     < (26.0 if r.capteur in CAPTEURS_JOURNALIERS else hors_ligne_apres_h) * 3600}
        for r in d.itertuples()]}
