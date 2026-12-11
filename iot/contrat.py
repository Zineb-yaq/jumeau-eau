"""
Contrat MQTT des capteurs de parcelle.

Topic   : jumeau/<parcelle>/<capteur>/mesure
Message : {"ts": "2026-11-30T08:00:00Z", "valeur": 0.27, "unite": "m3/m3", "batterie": 3.9}

Capteurs reconnus (le nom fixe le type et l'unité attendue) :
    sol_<N>cm  humidité volumique du sol à N cm de profondeur   m3/m3   (0 à 0,6)
               → une sonde tous les 20 cm (sol_20cm … sol_140cm) sur la parcelle simulée
    station_vent  station météo de parcelle : vitesse du vent à 2 m   m/s   (0 à 60)
    station_hr    station météo de parcelle : humidité relative de l'air   %   (0 à 100)
               → avec Tmax/Tmin, elles donnent l'ET0 de la parcelle (engine/capteurs.py)
    compteur   volume d'irrigation apporté depuis le message précédent   m3   (≥ 0)
               → au moins un message par jour, même à 0 : un jour sans message est un jour
                 inconnu, et le jumeau y garde son irrigation supposée.
    pluvio     pluie tombée depuis le message précédent          mm      (0 à 300)

"ts" est en UTC (suffixe Z ou décalage explicite). "batterie" (V) est facultatif.
QoS 1 conseillé : un message peut arriver deux fois, le stockage ignore les doublons.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone

TOPIC_PREFIX = "jumeau"
TOPIC_ABONNEMENT = f"{TOPIC_PREFIX}/+/+/mesure"
_NOM = re.compile(r"^[a-z0-9_-]{1,40}$")
_SOL = re.compile(r"^sol_(\d{1,3})cm$")

# capteur → (unité attendue, minimum, maximum)
_BORNES = {"sol": ("m3/m3", 0.0, 0.6), "compteur": ("m3", 0.0, 10_000.0), "pluvio": ("mm", 0.0, 300.0),
           "station_vent": ("m/s", 0.0, 60.0), "station_hr": ("%", 0.0, 100.0)}
CAPTEURS_FIXES = ("compteur", "pluvio", "station_vent", "station_hr")
# Capteurs qui n'envoient qu'un message par jour (les autres mesurent en continu)
CAPTEURS_JOURNALIERS = ("compteur", "pluvio")


@dataclass(frozen=True)
class Mesure:
    parcelle: str
    capteur: str
    time_utc: datetime          # naïf, en UTC
    valeur: float
    unite: str
    batterie: float | None = None


def topic(parcelle: str, capteur: str) -> str:
    return f"{TOPIC_PREFIX}/{parcelle}/{capteur}/mesure"


def type_capteur(capteur: str) -> str:
    """'sol', 'compteur', 'pluvio', 'station_vent' ou 'station_hr'. ValueError si le nom est inconnu."""
    if _SOL.match(capteur):
        return "sol"
    if capteur in CAPTEURS_FIXES:
        return capteur
    raise ValueError(f"capteur inconnu : {capteur!r}")


def profondeur_cm(capteur: str) -> int:
    m = _SOL.match(capteur)
    if not m:
        raise ValueError(f"{capteur!r} n'est pas une sonde de sol")
    return int(m.group(1))


def _ts_utc(ts: str) -> datetime:
    t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("ts doit indiquer le fuseau (Z ou +hh:mm)")
    return t.astimezone(timezone.utc).replace(tzinfo=None)


def decoder(topic_recu: str, payload: bytes | str) -> Mesure:
    """Vérifie un message reçu et le convertit en Mesure. ValueError si invalide."""
    parties = topic_recu.split("/")
    if len(parties) != 4 or parties[0] != TOPIC_PREFIX or parties[3] != "mesure":
        raise ValueError(f"topic inattendu : {topic_recu!r}")
    parcelle, capteur = parties[1], parties[2]
    if not _NOM.match(parcelle):
        raise ValueError(f"nom de parcelle invalide : {parcelle!r}")
    unite_attendue, vmin, vmax = _BORNES[type_capteur(capteur)]

    try:
        data = json.loads(payload)
        valeur = float(data["valeur"])
        t = _ts_utc(str(data["ts"]))
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"message illisible : {e}") from None
    unite = data.get("unite", unite_attendue)
    if unite != unite_attendue:
        raise ValueError(f"{capteur} : unité {unite!r}, attendu {unite_attendue!r}")
    if not vmin <= valeur <= vmax:
        raise ValueError(f"{capteur} : valeur {valeur} hors de [{vmin}, {vmax}]")
    batterie = data.get("batterie")
    return Mesure(parcelle, capteur, t, valeur, unite, None if batterie is None else float(batterie))


def encoder(m: Mesure) -> str:
    data = {"ts": m.time_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "valeur": round(m.valeur, 4), "unite": m.unite}
    if m.batterie is not None:
        data["batterie"] = m.batterie
    return json.dumps(data)
