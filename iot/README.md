# Chaîne IoT

Capteurs de parcelle → MQTT (Mosquitto) → abonné → base → jumeau.

Le projet se fait **sans matériel physique** : les capteurs sont simulés par
[simulateur.py](simulateur.py). Il publie de vrais messages MQTT, au même format qu'un
capteur réel. L'abonné, la base et le jumeau les traitent exactement comme des mesures
de terrain. Pour remplacer la simulation par du matériel, seul l'émetteur change.

La « réalité » simulée s'écarte volontairement du modèle (ET0 réelle + 15 %, irrigation
de l'agriculteur différente de la règle supposée), pour montrer ce que les capteurs corrigent.
Sur la saison de tomate 2022 (semis le 15/04, lundi le 04/07) :

| | Dr la veille | Erreur moyenne sur la saison |
|---|---|---|
| Réalité simulée | 81,4 mm | — |
| Jumeau sans capteur | 48,7 mm | 23 mm |
| Jumeau avec capteurs simulés | 81,5 mm | 1,8 mm |

Sans capteur, le jumeau **suppose** l'irrigation passée et **simule** le déficit du sol `Dr`
depuis le semis. Avec capteurs, pour chaque jour mesuré :

| Capteur | Effet sur le bilan hydrique |
|---|---|
| `sol_<N>cm` (θ, m³/m³) | `Dr` recalé en fin de journée : `Dr ← Dr_modèle + 0,8 × (Dr_mesuré − Dr_modèle)` |
| `compteur` (m³) | irrigation réellement apportée, à la place de l'irrigation supposée |
| `pluvio` (mm) | pluie de la parcelle, à la place d'Open-Meteo |

## Fichiers

- [contrat.py](contrat.py) : topics, format des messages, contrôles (unité, bornes, fuseau)
- [stockage.py](stockage.py) : table `sensor_reading` (PostgreSQL si `DATABASE_URL`, sinon `data/capteurs.sqlite`)
- [abonne.py](abonne.py) : abonné MQTT, écriture par lots, messages invalides ignorés
- [simulateur.py](simulateur.py) : parcelle simulée qui s'écarte du modèle, pour tester sans matériel
- [../engine/capteurs.py](../engine/capteurs.py) : θ → `Dr`, agrégation journalière, surfaces des parcelles

## Contrat MQTT

```
topic   : jumeau/<parcelle>/<capteur>/mesure
message : {"ts": "2026-11-30T08:00:00Z", "valeur": 0.27, "unite": "m3/m3", "batterie": 3.9}
```

QoS 1. Le compteur doit publier au moins une fois par jour, même `0`.

## Essai de bout en bout

```powershell
docker compose up -d mosquitto
python -m iot.abonne                                                  # terminal 1
python -m iot.simulateur --semis 2022-04-15 --fin 2022-07-04          # terminal 2
uvicorn api.main:app --reload
```

Puis `POST /recommandation` avec `"parcelle": "p1"` et `GET /capteurs/p1`.
Sans broker : `python -m iot.simulateur ... --direct` écrit directement dans la base.

## Limites et perspectives

Le projet ne couvre pas ces points, qui seraient nécessaires pour un déploiement réel :

- calibrer chaque sonde contre des prélèvements pesés (θ gravimétrique) ;
- mesurer `theta_fc` et `theta_wp` du sol réel (`Soil`, [../engine/water_balance.py](../engine/water_balance.py))
  et la surface de la parcelle (`SURFACES_HA`, [../engine/capteurs.py](../engine/capteurs.py)) ;
- sécuriser [mosquitto.conf](mosquitto.conf) : `allow_anonymous false`, un mot de passe par appareil, TLS ;
- gérer la batterie et la couverture réseau (LoRaWAN si la parcelle n'a pas de Wi-Fi).
