# Chaîne IoT

Capteurs de parcelle → MQTT (Mosquitto) → abonné → base → jumeau.

Le projet se fait **sans matériel physique** : les capteurs sont simulés par
[simulateur.py](simulateur.py). Il publie de vrais messages MQTT, au même format qu'un
capteur réel. L'abonné, la base et le jumeau les traitent exactement comme des mesures
de terrain. Pour remplacer la simulation par du matériel, seul l'émetteur change.

La parcelle simulée a :

- **7 sondes d'humidité du sol, une tous les 20 cm** (`sol_20cm` à `sol_140cm`) : elles couvrent
  les racines du blé dur (1,5 m), de la tomate (1 m) et de l'oignon (0,45 m) ;
- **une station météo** (`station_vent`, `station_hr`) : vent à 2 m et humidité de l'air ;
- un **compteur d'eau** et un **pluviomètre**.

La « réalité » simulée s'écarte volontairement du modèle (air plus sec et plus venté qu'Open-Meteo,
donc ET0 réelle + 15 % ; irrigation de l'agriculteur différente de la règle supposée), pour montrer
ce que les capteurs corrigent. Sur la saison de tomate 2022 (semis le 15/04, lundi le 04/07) :

| | Dr la veille | Erreur moyenne sur Dr | ET0 de la saison |
|---|---|---|---|
| Réalité simulée | 83,7 mm | — | 514 mm |
| Jumeau sans capteur | 48,7 mm | 25,5 mm | 452 mm (Open-Meteo) |
| Jumeau avec la station seule | 40,3 mm | 25,8 mm | 514 mm |
| Jumeau avec sondes, compteur et pluviomètre | 82,5 mm | 1,3 mm | 452 mm |
| Jumeau avec tous les capteurs | 82,6 mm | 1,3 mm | 514 mm |

La station donne la bonne ET0, mais seule elle ne corrige pas Dr : le jumeau suppose encore
l'irrigation, et c'est l'erreur principale. Ce sont les sondes et le compteur qui recalent le sol.
La station sert quand les sondes manquent un jour, et pour connaître la consommation réelle de la parcelle.

Sans capteur, le jumeau **suppose** l'irrigation passée et **simule** le déficit du sol `Dr`
depuis le semis. Avec capteurs, pour chaque jour mesuré :

| Capteur | Effet sur le bilan hydrique |
|---|---|
| `sol_<N>cm` (θ, m³/m³) | `Dr` recalé en fin de journée : `Dr ← Dr_modèle + 0,8 × (Dr_mesuré − Dr_modèle)` |
| `compteur` (m³) | irrigation réellement apportée, à la place de l'irrigation supposée |
| `pluvio` (mm) | pluie de la parcelle, à la place d'Open-Meteo |
| `station_vent` (m/s, à 2 m) + `station_hr` (%) | ET0 de la parcelle (Penman-Monteith FAO-56), à la place de l'ET0 Open-Meteo, les jours où les deux ont au moins 18 h de mesures |

Pour l'ET0 de la station, les températures restent celles d'Open-Meteo et le rayonnement est
estimé par l'écart Tmax − Tmin (Hargreaves, FAO-56 éq. 50) : il n'y a pas de pyranomètre.

## Fichiers

- [contrat.py](contrat.py) : topics, format des messages, contrôles (unité, bornes, fuseau)
- [stockage.py](stockage.py) : table `sensor_reading` (PostgreSQL si `DATABASE_URL`, sinon `data/capteurs.sqlite`)
- [abonne.py](abonne.py) : abonné MQTT, écriture par lots, messages invalides ignorés
- [simulateur.py](simulateur.py) : parcelle simulée qui s'écarte du modèle, pour tester sans matériel
- [../engine/capteurs.py](../engine/capteurs.py) : θ → `Dr`, ET0 de la station, agrégation journalière, surfaces des parcelles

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
- ajouter un thermomètre et un pyranomètre à la station, pour une ET0 entièrement mesurée ;
- mesurer `theta_fc` et `theta_wp` du sol réel (`Soil`, [../engine/water_balance.py](../engine/water_balance.py))
  et la surface de la parcelle (`SURFACES_HA`, [../engine/capteurs.py](../engine/capteurs.py)) ;
- sécuriser [mosquitto.conf](mosquitto.conf) : `allow_anonymous false`, un mot de passe par appareil, TLS ;
- gérer la batterie et la couverture réseau (LoRaWAN si la parcelle n'a pas de Wi-Fi).
