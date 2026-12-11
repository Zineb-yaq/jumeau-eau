"""
Simulateur de capteurs : une parcelle « réelle » qui s'écarte volontairement du modèle,
pour tester toute la chaîne IoT sans matériel.

La vraie parcelle diffère du jumeau sur deux points :
- elle consomme plus que prévu (ET0 réelle ≈ biais × ET0 Open-Meteo, 1,15 par défaut), parce
  que l'air y est plus sec et plus venté : la station de parcelle le mesure ;
- l'agriculteur irrigue à sa façon : une dose fixe tous les N jours, pas « au seuil ».
Le jumeau sans capteur dérive donc ; avec les sondes et le compteur, il se recale.

Messages produits (voir iot/contrat.py) :
- sol_20cm … sol_140cm (une sonde tous les 20 cm) : toutes les heures, θ interpolé entre deux
  fins de journée + bruit ;
- station_vent (m/s à 2 m), station_hr (%) : toutes les heures, avec un cycle jour/nuit autour
  de la moyenne du jour (vent plus fort l'après-midi, air plus humide la nuit) ;
- compteur : un message par jour à 6 h locales (0 m³ les jours sans irrigation) ;
- pluvio   : un message par jour à 23 h locales.

Deux modes :

1. Saison passée, d'un coup :
    python -m iot.simulateur --semis 2022-04-15 --fin 2022-07-04 --direct      # écrit dans la base
    python -m iot.simulateur --semis 2022-04-15 --fin 2022-07-04               # publie sur MQTT

2. Temps réel : rattrape les mesures du semis à maintenant, puis publie en continu des mesures
   datées de l'heure actuelle, comme des capteurs posés sur la parcelle (Ctrl+C pour arrêter) :
    python -m iot.simulateur --temps-reel                                      # blé dur de la saison en cours
    python -m iot.simulateur --temps-reel --culture ble_dur --semis 2026-11-15 --intervalle 10
   Les jours où la météo Open-Meteo n'est pas encore disponible (en général aujourd'hui),
   l'ET0 est la moyenne des mêmes jours des autres années et la pluie est supposée nulle.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from engine.capteurs import FUSEAU, SURFACES_HA, et0_station
from engine.water_balance import CROPS, Crop, Soil, root_depth_curve, simulate
from iot.contrat import Mesure, encoder, topic

PROFONDEURS_CM = tuple(range(20, 141, 20))     # une sonde tous les 20 cm, jusqu'à 1,40 m
BATTERIE_V = 3.9
VENTS = np.linspace(0.3, 8.0, 155)              # vents à 2 m possibles (m/s)


def _utc(jour: pd.Timestamp, heure: float) -> pd.Timestamp:
    local = (jour + pd.Timedelta(hours=heure)).tz_localize(FUSEAU, ambiguous=False, nonexistent="shift_forward")
    return local.tz_convert("UTC").tz_localize(None)


def maintenant_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def heure_locale(t_utc) -> pd.Timestamp:
    return pd.Timestamp(t_utc).tz_localize("UTC").tz_convert(FUSEAU).tz_localize(None)


def semis_saison_en_cours(culture: str, aujourd_hui: pd.Timestamp) -> pd.Timestamp:
    """Date de semis par défaut de la saison qui contient aujourd'hui (Saïss)."""
    mois_jour = {"ble_dur": (11, 15), "tomate": (4, 15), "oignon": (4, 1)}[culture]
    semis = pd.Timestamp(aujourd_hui.year, *mois_jour)
    return semis if semis <= aujourd_hui else pd.Timestamp(aujourd_hui.year - 1, *mois_jour)


def completer_meteo(daily: pd.DataFrame, jusqu_au: pd.Timestamp) -> pd.DataFrame:
    """
    Prolonge la météo jusqu'au jour donné (inclus) quand Open-Meteo ne l'a pas encore :
    ET0 et températures = moyenne des mêmes jours (± 3 jours) des autres années, pluie nulle.
    """
    dernier = daily.date.max()
    if dernier >= jusqu_au:
        return daily
    doy = daily.date.dt.day_of_year.to_numpy()
    moyennes = [c for c in ("et0_fao_evapotranspiration", "temperature_2m_max", "temperature_2m_min")
                if c in daily.columns]
    rows = []
    for d in pd.date_range(dernier + pd.Timedelta(days=1), jusqu_au):
        ecart = np.abs(doy - d.day_of_year)
        proche = np.minimum(ecart, 366 - ecart) <= 3
        ligne = {"date": d, "precipitation_sum": 0.0}
        ligne.update({c: float(np.nanmean(daily[c].to_numpy(dtype=float)[proche])) for c in moyennes})
        rows.append(ligne)
    return pd.concat([daily, pd.DataFrame(rows)], ignore_index=True)


def air_de_la_parcelle(jour: pd.Timestamp, tmax: float, tmin: float, et0_cible: float,
                       rng: np.random.Generator) -> tuple[float, float, float]:
    """
    Humidité et vent moyens du jour qui donnent l'ET0 visée : l'humidité suit la saison
    (≈ 77 % en janvier, ≈ 47 % en juillet dans le Saïss), le vent est ajusté pour que
    Penman-Monteith retrouve et0_cible. Retourne (humidité %, vent m/s, ET0 obtenue).
    """
    doy = pd.Timestamp(jour).day_of_year
    hr = float(np.clip(62 + 15 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 6), 20, 95))
    et0s = np.array([et0_station(jour, tmax, tmin, hr, u) for u in VENTS])
    i = int(np.argmin(np.abs(et0s - et0_cible)))
    return hr, float(VENTS[i]), float(et0s[i])


def saison_reelle(daily: pd.DataFrame, crop: Crop, soil: Soil, semis: pd.Timestamp, fin: pd.Timestamp,
                  biais_et0: float = 1.15, dose_mm: float = 25.0, tous_les: int = 5,
                  seed: int = 0) -> pd.DataFrame:
    """
    Vérité terrain jour par jour : date, pluie, irrigation_mm, dr (fin de journée), zr, et0, et
    l'air de la parcelle (hr %, vent m/s). Sans Tmax/Tmin dans daily, pas de station : ET0 réelle
    = biais × ET0 Open-Meteo, hr et vent vides.
    """
    passe = daily[(daily.date >= semis) & (daily.date < fin)]
    if len(passe) != (fin - semis).days:
        raise ValueError("météo incomplète sur la période simulée")
    et0 = passe.et0_fao_evapotranspiration.to_numpy(dtype=float) * biais_et0
    hr = np.full(len(passe), np.nan)
    vent = np.full(len(passe), np.nan)
    if {"temperature_2m_max", "temperature_2m_min"} <= set(passe.columns):
        rng = np.random.default_rng(seed + 7)
        for t, (jour, tx, tn) in enumerate(zip(passe.date, passe.temperature_2m_max, passe.temperature_2m_min)):
            if not np.isnan(tx + tn):
                hr[t], vent[t], et0[t] = air_de_la_parcelle(pd.Timestamp(jour), tx, tn, et0[t], rng)
    rain = passe.precipitation_sum.to_numpy()
    zr = root_depth_curve(crop)
    rows, dr = [], 0.0
    for t in range(len(passe)):
        # irrigue tous les N jours, seulement si le sol a vraiment séché (> 30 % de la TAW)
        taw = soil.available_water * zr[min(t, len(zr) - 1)]
        irr = dose_mm if (t % tous_les == tous_les - 1 and dr > 0.3 * taw) else 0.0
        r = simulate(et0[t:t + 1], rain[t:t + 1], irr, crop, soil, dr0=dr, day0=t)
        dr = float(r["dr"][0])
        rows.append({"date": pd.Timestamp(passe.date.iloc[t]), "pluie": rain[t], "irrigation_mm": irr,
                     "dr": dr, "zr": float(zr[min(t, len(zr) - 1)]), "et0": float(et0[t]),
                     "hr": hr[t], "vent": vent[t]})
    return pd.DataFrame(rows)


def _theta(soil: Soil, dr: float, zr: float) -> float:
    return soil.theta_fc - dr / (1000.0 * zr)


def air_a_l_heure(hr_jour: float, vent_jour: float, heure: float) -> tuple[float, float]:
    """Cycle jour/nuit autour des moyennes du jour (sa moyenne sur 24 h est la moyenne du jour)."""
    a = min(15.0, 100.0 - hr_jour, hr_jour)
    hr = hr_jour + a * np.cos(2 * np.pi * (heure - 5) / 24)            # maximum vers 5 h
    vent = vent_jour * (1 + 0.5 * np.sin(2 * np.pi * (heure - 9) / 24))  # maximum vers 15 h
    return float(hr), float(vent)


def _station(parcelle: str, ts, hr_jour: float, vent_jour: float, heure: float,
             rng: np.random.Generator) -> list[Mesure]:
    if np.isnan(hr_jour) or np.isnan(vent_jour):
        return []
    hr, vent = air_a_l_heure(hr_jour, vent_jour, heure)
    return [Mesure(parcelle, "station_vent", ts, float(max(vent + rng.normal(0, 0.15), 0.0)), "m/s", BATTERIE_V),
            Mesure(parcelle, "station_hr", ts, float(np.clip(hr + rng.normal(0, 1.5), 0.0, 100.0)), "%",
                   BATTERIE_V)]


def mesures(verite: pd.DataFrame, soil: Soil, parcelle: str = "p1", bruit_theta: float = 0.008,
            seed: int = 0) -> list[Mesure]:
    """Convertit la vérité terrain en messages de capteurs."""
    rng = np.random.default_rng(seed)
    surface = SURFACES_HA[parcelle]
    out: list[Mesure] = []
    dr_prec = 0.0
    for v in verite.itertuples():
        theta_prec, theta_fin = _theta(soil, dr_prec, v.zr), _theta(soil, v.dr, v.zr)
        for h in range(24):
            a = (h + 1) / 24                     # passage linéaire d'une fin de journée à l'autre
            theta = theta_prec + a * (theta_fin - theta_prec)
            ts = _utc(v.date, h + 0.5).to_pydatetime()
            for p in PROFONDEURS_CM:
                val = float(np.clip(theta + rng.normal(0, bruit_theta), 0.0, 0.6))
                out.append(Mesure(parcelle, f"sol_{p}cm", ts, val, "m3/m3", BATTERIE_V))
            out += _station(parcelle, ts, getattr(v, "hr", np.nan), getattr(v, "vent", np.nan), h + 0.5, rng)
        out.append(Mesure(parcelle, "compteur", _utc(v.date, 6).to_pydatetime(),
                          v.irrigation_mm * 10.0 * surface, "m3", BATTERIE_V))
        out.append(Mesure(parcelle, "pluvio", _utc(v.date, 23).to_pydatetime(), float(v.pluie), "mm", BATTERIE_V))
        dr_prec = v.dr
    return out


# --------------------------------------------------------------------------- #
# Temps réel
# --------------------------------------------------------------------------- #
class ParcelleTempsReel:
    """Parcelle simulée qui avance avec l'horloge : vérité recalculée à chaque changement de jour."""

    def __init__(self, daily: pd.DataFrame, crop: Crop, soil: Soil, semis: pd.Timestamp,
                 parcelle: str = "p1", biais_et0: float = 1.15, seed: int = 0, bruit_theta: float = 0.008):
        self.daily, self.crop, self.soil, self.semis = daily, crop, soil, pd.Timestamp(semis)
        self.parcelle, self.biais, self.seed, self.bruit = parcelle, biais_et0, seed, bruit_theta
        self.rng = np.random.default_rng(seed + 1)
        self._jour = None
        self._verite = None

    def verite(self, jour: pd.Timestamp) -> pd.DataFrame:
        """Vérité du semis jusqu'à la fin du jour local donné (inclus)."""
        if jour < self.semis:
            raise ValueError(f"le semis ({self.semis:%d/%m/%Y}) est dans le futur")
        if jour != self._jour:
            meteo = completer_meteo(self.daily, jour)
            self._verite = saison_reelle(meteo, self.crop, self.soil, self.semis, jour + pd.Timedelta(days=1),
                                         self.biais, seed=self.seed)
            self._jour = jour
        return self._verite

    def rattrapage(self, now_utc: datetime) -> list[Mesure]:
        """Toutes les mesures du semis jusqu'à maintenant (rien dans le futur)."""
        jour = heure_locale(now_utc).normalize()
        toutes = mesures(self.verite(jour), self.soil, self.parcelle, self.bruit, self.seed)
        return [m for m in toutes if m.time_utc <= now_utc]

    def theta_maintenant(self, now_utc: datetime) -> float:
        """θ vrai à l'instant : interpolé entre la fin d'hier et la fin d'aujourd'hui."""
        local = heure_locale(now_utc)
        v = self.verite(local.normalize())
        dr_hier = float(v.dr.iloc[-2]) if len(v) > 1 else 0.0
        auj = v.iloc[-1]
        a = (local - local.normalize()) / pd.Timedelta(days=1)
        return _theta(self.soil, dr_hier, auj.zr) + a * (_theta(self.soil, auj.dr, auj.zr)
                                                          - _theta(self.soil, dr_hier, auj.zr))

    def tick(self, depuis_utc: datetime, now_utc: datetime) -> list[Mesure]:
        """Mesures à envoyer entre deux passages : sondes et station à l'instant + compteur/pluvio échus."""
        theta = self.theta_maintenant(now_utc)
        out = [Mesure(self.parcelle, f"sol_{p}cm", now_utc,
                      float(np.clip(theta + self.rng.normal(0, self.bruit), 0.0, 0.6)), "m3/m3", BATTERIE_V)
               for p in PROFONDEURS_CM]
        local = heure_locale(now_utc)
        auj = self.verite(local.normalize()).iloc[-1]
        out += _station(self.parcelle, now_utc, auj.hr, auj.vent,
                        (local - local.normalize()) / pd.Timedelta(hours=1), self.rng)
        jours = {heure_locale(depuis_utc).normalize(), heure_locale(now_utc).normalize()}
        for jour in sorted(jours):
            v = self.verite(heure_locale(now_utc).normalize())
            ligne = v[v.date == jour]
            if ligne.empty:
                continue
            ligne = ligne.iloc[0]
            for capteur, heure, valeur, unite in (
                    ("compteur", 6, ligne.irrigation_mm * 10.0 * SURFACES_HA[self.parcelle], "m3"),
                    ("pluvio", 23, float(ligne.pluie), "mm")):
                ts = _utc(jour, heure).to_pydatetime()
                if depuis_utc < ts <= now_utc:
                    out.append(Mesure(self.parcelle, capteur, ts, valeur, unite, BATTERIE_V))
        return out


def boucle_temps_reel(parcelle: ParcelleTempsReel, envoyer, intervalle_s: float, n_max: int | None = None) -> None:
    now = maintenant_utc()
    rattrape = parcelle.rattrapage(now)
    envoyer(rattrape)
    v = parcelle.verite(heure_locale(now).normalize())
    print(f"Rattrapage : {len(rattrape)} mesures du {parcelle.semis:%d/%m/%Y} à maintenant "
          f"(déficit réel actuel ≈ {v.dr.iloc[-1]:.1f} mm). Mesure toutes les {intervalle_s:g} s, Ctrl+C pour arrêter.")
    n = 0
    while n_max is None or n < n_max:
        time.sleep(intervalle_s)
        avant, now = now, maintenant_utc()
        lot = parcelle.tick(avant, now)
        envoyer(lot)
        sol = ", ".join(f"{m.capteur.removeprefix('sol_')}={m.valeur:.3f}" for m in lot if m.capteur.startswith("sol"))
        autres = ", ".join(f"{m.capteur}={m.valeur:.1f} {m.unite}" for m in lot if not m.capteur.startswith("sol"))
        print(f"{heure_locale(now):%d/%m %H:%M:%S} (heure locale)  {sol}" + (f"  {autres}" if autres else ""))
        n += 1


# --------------------------------------------------------------------------- #
# Envoi
# --------------------------------------------------------------------------- #
class Publieur:
    """Connexion MQTT gardée ouverte pendant tout le fonctionnement."""

    def __init__(self, hote: str, port: int, pause: float = 0.0):
        import paho.mqtt.client as mqtt
        self.pause = pause
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="simulateur-capteurs")
        self.client.connect(hote, port)
        self.client.loop_start()

    def __call__(self, liste: list[Mesure]) -> None:
        for i, m in enumerate(sorted(liste, key=lambda m: m.time_utc), 1):
            self.client.publish(topic(m.parcelle, m.capteur), encoder(m), qos=1).wait_for_publish()
            if self.pause:
                time.sleep(self.pause)
            if i % 1000 == 0:
                print(f"  {i}/{len(liste)} messages publiés")

    def fermer(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()


def publier(liste: list[Mesure], hote: str, port: int, pause: float) -> None:
    p = Publieur(hote, port, pause)
    try:
        p(liste)
    finally:
        p.fermer()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temps-reel", action="store_true", help="rattrapage puis mesures en continu")
    ap.add_argument("--culture", default=None, choices=list(CROPS),
                    help="tomate par défaut ; blé dur par défaut en temps réel")
    ap.add_argument("--semis", help="obligatoire hors temps réel ; en temps réel : semis de la saison en cours")
    ap.add_argument("--fin", help="saison passée : dernier jour simulé exclu (le lundi de la recommandation)")
    ap.add_argument("--intervalle", type=float, default=60.0, help="temps réel : secondes entre deux mesures")
    ap.add_argument("--parcelle", default="p1", choices=list(SURFACES_HA))
    ap.add_argument("--biais-et0", type=float, default=1.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--direct", action="store_true", help="écrire dans la base sans passer par MQTT")
    ap.add_argument("--hote", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--pause", type=float, default=0.0, help="secondes entre deux messages MQTT")
    a = ap.parse_args(argv)

    from engine.data import load_daily
    culture = a.culture or ("ble_dur" if a.temps_reel else "tomate")
    crop, soil = CROPS[culture], Soil()

    if a.direct:
        from iot.stockage import enregistrer, url_base
        envoyer, fermer, cible = enregistrer, (lambda: None), url_base()
    else:
        pub = Publieur(a.hote, a.port, a.pause)
        envoyer, fermer, cible = pub, pub.fermer, f"MQTT {a.hote}:{a.port}"

    try:
        if a.temps_reel:
            aujourd_hui = heure_locale(maintenant_utc()).normalize()
            semis = pd.Timestamp(a.semis) if a.semis else semis_saison_en_cours(culture, aujourd_hui)
            if (aujourd_hui - semis).days >= crop.season_length:
                ap.error(f"la saison semée le {semis:%d/%m/%Y} est déjà finie ({crop.season_length} jours)")
            print(f"Temps réel : {culture}, semis le {semis:%d/%m/%Y}, parcelle {a.parcelle} → {cible}")
            parcelle = ParcelleTempsReel(load_daily(), crop, soil, semis, a.parcelle, a.biais_et0, a.seed)
            boucle_temps_reel(parcelle, envoyer, a.intervalle)
        else:
            if not (a.semis and a.fin):
                ap.error("--semis et --fin sont obligatoires hors --temps-reel")
            verite = saison_reelle(load_daily(), crop, soil, pd.Timestamp(a.semis), pd.Timestamp(a.fin),
                                   a.biais_et0, seed=a.seed)
            liste = mesures(verite, soil, a.parcelle, seed=a.seed)
            print(f"{len(liste)} mesures simulées ({len(verite)} jours). Déficit réel en fin de période : "
                  f"{verite.dr.iloc[-1]:.1f} mm, irrigation réelle : {verite.irrigation_mm.sum() * 10:.0f} m³/ha.")
            envoyer(liste)
            print(f"Envoyé vers {cible}")
    except KeyboardInterrupt:
        print("\nArrêt du simulateur.")
    finally:
        fermer()


if __name__ == "__main__":
    main()
