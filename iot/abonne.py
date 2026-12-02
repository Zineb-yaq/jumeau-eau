"""
Abonné MQTT : reçoit les mesures des capteurs, les vérifie et les enregistre.

    python -m iot.abonne                 # broker localhost:1883 (docker compose up mosquitto)
    python -m iot.abonne --hote 192.168.1.10 --utilisateur jumeau --mot-de-passe ...

Les messages invalides sont journalisés puis ignorés : un capteur défaillant ne bloque pas les autres.
Les mesures sont écrites par lots (toutes les 2 s ou 500 mesures) pour tenir le débit.
"""
from __future__ import annotations

import argparse
import logging
import threading
import time

from iot.contrat import TOPIC_ABONNEMENT, Mesure, decoder

log = logging.getLogger("iot.abonne")


class Tampon:
    """Accumule les mesures et les écrit par lots."""

    def __init__(self, ecrire, taille: int = 500, delai_s: float = 2.0):
        self.ecrire, self.taille, self.delai_s = ecrire, taille, delai_s
        self._lot: list[Mesure] = []
        self._verrou = threading.Lock()
        self._dernier = time.monotonic()
        self.n_ok = self.n_rejet = 0

    def recevoir(self, topic: str, payload: bytes) -> None:
        try:
            m = decoder(topic, payload)
        except ValueError as e:
            self.n_rejet += 1
            log.warning("message rejeté (%s) : %s", topic, e)
            return
        with self._verrou:
            self._lot.append(m)
            self.n_ok += 1
            plein = len(self._lot) >= self.taille
        if plein:
            self.vider()

    def vider(self, force: bool = False) -> None:
        with self._verrou:
            if not self._lot or (not force and len(self._lot) < self.taille
                                 and time.monotonic() - self._dernier < self.delai_s):
                return
            lot, self._lot = self._lot, []
            self._dernier = time.monotonic()
        try:
            self.ecrire(lot)
            log.info("%d mesures enregistrées (total %d, rejets %d)", len(lot), self.n_ok, self.n_rejet)
        except Exception:
            log.exception("écriture impossible, %d mesures remises en attente", len(lot))
            with self._verrou:
                self._lot[:0] = lot


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hote", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--utilisateur")
    ap.add_argument("--mot-de-passe")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import paho.mqtt.client as mqtt
    from iot.stockage import enregistrer, moteur, url_base

    moteur()                                     # échoue tout de suite si la base est inaccessible
    tampon = Tampon(enregistrer)

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("connexion refusée : %s", reason_code)
            return
        client.subscribe(TOPIC_ABONNEMENT, qos=1)
        log.info("abonné à %s sur %s:%d, écriture dans %s", TOPIC_ABONNEMENT, a.hote, a.port, url_base())

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="jumeau-abonne", clean_session=False)
    if a.utilisateur:
        client.username_pw_set(a.utilisateur, a.mot_de_passe)
    client.on_connect = on_connect
    client.on_message = lambda c, u, msg: tampon.recevoir(msg.topic, msg.payload)
    client.reconnect_delay_set(1, 60)
    client.connect(a.hote, a.port)
    client.loop_start()
    try:
        while True:
            time.sleep(1)
            tampon.vider()
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        tampon.vider(force=True)
        client.disconnect()


if __name__ == "__main__":
    main()
