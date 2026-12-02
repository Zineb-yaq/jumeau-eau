"""
Stockage des mesures de capteurs (table sensor_reading).

Base utilisée, par ordre de priorité :
1. IOT_DATABASE_URL ;
2. DATABASE_URL (le PostgreSQL du docker-compose) ;
3. data/capteurs.sqlite, pour travailler sans Docker.

La table est créée au premier usage. Un doublon (même parcelle, capteur, instant) est ignoré.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sqlalchemy import (Column, DateTime, Float, MetaData, String, Table, create_engine, select)
from sqlalchemy.engine import Engine

from iot.contrat import Mesure

SQLITE_DEFAUT = Path(__file__).resolve().parents[1] / "data" / "capteurs.sqlite"

metadata = MetaData()
sensor_reading = Table(
    "sensor_reading", metadata,
    Column("parcelle", String(40), primary_key=True),
    Column("capteur", String(40), primary_key=True),
    Column("time_utc", DateTime, primary_key=True),
    Column("valeur", Float, nullable=False),
    Column("unite", String(10), nullable=False),
    Column("batterie", Float),
)


def url_base() -> str:
    return os.getenv("IOT_DATABASE_URL") or os.getenv("DATABASE_URL") or f"sqlite:///{SQLITE_DEFAUT}"


@lru_cache(maxsize=4)
def moteur(url: str | None = None) -> Engine:
    e = create_engine(url or url_base())
    metadata.create_all(e)
    return e


def _insert(e: Engine):
    if e.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif e.dialect.name == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:
        raise RuntimeError(f"base non prise en charge : {e.dialect.name}")
    return insert(sensor_reading).on_conflict_do_nothing()


def enregistrer(mesures: list[Mesure], e: Engine | None = None) -> None:
    if not mesures:
        return
    e = e or moteur()
    rows = [dict(parcelle=m.parcelle, capteur=m.capteur, time_utc=m.time_utc, valeur=m.valeur,
                 unite=m.unite, batterie=m.batterie) for m in mesures]
    with e.begin() as cx:
        for i in range(0, len(rows), 5000):
            cx.execute(_insert(e), rows[i:i + 5000])


def lire(parcelle: str, debut_utc=None, fin_utc=None, e: Engine | None = None) -> pd.DataFrame:
    """Mesures d'une parcelle sur [debut_utc, fin_utc[, triées par instant."""
    e = e or moteur()
    q = select(sensor_reading).where(sensor_reading.c.parcelle == parcelle)
    if debut_utc is not None:
        q = q.where(sensor_reading.c.time_utc >= pd.Timestamp(debut_utc).to_pydatetime())
    if fin_utc is not None:
        q = q.where(sensor_reading.c.time_utc < pd.Timestamp(fin_utc).to_pydatetime())
    with e.connect() as cx:
        df = pd.read_sql(q.order_by(sensor_reading.c.time_utc), cx)
    df["time_utc"] = pd.to_datetime(df["time_utc"])
    return df


def dernieres(parcelle: str, e: Engine | None = None) -> pd.DataFrame:
    """Dernière mesure de chaque capteur de la parcelle."""
    df = lire(parcelle, e=e)
    if df.empty:
        return df
    return df.sort_values("time_utc").groupby("capteur", as_index=False).last()
