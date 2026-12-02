"""
Accès aux données météo journalières, par ordre de priorité :

1. PostgreSQL, si la variable d'environnement DATABASE_URL existe (table weather_daily) ;
2. data/meteo_meknes_reel.csv : la vraie météo Open-Meteo (python -m ingestion.update_meteo) ;
3. data/meteo_meknes_2015_2024.csv : la base simulée de démonstration.

Exemple (PowerShell) :
    $env:DATABASE_URL = "postgresql+psycopg2://jumeau:jumeau@localhost:5432/jumeau"
"""
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CSV_REEL = DATA_DIR / "meteo_meknes_reel.csv"
CSV_SIMULE = DATA_DIR / "meteo_meknes_2015_2024.csv"
COLUMNS = ["date", "et0_fao_evapotranspiration", "precipitation_sum",
           "temperature_2m_max", "temperature_2m_min"]


def source_name() -> str:
    if os.getenv("DATABASE_URL"):
        return "PostgreSQL"
    if CSV_REEL.exists():
        return f"Open-Meteo réel ({CSV_REEL.name})"
    return f"Simulée ({CSV_SIMULE.name})"


@lru_cache(maxsize=1)
def load_daily() -> pd.DataFrame:
    url = os.getenv("DATABASE_URL")
    if url:
        from sqlalchemy import create_engine
        df = pd.read_sql(f"SELECT {', '.join(COLUMNS)} FROM weather_daily "
                         "WHERE station_id = 1 ORDER BY date", create_engine(url))
    else:
        df = pd.read_csv(CSV_REEL if CSV_REEL.exists() else CSV_SIMULE, usecols=COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


def is_simulated() -> bool:
    return not os.getenv("DATABASE_URL") and not CSV_REEL.exists()
