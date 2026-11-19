import pandas as pd
from sqlalchemy import create_engine

URL = "postgresql+psycopg2://jumeau:jumeau@localhost:5432/jumeau"


def test_meteo_chargee():
    engine = create_engine(URL)
    n = pd.read_sql("SELECT COUNT(*) AS n FROM weather_hourly", engine)["n"].iloc[0]
    assert n == 87672


def test_pluie_annuelle_plausible():
    engine = create_engine(URL)
    df = pd.read_sql(
        "SELECT EXTRACT(YEAR FROM date) AS an, SUM(precipitation_sum) AS pluie "
        "FROM weather_daily GROUP BY an", engine)
    assert 400 < df["pluie"].mean() < 700
    