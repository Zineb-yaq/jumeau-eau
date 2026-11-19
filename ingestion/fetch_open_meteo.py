"""
Récupère les VRAIES données météo HORAIRES de Meknès (archive Open-Meteo, ERA5),
recalcule les agrégats journaliers et remplace les données simulées
(data_source = 'open-meteo_era5'). Horodatage UTC, comme les données simulées.

Usage :
    pip install requests pandas sqlalchemy psycopg2-binary
    python fetch_open_meteo.py                              # SQLite : meteo_meknes.db
    python fetch_open_meteo.py postgresql+psycopg2://user:pwd@localhost:5432/jumeau
"""
import sys

import pandas as pd
import requests
from sqlalchemy import create_engine, text

from generate_hourly import daily_from_hourly

LAT, LON = 33.8935, -5.5473
START, END = "2015-01-01", "2024-12-31"
URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "precipitation", "rain", "wind_speed_10m", "wind_direction_10m",
    "shortwave_radiation", "et0_fao_evapotranspiration",
    "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm",
]


def fetch():
    params = {"latitude": LAT, "longitude": LON, "start_date": START, "end_date": END,
              "hourly": ",".join(HOURLY), "timezone": "GMT"}
    r = requests.get(URL, params=params, timeout=300)
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    h["time_utc"] = pd.to_datetime(h.pop("time"))
    h["relative_humidity_2m"] = h["relative_humidity_2m"].round().astype("Int64")
    h["wind_direction_10m"] = h["wind_direction_10m"].round().astype("Int64")
    h.insert(0, "station_id", 1)
    h["data_source"] = "open-meteo_era5"
    return h[["station_id", "time_utc", *HOURLY, "data_source"]]


def load(hourly, daily, db_url):
    engine = create_engine(db_url)
    with engine.begin() as con:
        con.execute(text("DELETE FROM weather_hourly WHERE station_id = 1"))
        con.execute(text("DELETE FROM weather_daily WHERE station_id = 1"))
    hourly.to_sql("weather_hourly", engine, if_exists="append", index=False, method="multi", chunksize=2000)
    daily.assign(data_source="open-meteo_era5").to_sql(
        "weather_daily", engine, if_exists="append", index=False, method="multi", chunksize=1000)
    print(f"{len(hourly)} heures et {len(daily)} jours chargés dans {db_url}")


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "sqlite:///meteo_meknes.db"
    h = fetch()
    d = daily_from_hourly(h)
    h.to_csv("meteo_meknes_horaire_open_meteo.csv", index=False)
    load(h, d, url)
