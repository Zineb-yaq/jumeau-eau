"""
Met à jour la météo RÉELLE de Meknès, du 1er janvier 2015 jusqu'à hier.

Deux sources Open-Meteo, combinées :
- l'archive (réanalyse ERA5) : fiable, mais disponible avec environ 5 jours de retard ;
- l'API de prévision avec `past_days` : couvre les derniers jours manquants.

Résultat : data/meteo_meknes_reel.csv, que le jumeau lit en priorité (voir engine/data.py).
À relancer chaque jour, ou au moins chaque lundi avant la recommandation.

    python -m ingestion.update_meteo
"""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 33.8935, -5.5473
START = date(2015, 1, 1)
OUT = Path(__file__).resolve().parents[1] / "data" / "meteo_meknes_reel.csv"
DAILY = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "et0_fao_evapotranspiration"]
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_DELAY_DAYS = 6


def _get(url: str, **params) -> pd.DataFrame:
    params = {"latitude": LAT, "longitude": LON, "daily": ",".join(DAILY),
              "timezone": "Africa/Casablanca", **params}
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
    d["date"] = pd.to_datetime(d["date"])
    return d


def fetch_archive(end: date) -> pd.DataFrame:
    return _get(ARCHIVE_URL, start_date=START.isoformat(), end_date=end.isoformat()).assign(source="archive")


def fetch_recent(past_days: int = 14) -> pd.DataFrame:
    return _get(FORECAST_URL, past_days=past_days, forecast_days=1).assign(source="prevision_passee")


def combine(archive: pd.DataFrame, recent: pd.DataFrame, today: date) -> pd.DataFrame:
    """
    Garde l'archive quand elle existe, complète avec les derniers jours,
    s'arrête à hier (aujourd'hui n'est pas terminé) et retire les jours incomplets.
    """
    d = pd.concat([archive, recent]).dropna(subset=DAILY)
    d = d.drop_duplicates("date", keep="first")          # l'archive passe en premier
    d = d[d["date"] < pd.Timestamp(today)].sort_values("date").reset_index(drop=True)
    return d[["date", *DAILY, "source"]]


def check(d: pd.DataFrame) -> list[str]:
    """Contrôles de vraisemblance avant d'écrire le fichier."""
    problems = []
    full = pd.date_range(d["date"].min(), d["date"].max(), freq="D")
    if len(full) != len(d):
        problems.append(f"{len(full) - len(d)} jours manquants")
    if (d["temperature_2m_max"] < d["temperature_2m_min"]).any():
        problems.append("Tmax < Tmin sur certains jours")
    if not d["temperature_2m_max"].between(-10, 50).all():
        problems.append("températures hors de [-10, 50] °C")
    if (d["precipitation_sum"] < 0).any() or (d["et0_fao_evapotranspiration"] < 0).any():
        problems.append("valeurs négatives de pluie ou d'ET0")
    return problems


def main():
    today = date.today()
    archive = fetch_archive(today - timedelta(days=ARCHIVE_DELAY_DAYS))
    recent = fetch_recent()
    d = combine(archive, recent, today)
    problems = check(d)
    d.assign(date=d["date"].dt.date).to_csv(OUT, index=False)

    annual = d[d.date.dt.year < today.year].groupby(d.date.dt.year)["precipitation_sum"].sum()
    print(f"{len(d)} jours enregistrés dans {OUT.name}, "
          f"du {d.date.min():%d/%m/%Y} au {d.date.max():%d/%m/%Y}")
    print(f"Derniers jours issus de l'API de prévision : {(d.source == 'prevision_passee').sum()}")
    print(f"Pluie annuelle moyenne (années complètes) : {annual.mean():.0f} mm "
          f"(normale 1991-2020 de la station de Meknès : environ 454 mm)")
    print("Contrôles :", "OK" if not problems else " | ".join(problems))


if __name__ == "__main__":
    main()
