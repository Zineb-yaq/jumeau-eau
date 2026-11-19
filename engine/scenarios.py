"""
Générateur de scénarios pour le Monte Carlo.

Un scénario = une suite possible de jours (ET0, pluie) + un prix de vente.

Deux sources météo :
- les prévisions d'ensemble (environ 50 membres sur 15 jours) pour le début ;
- l'historique : la même période du calendrier, prise dans d'autres années, pour la suite.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class WeatherScenarios:
    et0: np.ndarray    # (n_scénarios, n_jours) mm
    rain: np.ndarray   # (n_scénarios, n_jours) mm

    @property
    def shape(self):
        return self.et0.shape


def from_history(daily: pd.DataFrame, start, n_days: int, n_scenarios: int,
                 rng: np.random.Generator, exclude_year: int | None = None,
                 max_shift_days: int = 7) -> WeatherScenarios:
    """
    Tire n_scenarios fenêtres de n_days jours dans l'historique, à la même date du calendrier.

    daily : colonnes date, et0_fao_evapotranspiration, precipitation_sum
    exclude_year : année à exclure (obligatoire en backtest pour ne pas « voir le futur »)
    max_shift_days : décalage aléatoire de ± N jours pour varier les scénarios
    """
    d = daily.set_index(pd.to_datetime(daily["date"])).sort_index()
    start = pd.Timestamp(start)
    years = sorted(set(d.index.year) - {exclude_year} if exclude_year else set(d.index.year))
    et0 = np.empty((n_scenarios, n_days))
    rain = np.empty((n_scenarios, n_days))
    i = 0
    while i < n_scenarios:
        y = rng.choice(years)
        try:
            s = start.replace(year=int(y)) + pd.Timedelta(days=int(rng.integers(-max_shift_days,
                                                                               max_shift_days + 1)))
        except ValueError:                                  # 29 février
            continue
        w = d.loc[s: s + pd.Timedelta(days=n_days - 1)]
        if len(w) < n_days:
            continue
        et0[i] = w["et0_fao_evapotranspiration"].to_numpy()
        rain[i] = w["precipitation_sum"].to_numpy()
        i += 1
    return WeatherScenarios(et0, rain)


def from_ensemble(members_et0: np.ndarray, members_rain: np.ndarray, n_scenarios: int,
                  rng: np.random.Generator) -> WeatherScenarios:
    """Répartit les membres d'ensemble (n_membres, n_jours) sur n_scenarios par tirage."""
    idx = rng.integers(0, members_et0.shape[0], n_scenarios)
    return WeatherScenarios(members_et0[idx].copy(), members_rain[idx].copy())


def concat(first: WeatherScenarios, then: WeatherScenarios) -> WeatherScenarios:
    """Colle deux blocs de scénarios dans le temps (prévisions, puis historique)."""
    return WeatherScenarios(np.concatenate([first.et0, then.et0], axis=1),
                            np.concatenate([first.rain, then.rain], axis=1))


def sample_prices(mean: float, cv: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Prix lognormaux de moyenne `mean` et de coefficient de variation `cv`."""
    sigma = np.sqrt(np.log(1 + cv ** 2))
    mu = np.log(mean) - sigma ** 2 / 2
    return rng.lognormal(mu, sigma, n)
