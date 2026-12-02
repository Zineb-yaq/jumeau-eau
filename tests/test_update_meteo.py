from datetime import date

import pandas as pd

from ingestion.update_meteo import DAILY, check, combine


def _frame(start, n, source, tmax=25.0):
    d = pd.DataFrame({"date": pd.date_range(start, periods=n, freq="D")})
    for c in DAILY:
        d[c] = 1.0
    d["temperature_2m_max"], d["temperature_2m_min"] = tmax, 10.0
    return d.assign(source=source)


def test_archive_prioritaire_et_completee_par_les_derniers_jours():
    archive = _frame("2026-11-01", 13, "archive")             # 1 au 13 novembre
    recent = _frame("2026-11-06", 14, "prevision_passee")     # 6 au 19 novembre
    d = combine(archive, recent, today=date(2026, 11, 19))
    assert d["date"].max() == pd.Timestamp("2026-11-18")      # s'arrête à hier
    assert d.loc[d.date <= "2026-11-13", "source"].eq("archive").all()
    assert d.loc[d.date > "2026-11-13", "source"].eq("prevision_passee").all()
    assert check(d) == []


def test_jours_incomplets_retires():
    archive = _frame("2026-11-01", 5, "archive")
    archive.loc[4, "precipitation_sum"] = None
    d = combine(archive, archive.iloc[0:0], today=date(2026, 11, 30))
    assert len(d) == 4


def test_controles_detectent_les_problemes():
    d = _frame("2026-11-01", 5, "archive", tmax=5.0)          # Tmax < Tmin
    d = d.drop(index=2)                                        # un jour manquant
    problems = check(d)
    assert any("manquants" in p for p in problems)
    assert any("Tmax < Tmin" in p for p in problems)
