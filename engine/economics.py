"""
Paramètres économiques par culture.

⚠️ VALEURS PROVISOIRES : ordres de grandeur à remplacer par des sources documentées
(rendements régionaux, prix de marché, coût réel de l'eau dans le Saïss).
Elles servent à faire tourner le moteur, pas à conclure.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Economics:
    yield_max_t_ha: float      # rendement maximal sans stress (t/ha)
    price_mean_dh_kg: float    # prix de vente moyen (DH/kg)
    price_cv: float            # variabilité du prix (écart-type / moyenne)
    water_cost_dh_m3: float    # coût de l'eau (pompage ou réseau), DH/m³
    fixed_cost_dh_ha: float    # autres coûts de la saison (DH/ha)


ECONOMICS = {
    "tomate": Economics(70.0, 2.5, 0.35, 1.0, 60_000),
    "oignon": Economics(40.0, 2.0, 0.40, 1.0, 35_000),
    "ble_dur": Economics(5.0, 3.5, 0.10, 1.0, 9_000),
}


def margin(relative_yield, price_dh_kg, water_m3_ha, econ: Economics):
    """Marge (DH/ha) = rendement × prix − coût de l'eau − coûts fixes."""
    revenue = econ.yield_max_t_ha * 1000 * relative_yield * price_dh_kg
    return revenue - water_m3_ha * econ.water_cost_dh_m3 - econ.fixed_cost_dh_ha
