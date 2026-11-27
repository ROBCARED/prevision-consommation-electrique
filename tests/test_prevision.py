"""Tests : calendrier, absence de fuite d'information du futur, qualité minimale du modèle."""
from datetime import date

import pandas as pd

from prevision_conso import modeles, variables as v


def test_paques_et_feries():
    assert v.paques(2024) == date(2024, 3, 31)
    assert v.paques(2026) == date(2026, 4, 5)
    f = v.jours_feries(2026)
    assert len(f) == 11
    assert date(2026, 5, 14) in f  # Ascension
    assert date(2026, 5, 25) in f  # lundi de Pentecôte


def test_aucune_information_du_futur():
    df = v.charger()
    x = v.ajouter_variables(df)
    jour = pd.Timestamp("2024-02-15")
    assert x.loc[jour, "conso_j_1"] == df.loc[jour - pd.Timedelta(days=1), v.CIBLE]
    assert x.loc[jour, "conso_j_7"] == df.loc[jour - pd.Timedelta(days=7), v.CIBLE]
    # la moyenne sur 7 jours s'arrête la veille
    attendu = df.loc[jour - pd.Timedelta(days=7): jour - pd.Timedelta(days=1), v.CIBLE].mean()
    assert abs(x.loc[jour, "moyenne_7j"] - attendu) < 1e-6
    assert v.CIBLE not in modeles.COLONNES


def test_modele_bat_la_reference_naive():
    r = modeles.evaluer(rapide=True)["resultats_test"]
    naif = r["Naïf saisonnier (même jour, semaine précédente)"]["mape_pct"]
    assert r["Gradient boosting, température de la veille"]["mape_pct"] < naif / 2
    assert r["Gradient boosting avec température"]["mape_pct"] < 2.5
