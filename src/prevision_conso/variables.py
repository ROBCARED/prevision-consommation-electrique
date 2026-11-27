"""Chargement des données et variables explicatives (calendrier, température, retards)."""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[2]
FICHIER = RACINE / "data" / "conso_quotidienne.parquet"
CIBLE = "consommation_mw"
SEUIL_CHAUFFAGE = 15.0  # °C : en dessous, le chauffage électrique fait monter la consommation


def paques(annee: int) -> date:
    """Date de Pâques (algorithme de Meeus, calendrier grégorien)."""
    a, b, c = annee % 19, annee // 100, annee % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mois = (h + l - 7 * m + 114) // 31
    jour = (h + l - 7 * m + 114) % 31 + 1
    return date(annee, mois, jour)


def jours_feries(annee: int) -> set[date]:
    """Les 11 jours fériés de France métropolitaine."""
    p = paques(annee)
    fixes = [(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)]
    return {date(annee, m, j) for m, j in fixes} | {p + timedelta(days=1), p + timedelta(days=39), p + timedelta(days=50)}


def charger(depuis: str = "2016-01-01") -> pd.DataFrame:
    """Données quotidiennes depuis 2016 (première année avec la température)."""
    df = pd.read_parquet(FICHIER)
    df = df[df["date"] >= depuis].set_index("date").asfreq("D")
    df["temperature_c"] = df["temperature_c"].interpolate(limit=5)
    return df


def ajouter_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Variables connues la veille au soir pour prévoir le jour J.

    - calendrier du jour J (jour de semaine, saison, jour férié, pont, vacances de fin d'année) ;
    - température du jour J (observée ici : en pratique, ce serait la prévision météo de la veille) ;
    - consommation passée : J-1, J-7, J-14 et moyenne des 7 derniers jours (jamais le jour J lui-même).
    """
    x = pd.DataFrame(index=df.index)
    jours = df.index
    feries = set().union(*(jours_feries(a) for a in range(jours.year.min(), jours.year.max() + 1)))
    est_ferie = pd.Series([d.date() in feries for d in jours], index=jours)

    x["jour_semaine"] = jours.dayofweek
    x["jour_annee_sin"] = np.sin(2 * np.pi * jours.dayofyear / 365.25)
    x["jour_annee_cos"] = np.cos(2 * np.pi * jours.dayofyear / 365.25)
    x["ferie"] = est_ferie.astype(int)
    # Pont : jour ouvré coincé entre un jour férié et le week-end
    x["pont"] = (((jours.dayofweek == 0) & est_ferie.shift(-1, fill_value=False))
                 | ((jours.dayofweek == 4) & est_ferie.shift(1, fill_value=False))).astype(int)
    x["fin_annee"] = ((jours.month == 12) & (jours.day >= 24) | (jours.month == 1) & (jours.day <= 2)).astype(int)
    x["aout"] = (jours.month == 8).astype(int)

    t = df["temperature_c"]
    x["temperature_c"] = t
    x["degres_chauffage"] = (SEUIL_CHAUFFAGE - t).clip(lower=0)
    x["degres_clim"] = (t - 22).clip(lower=0)

    c = df[CIBLE]
    x["conso_j_1"] = c.shift(1)
    x["conso_j_7"] = c.shift(7)
    x["conso_j_14"] = c.shift(14)
    x["moyenne_7j"] = c.shift(1).rolling(7).mean()
    x["temperature_j_1"] = t.shift(1)
    return x
