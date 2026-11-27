"""Télécharge les données publiques de RTE (portail ODRÉ) et les agrège par jour.

Usage : python -m prevision_conso.telechargement

- Consommation électrique nationale (éCO2mix, données définitives, pas de 30 min)
  et prévision J-1 publiée par RTE, moyennées par jour (en MW).
- Température moyenne quotidienne des régions françaises, moyennée sur la France.

Le résultat est écrit dans data/conso_quotidienne.parquet.
"""
import io
from pathlib import Path

import pandas as pd
import requests

RACINE = Path(__file__).resolve().parents[2]
SORTIE = RACINE / "data" / "conso_quotidienne.parquet"
API = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{}/exports/csv"


def _exporter(jeu: str, params: dict) -> pd.DataFrame:
    r = requests.get(API.format(jeu), params={**params, "delimiter": ";"}, timeout=300,
                     headers={"User-Agent": "prevision-conso (projet etudiant)"})
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), sep=";")


def telecharger() -> pd.DataFrame:
    conso = _exporter("eco2mix-national-cons-def", {
        "select": "date, avg(consommation) as consommation_mw, avg(prevision_j1) as prevision_rte_j1_mw",
        "group_by": "date",
        "order_by": "date",
    })
    temp = _exporter("temperature-quotidienne-regionale", {
        "select": "date, avg(tmoy) as temperature_c",
        "group_by": "date",
        "order_by": "date",
    })
    # Les deux jeux n'écrivent pas la date de la même façon (« 2016-01-01 » et « 2016-01-01 00:00:00+00:00 »).
    for d in (conso, temp):
        d["date"] = pd.to_datetime(d["date"].astype(str).str[:10])
    df = conso.merge(temp, on="date", how="left")
    df = df.sort_values("date").dropna(subset=["consommation_mw"]).reset_index(drop=True)
    SORTIE.parent.mkdir(exist_ok=True)
    df.to_parquet(SORTIE, index=False)
    return df


if __name__ == "__main__":
    d = telecharger()
    print(f"{len(d)} jours, du {d.date.min():%d/%m/%Y} au {d.date.max():%d/%m/%Y} -> {SORTIE}")
    print(d.describe().round(1).to_string())
