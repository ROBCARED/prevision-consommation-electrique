"""Prévoit la consommation du lendemain et compare les modèles à la prévision officielle de RTE.

Usage :
    python -m prevision_conso.modeles            # évaluation complète
    python -m prevision_conso.modeles --rapide   # sans SARIMAX ni validation par année (tests, CI)

Évaluation :
- jeu de test : les 12 derniers mois (jamais vus à l'entraînement) ;
- validation temporelle : on entraîne sur les années passées et on teste l'année suivante,
  pour chaque année de 2020 à 2025 (on ne mélange jamais passé et futur).
"""
import argparse
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from prevision_conso import variables as v

FIG = v.RACINE / "figures"
COLONNES = ["jour_semaine", "jour_annee_sin", "jour_annee_cos", "ferie", "pont", "fin_annee", "aout",
            "temperature_c", "degres_chauffage", "degres_clim", "conso_j_1", "conso_j_7", "conso_j_14",
            "moyenne_7j", "temperature_j_1"]
SANS_METEO = [c for c in COLONNES if not c.startswith(("temperature", "degres"))]
# Version réaliste : seulement la température déjà observée la veille (aucune prévision météo).
METEO_VEILLE = SANS_METEO + ["temperature_j_1"]


def mesurer(vrai: pd.Series, pred: pd.Series) -> dict:
    e = (pred - vrai).dropna()
    vrai = vrai.loc[e.index]
    return {"mape_pct": round(float((e.abs() / vrai).mean() * 100), 2),
            "mae_mw": round(float(e.abs().mean())),
            "erreur_max_mw": round(float(e.abs().max()))}


def jeu_complet() -> pd.DataFrame:
    df = v.charger()
    x = v.ajouter_variables(df)
    x[v.CIBLE] = df[v.CIBLE]
    x["prevision_rte_j1_mw"] = df["prevision_rte_j1_mw"]
    return x.dropna(subset=COLONNES + [v.CIBLE])


def gradient_boosting(colonnes):
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                         categorical_features=[colonnes.index("jour_semaine")], random_state=42)


def predire_tabulaire(modele, colonnes, train, test):
    modele.fit(train[colonnes], train[v.CIBLE])
    return pd.Series(modele.predict(test[colonnes]), index=test.index)


def predire_sarimax(train, test):
    """SARIMA hebdomadaire + température et calendrier en variables exogènes.
    Ajusté une fois sur l'entraînement, puis mis à jour jour après jour avec les vraies valeurs (sans réestimation)."""
    exo = ["degres_chauffage", "degres_clim", "ferie", "pont", "fin_annee", "aout"]
    recent = train.iloc[-3 * 365:]  # 3 ans suffisent et accélèrent l'ajustement
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(recent[v.CIBLE], exog=recent[exo], order=(2, 0, 1), seasonal_order=(1, 1, 1, 7)).fit(disp=False)
        res = res.append(test[v.CIBLE], exog=test[exo], refit=False)
        pred = res.predict(start=test.index[0], end=test.index[-1], exog=test[exo])
    return pd.Series(pred.values, index=test.index)


def evaluer(rapide: bool = False) -> dict:
    FIG.mkdir(exist_ok=True)
    d = jeu_complet()
    debut_test = d.index.max() - pd.Timedelta(days=364)
    train, test = d[d.index < debut_test], d[d.index >= debut_test]

    preds = {
        "Naïf saisonnier (même jour, semaine précédente)": test["conso_j_7"],
        "Régression linéaire (Ridge)": predire_tabulaire(make_pipeline(StandardScaler(), Ridge(alpha=1.0)), COLONNES, train, test),
        "Gradient boosting sans météo": predire_tabulaire(gradient_boosting(SANS_METEO), SANS_METEO, train, test),
        "Gradient boosting, température de la veille": predire_tabulaire(gradient_boosting(METEO_VEILLE), METEO_VEILLE, train, test),
        "Gradient boosting avec température": predire_tabulaire(gradient_boosting(COLONNES), COLONNES, train, test),
    }
    if not rapide:
        preds["SARIMAX hebdomadaire + température"] = predire_sarimax(train, test)
    preds["Prévision officielle RTE (J-1)"] = test["prevision_rte_j1_mw"]

    resultats = {nom: mesurer(test[v.CIBLE], p) for nom, p in preds.items()}
    for nom, m in resultats.items():
        mae = f"{m['mae_mw']:,}".replace(",", " ")
        print(f"{nom:<52} MAPE {m['mape_pct']:5.2f} %   MAE {mae:>6} MW")

    validation = {}
    if not rapide:
        for annee in range(2020, 2026):
            tr = d[d.index.year < annee]
            te = d[d.index.year == annee]
            gb = mesurer(te[v.CIBLE], predire_tabulaire(gradient_boosting(COLONNES), COLONNES, tr, te))
            gbv = mesurer(te[v.CIBLE], predire_tabulaire(gradient_boosting(METEO_VEILLE), METEO_VEILLE, tr, te))
            validation[str(annee)] = {"gradient_boosting": gb["mape_pct"], "gradient_boosting_temperature_veille": gbv["mape_pct"],
                                      "naif": mesurer(te[v.CIBLE], te["conso_j_7"])["mape_pct"],
                                      "rte": mesurer(te[v.CIBLE], te["prevision_rte_j1_mw"])["mape_pct"]}
        print("\nValidation par année (MAPE %) :", json.dumps(validation, ensure_ascii=False))

    # Figure : 3 mois d'hiver du jeu de test
    meilleur = "Gradient boosting avec température"
    hiver = test.loc[test.index[0] + pd.Timedelta(days=90): test.index[0] + pd.Timedelta(days=180)]
    fig, a = plt.subplots(figsize=(10, 4))
    a.plot(hiver.index, hiver[v.CIBLE] / 1000, color="#0f2a44", lw=1.6, label="Consommation réelle")
    a.plot(hiver.index, preds[meilleur].loc[hiver.index] / 1000, color="#1d5fd1", lw=1.2, ls="--", label="Prévision du modèle")
    a.plot(hiver.index, hiver["prevision_rte_j1_mw"] / 1000, color="#c8481f", lw=1, alpha=0.7, label="Prévision RTE J-1")
    a.set_ylabel("GW"); a.grid(alpha=0.3); a.legend(loc="upper right", fontsize=8)
    a.set_title("Prévision du lendemain sur trois mois d'hiver (jeu de test)", loc="left", fontsize=10)
    fig.tight_layout()
    if not rapide:
        fig.savefig(FIG / "prevision_hiver.png", dpi=130)
    plt.close(fig)

    sortie = {"periode_test": f"{test.index[0]:%d/%m/%Y} – {test.index[-1]:%d/%m/%Y}",
              "jours_entrainement": int(len(train)), "resultats_test": resultats, "validation_par_annee": validation,
              "rapide": rapide,
              "avertissement": "Les modèles « avec température » utilisent la température observée du jour prévu : c'est une météo parfaite, que RTE n'a pas. La comparaison équitable avec RTE est la version « température de la veille »."}
    if not rapide:  # le mode rapide (tests, CI) n'écrase pas les résultats publiés
        (FIG / "resultats.json").write_text(json.dumps(sortie, indent=2, ensure_ascii=False), encoding="utf-8")
    return sortie


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--rapide", action="store_true")
    evaluer(rapide=a.parse_args().rapide)
