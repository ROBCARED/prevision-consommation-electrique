"""Exploration statistique de la série : tendance, saisonnalités, lien avec la température.

Usage : python -m prevision_conso.exploration
Écrit les figures dans figures/ et les chiffres clés dans figures/exploration.json.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

from prevision_conso import variables as v

FIG = v.RACINE / "figures"
BLEU, GRIS = "#1d5fd1", "#8a9cad"


def explorer() -> dict:
    FIG.mkdir(exist_ok=True)
    df = v.charger()
    c = df[v.CIBLE].dropna() / 1000  # en GW

    # 1. Décomposition STL : tendance + saisonnalité annuelle + reste
    stl = STL(c, period=365, robust=True).fit()
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for a, (s, titre) in zip(ax, [(c, "Consommation moyenne quotidienne (GW)"), (stl.trend, "Tendance"), (stl.seasonal, "Saisonnalité annuelle")]):
        a.plot(s.index, s.values, color=BLEU, lw=0.8)
        a.set_title(titre, loc="left", fontsize=10)
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "decomposition.png", dpi=130); plt.close(fig)

    # 2. Profil hebdomadaire
    semaine = c.groupby(c.index.dayofweek).mean()
    fig, a = plt.subplots(figsize=(7, 3.5))
    a.bar(["lun", "mar", "mer", "jeu", "ven", "sam", "dim"], semaine.values, color=[BLEU] * 5 + [GRIS] * 2)
    a.set_ylim(semaine.min() * 0.9, semaine.max() * 1.03); a.set_title("Consommation moyenne par jour de la semaine (GW)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "semaine.png", dpi=130); plt.close(fig)

    # 3. Thermosensibilité : consommation selon la température, jours ouvrés hors août
    x = v.ajouter_variables(df)
    ouvres = df[(x["jour_semaine"] < 5) & (x["ferie"] == 0) & (x["aout"] == 0)].dropna(subset=["temperature_c", v.CIBLE])
    froid = ouvres[ouvres["temperature_c"] < v.SEUIL_CHAUFFAGE]
    pente, ordonnee = np.polyfit(froid["temperature_c"], froid[v.CIBLE], 1)
    fig, a = plt.subplots(figsize=(7, 4.5))
    a.scatter(ouvres["temperature_c"], ouvres[v.CIBLE] / 1000, s=4, alpha=0.35, color=BLEU)
    xs = np.linspace(froid["temperature_c"].min(), v.SEUIL_CHAUFFAGE, 50)
    a.plot(xs, (pente * xs + ordonnee) / 1000, color="#c8481f", lw=2, label=f"{abs(pente):,.0f} MW par °C en moins".replace(",", " "))
    a.set_xlabel("Température moyenne France (°C)"); a.set_ylabel("GW"); a.legend(); a.grid(alpha=0.3)
    a.set_title("Plus il fait froid, plus la France consomme (jours ouvrés)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "temperature.png", dpi=130); plt.close(fig)

    # 4. Stationnarité (test de Dickey-Fuller augmenté)
    adf_brut = adfuller(c, autolag="AIC", result_object=False)[1]
    adf_diff7 = adfuller(c.diff(7).dropna(), autolag="AIC", result_object=False)[1]

    chiffres = {
        "jours": int(len(c)),
        "periode": f"{c.index.min():%d/%m/%Y} – {c.index.max():%d/%m/%Y}",
        "conso_moyenne_gw": round(float(c.mean()), 1),
        "ecart_hiver_ete_gw": round(float(c.groupby(c.index.month).mean().max() - c.groupby(c.index.month).mean().min()), 1),
        "baisse_week_end_pct": round(float(1 - semaine.iloc[5:].mean() / semaine.iloc[:5].mean()) * 100, 1),
        "thermosensibilite_mw_par_degre": round(float(-pente)),
        "adf_pvalue_serie_brute": round(float(adf_brut), 4),
        "adf_pvalue_difference_7j": round(float(adf_diff7), 6),
    }
    (FIG / "exploration.json").write_text(json.dumps(chiffres, indent=2, ensure_ascii=False), encoding="utf-8")
    return chiffres


if __name__ == "__main__":
    print(json.dumps(explorer(), indent=2, ensure_ascii=False))
