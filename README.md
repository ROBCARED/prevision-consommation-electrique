# Prévoir la consommation électrique française du lendemain

Prévision de la consommation électrique moyenne de la France pour le jour suivant, à partir des données publiques de RTE. Les modèles sont comparés à une référence naïve et à la **prévision officielle publiée par RTE la veille**.

Projet de séries temporelles : décomposition, saisonnalités, test de stationnarité, thermosensibilité, SARIMAX, gradient boosting et validation temporelle.

## Résultats

Jeu de test : les 12 derniers mois disponibles (1er septembre 2025 – 31 août 2026), jamais vus à l'entraînement. Le modèle est entraîné sur 2016 – août 2025.

| Modèle | Erreur moyenne (MAPE) | Erreur moyenne (MW) |
|---|---|---|
| Naïf : même jour de la semaine précédente | 6,13 % | 3 310 |
| Gradient boosting sans aucune température | 2,31 % | 1 236 |
| **Gradient boosting avec la température de la veille** | **2,08 %** | **1 109** |
| Régression linéaire (Ridge) avec la température du jour | 2,00 % | 1 003 |
| SARIMAX hebdomadaire avec la température du jour | 1,77 % | 915 |
| Gradient boosting avec la température du jour | 1,37 % | 714 |
| Prévision officielle RTE de la veille (moyenne quotidienne) | 2,39 % | 1 179 |

### Lire ce tableau honnêtement

- **Les modèles « avec la température du jour » trichent un peu.** Ils utilisent la température réellement observée le jour prévu : c'est une météo parfaite, que personne n'a la veille. En production, il faudrait la remplacer par une prévision météo, moins précise.
- **La comparaison équitable avec RTE est la ligne en gras**, qui n'utilise que la température déjà observée la veille.
- **RTE ne fait pas la même chose** : il prévoit chaque demi-heure, avec ses propres prévisions météo et beaucoup plus d'informations. Je compare ici seulement la moyenne de la journée.

### Validation par année

On entraîne sur toutes les années précédentes, puis on teste l'année suivante (MAPE en %) :

| Année testée | Gradient boosting, température de la veille | Prévision RTE J-1 | Naïf |
|---|---|---|---|
| 2020 | 3,12 | 1,17 | 5,80 |
| 2021 | 2,13 | 1,22 | 6,81 |
| 2022 | 2,28 | 1,48 | 6,24 |
| 2023 | 2,25 | 2,48 | 6,25 |
| 2024 | 2,02 | 2,41 | 5,81 |
| 2025 | 2,11 | 2,27 | 6,04 |

Mon modèle reste stable autour de 2 %. RTE est nettement meilleur sur 2020 – 2022, mais son écart avec la consommation définitive augmente à partir de 2023. Je n'ai pas vérifié pourquoi : un changement de périmètre entre la prévision et les données définitives est possible. 2020 est l'année la plus difficile pour mon modèle, car les confinements ont cassé les habitudes de consommation qu'il avait apprises.

![Prévision sur trois mois d'hiver](figures/prevision_hiver.png)

## Ce que montre l'exploration

| Constat | Valeur |
|---|---|
| Consommation moyenne (2016 – 2026) | 52,3 GW |
| Écart entre le mois le plus froid et le plus chaud | 26 GW |
| Baisse le week-end | −10,6 % |
| Thermosensibilité sous 15 °C (jours ouvrés) | **2 363 MW de plus par degré en moins** |
| Test de Dickey-Fuller augmenté (série brute) | p = 0,0004 : on rejette la racine unitaire |

La thermosensibilité trouvée est du même ordre que celle publiée par RTE (environ 2 400 MW par degré), ce qui valide les données et la méthode.

![Consommation et température](figures/temperature.png)

![Décomposition de la série](figures/decomposition.png)

## Méthode

- **Données** : consommation nationale éCO2mix (données définitives, pas de 30 minutes) et prévision J-1 de RTE, moyennées par jour ; température moyenne quotidienne des régions françaises, moyennée sur la France. Source : portail ODRÉ (open data réseaux énergies).
- **Variables** : jour de la semaine, saison (sinus et cosinus du jour de l'année), jours fériés calculés (dont Pâques par l'algorithme de Meeus), ponts, fin d'année, août, degrés-jours de chauffage et de climatisation, consommation de la veille, d'il y a 7 et 14 jours, moyenne des 7 derniers jours.
- **Aucune fuite du futur** : toutes les valeurs passées sont décalées d'au moins un jour, et un test le vérifie.
- **SARIMAX** : saisonnalité hebdomadaire (2,0,1)(1,1,1,7), avec la température et le calendrier en variables exogènes ; ajusté une fois, puis mis à jour jour après jour avec les vraies valeurs.
- **Validation temporelle** : on ne mélange jamais passé et futur ; chaque année est prédite par un modèle entraîné uniquement sur les années précédentes.

## Lancer le projet

```bash
make installer     # environnement Python
make donnees       # (facultatif) retélécharge les données depuis ODRÉ
make exploration   # figures et chiffres de l'exploration
make modeles       # comparaison complète des modèles (environ 1 minute)
make tests         # tests : calendrier, absence de fuite, qualité minimale
```

| Fichier | Rôle |
|---|---|
| `src/prevision_conso/telechargement.py` | Récupère et agrège les données RTE et la température |
| `src/prevision_conso/variables.py` | Calendrier, jours fériés, températures et valeurs passées |
| `src/prevision_conso/exploration.py` | Décomposition STL, profil hebdomadaire, thermosensibilité, test de stationnarité |
| `src/prevision_conso/modeles.py` | Modèles, évaluation sur l'année de test et validation par année |
| `.github/workflows/ci.yml` | À chaque modification : exploration et tests |

## Ce que j'en retiens

- **Toujours comparer à une référence**, ici le jour équivalent de la semaine précédente (6 % d'erreur) : sans elle, impossible de dire si 2 % est bon.
- **La météo explique l'essentiel** : passer de « pas de température » à « température du jour » fait tomber l'erreur de 2,3 % à 1,4 %. La qualité de la prévision météo est donc décisive.
- **Attention aux comparaisons trop flatteuses** : battre RTE avec une météo parfaite ne prouve rien ; il faut comparer à information égale.
- **Une seule année de test peut tromper** : la validation par année montre que RTE fait bien mieux que mon modèle certaines années.

## Technologies

Python, pandas, statsmodels (STL, SARIMAX, test de Dickey-Fuller), scikit-learn, matplotlib, pytest, GitHub Actions.
