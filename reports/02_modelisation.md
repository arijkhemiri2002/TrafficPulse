# Prédiction du volume de trafic

Les chiffres proviennent de `reports/tables/`, produits par `python main.py train`.

## 1. Protocole

1. Le preprocessing et les modèles sont ajustés sur le train (oct. 2012 – sept. 2016).
2. Chaque configuration est notée sur la validation (oct. 2016 – sept. 2017).
3. La configuration au RMSE le plus faible est retenue. Le RMSE pénalise davantage les grosses
   erreurs, les plus gênantes pour détecter une congestion.
4. Le modèle retenu est évalué une seule fois sur le test (oct. 2017 – sept. 2018).

Une validation croisée classique mélangerait passé et futur ; elle n'est donc pas utilisée. Les
prédictions négatives sont ramenées à 0.

**Référence naïve.** Le volume moyen du train pour la même heure et le même type de jour (ouvré ou
non). Un modèle n'a d'intérêt que s'il fait mieux.

## 2. Comparaison sur la validation

Meilleure configuration de chaque modèle :

| Modèle | Configuration | MAE | RMSE | R² | Entraînement |
|---|---|---|---|---|---|
| Référence naïve | – | 308,2 | 463,6 | 0,944 | – |
| Linear Regression | regParam=10 | 295,7 | 432,4 | 0,951 | 0,2 s |
| Gradient-Boosted Trees | 100 arbres, profondeur 5 | 257,5 | 385,0 | 0,961 | 27 s |
| **Random Forest** | 100 arbres, profondeur 15, 70 % des variables par division | **241,8** | **376,3** | **0,963** | 52 s |

Les 11 configurations figurent dans `modeles_validation.csv`.

![Comparaison](figures/09_comparaison_modeles.png)

**Interprétation.**

- La référence atteint déjà un R² de 0,944 : le trafic est très régulier. Le R² seul est donc peu
  parlant ici, et la MAE montre mieux le gain (-22 % pour le Random Forest).
- La régression linéaire est compétitive grâce à l'encodage `hour_profile`, qui lui fournit le
  profil horaire.
- Pour les GBT, ajouter des arbres ou de la profondeur dégrade la validation : c'est un signe de
  surapprentissage.
- Pour le Random Forest, examiner 70 % des variables à chaque division aide nettement, car
  l'heure domine et doit être souvent disponible.

## 3. Résultat final sur le test

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Référence naïve | 308,0 | 487,4 | 0,939 |
| **Random Forest** | **230,4** | **395,4** | **0,960** |

Le score est proche de celui de la validation : le modèle se généralise à une année inconnue.
L'erreur absolue moyenne représente environ 7 % du volume moyen (3 323 véhicules par heure).

![Réel et prédit](figures/10_reel_predit.png)

## 4. Analyse des erreurs sur le test

Cette analyse est descriptive ; elle n'a servi à modifier aucun modèle.

| Situation | MAE | Biais (prédit moins réel) |
|---|---|---|
| Jours ordinaires | 222 | -32 |
| Jours fériés | 520 | +110 |
| Neige | 440 | +194 |
| Pluie | 206 | -44 |

- **Jours fériés :** le modèle reçoit un simple indicateur, alors que l'effet réel va de -50 %
  (Noël) à -1 % (Columbus Day).
- **Neige :** le modèle surestime le trafic, car l'intensité de la neige n'est pas connue.
- **Heures :** l'erreur est maximale à 16 h (397), heure du plus fort volume.

![Erreur par heure](figures/11_erreur_par_heure.png)

L'heure concentre 87 % de l'importance, devant le jour de la semaine (7 %). La météo compte très
peu, ce qui confirme l'analyse exploratoire.

![Importance](figures/12_importance.png)

## 5. Limites

- Le modèle estime un trafic habituel. Il ne peut pas anticiper un accident, une fermeture ou un
  événement exceptionnel.
- Le meilleur Random Forest est à la limite de la grille testée (profondeur 15, 70 %). Une grille
  plus large pourrait l'améliorer, mais la modifier après avoir vu le test fausserait l'évaluation.
- Le modèle final n'est pas réentraîné sur train et validation réunis, pour que le modèle
  sauvegardé soit exactement celui qui a été évalué.

## 6. Sauvegarde et utilisation

Le pipeline complet, preprocessing compris, est enregistré dans `models/traffic_regression/` avec
ses métadonnées (paramètres, métriques, découpage, date).

```
python main.py predict --date 2018-07-10T17:00 --temp 25 --clouds 20 --weather Clear
```
