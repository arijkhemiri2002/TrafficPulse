# Détection de la congestion

Les chiffres proviennent de `reports/tables/`, produits par `python main.py train-congestion`.

## 1. Régression ou classification ?

| | Prédiction du volume | Catégorisation de la congestion |
|---|---|---|
| Type de tâche | Régression | Classification |
| Sortie | Un nombre de véhicules par heure | Un niveau : Faible, Modérée ou Élevée |
| Erreur | Une distance : prédire 4 900 au lieu de 5 000 est presque juste | Un niveau est juste ou faux, même tout près d'un seuil |
| Métriques | MAE, RMSE, R² | Accuracy, precision, recall, F1-score, matrice de confusion |
| Usage | Quantifier le trafic | Déclencher une alerte ou informer simplement |

## 2. Seuils

| Niveau | Volume (véhicules par heure) | Quantiles du train |
|---|---|---|
| Faible | jusqu'à 3 351 | jusqu'à la médiane |
| Modérée | de 3 352 à 4 962 | de la médiane au 3e quartile |
| Élevée | plus de 4 962 | quart des heures les plus chargées |

- **Pourquoi des quantiles ?** Le dataset ne contient ni vitesse, ni densité, ni capacité de la
  route. Les niveaux sont donc relatifs au trafic habituel de cet axe.
- **Pourquoi la médiane et le 3e quartile ?** Le niveau Élevée reprend la définition des heures de
  pointe de l'analyse exploratoire : un volume supérieur au troisième quartile.
- **Pas de fuite de données :** les quantiles sont calculés sur le train uniquement. Un test
  automatique vérifie que modifier la validation ou le test ne change pas les seuils.

![Niveaux par heure](figures/13_niveaux_par_heure.png)

## 3. Deux approches comparées sur la validation

1. **Volume prédit + seuils :** le modèle de régression prédit un volume, converti en niveau.
2. **Classifieur dédié :** un modèle apprend directement le niveau. Sept configurations sont testées.

Les moyennes sont « macro » : chaque niveau compte autant, quel que soit son effectif.

| Approche | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Référence : moyenne par heure + seuils | 0,866 | 0,851 | 0,842 | 0,843 |
| Logistic Regression | 0,889 | 0,872 | 0,871 | 0,870 |
| Random Forest Classifier | 0,898 | 0,884 | 0,883 | 0,882 |
| **Volume prédit + seuils (retenue)** | 0,898 | 0,885 | 0,880 | 0,882 |

Le Random Forest Classifier et l'approche par volume sont à égalité : 0,8821 contre 0,8818. Cet
écart de 0,0003 n'est pas significatif en pratique. L'approche par volume est retenue, avant
consultation du test, pour trois raisons :

- un seul modèle à entraîner et à maintenir ;
- un niveau toujours cohérent avec le volume affiché ;
- des seuils modifiables sans réentraînement.

## 4. Résultats sur le test

| Approche | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Référence : moyenne par heure + seuils | 0,867 | 0,848 | 0,839 | 0,842 |
| Random Forest Classifier | 0,902 | 0,888 | 0,886 | 0,887 |
| **Volume prédit + seuils** | **0,902** | **0,890** | **0,884** | **0,887** |

Le test confirme l'égalité des deux approches. Détail de l'approche retenue :

| Niveau | Precision | Recall | F1-score | Heures |
|---|---|---|---|---|
| Faible | 0,943 | 0,969 | 0,956 | 4 209 |
| Modérée | 0,828 | 0,809 | 0,819 | 2 330 |
| Élevée | 0,899 | 0,873 | 0,886 | 2 194 |

![Matrices de confusion](figures/14_matrices_confusion.png)

**Interprétation.**

- 87 % des heures de congestion élevée sont détectées, et 90 % des alertes sont justifiées.
- Les confusions graves, entre Faible et Élevée, concernent 19 heures sur 8 733 (0,2 %).
- Le niveau Modérée est le plus difficile, car il a un voisin de chaque côté.
- 78 % des erreurs concernent un volume réel situé à moins de 10 % d'un seuil : elles viennent
  surtout du découpage d'une valeur continue en catégories.

## 5. Limites

- Un volume élevé n'est pas toujours un embouteillage. À l'inverse, une route totalement bloquée a
  un volume faible et serait classée Faible. Mesurer une vraie congestion demanderait la vitesse
  ou le taux d'occupation.
- Les seuils sont propres à cet axe et devraient être recalculés pour une autre route.
