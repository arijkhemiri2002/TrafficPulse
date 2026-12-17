# Analyse exploratoire et preprocessing

Les chiffres proviennent des tableaux de `reports/tables/`, produits par `python main.py eda`.
L'analyse descriptive porte sur toute la période. Les médianes et les catégories du pipeline
sont, elles, apprises sur le train uniquement.

## 1. Qualité des données

| Contrôle | Résultat |
|---|---|
| Lignes brutes | 48 204 |
| Heures uniques | 40 575 |
| Doublons stricts | 17 |
| Heures absentes de la période | 11 976 sur 52 551 (23 %) |
| Températures à 0 K | 10 |
| Pluie aberrante (9 831 mm en une heure) | 1 |
| Volumes nuls | 2 |

Le fichier ne contient aucune cellule vide, mais des valeurs manquantes y sont déguisées
(0 K, pluie à 0 alors qu'il pleut). Une même heure apparaît plusieurs fois lorsque plusieurs
conditions météo sont signalées ; le volume est alors toujours identique. La plus longue
interruption va d'août 2014 à juin 2015.

## 2. Observations

**Distribution.** Le volume horaire moyen est de 3 291 véhicules (médiane 3 427, maximum 7 280).
La distribution a plusieurs modes : nuits très calmes, régime intermédiaire et journées chargées.

![Distribution](figures/01_distribution.png)

**Heures de pointe.** Les jours ouvrés ont deux pics : 7 h (6 194 véhicules) et 16 h (6 332).
Les heures dont la moyenne dépasse le troisième quartile global (4 952) sont 6 h à 9 h et
14 h à 17 h. Les week-ends et jours fériés n'ont pas de pic du matin, mais un plateau de
12 h à 16 h.

![Profil horaire](figures/02_profil_horaire.png)
![Jour et heure](figures/03_jour_heure.png)

**Semaine, mois et saisons.** Le trafic croît du lundi (3 329) au vendredi (3 692), puis baisse
le samedi (2 831) et le dimanche (2 428). L'effet saisonnier est plus faible : de 3 127 en hiver
à 3 392 au printemps. Aucune tendance annuelle marquée n'apparaît entre 2012 et 2018.

![Série mensuelle](figures/04_serie_mensuelle.png)
![Jour et mois](figures/05_jour_et_mois.png)

**Météo.** La comparaison brute est trompeuse : le brouillard semble réduire le trafic de 19 %,
mais il survient surtout à des heures creuses. À jour et heure identiques, son effet est presque nul.
Seule la neige a un effet net (-9 %). Le trafic baisse aussi par grand froid (-11 % entre
-25 et -20 °C). Ces écarts ne prouvent pas une causalité : le froid coïncide par exemple avec
les fêtes de fin d'année.

![Effet de la météo](figures/06_effet_meteo.png)
![Effet de la température](figures/07_effet_temperature.png)

**Jours fériés.** L'effet dépend du jour : -50 % à Noël, -49 % au Nouvel An, mais -1 % pour
Columbus Day. Le premier jour de la State Fair, signalé comme férié dans le dataset, ne
présente aucune baisse (+3 %).

![Effet des jours fériés](figures/08_effet_feries.png)

**Journées atypiques.** Les plus fortes baisses hors jours fériés sont les 23 et 24 juillet 2016
(-90 % et -62 %) et le 14 avril 2018 (-60 %). Le dataset n'en donne pas la cause. Ces journées
sont conservées, car rien n'indique une erreur de mesure, mais le modèle ne peut pas les prévoir.

## 3. Décisions de preprocessing

| Décision | Justification |
|---|---|
| Une ligne par heure, météo la plus perturbante conservée | Les répétitions donneraient un poids excessif à certaines heures |
| 0 K et pluie supérieure à 300 mm/h remplacées par null | Valeurs physiquement impossibles |
| Imputation par la médiane du train, dans le pipeline | Aucune information de validation ou de test n'est utilisée |
| Heures absentes non reconstituées | Inventer des volumes cibles fausserait l'évaluation |
| Jours fériés calculés par calendrier | Le dataset ne les signale qu'à minuit et en omet certains, comme le 4 juillet 2014 |
| State Fair non traitée comme un jour férié | Aucun effet de type jour férié observé |
| `rain_1h` et `snow_1h` exclues des modèles | Pluie jamais mesurée en 2012 et 2017, neige presque jamais ; `weather_main` est plus fiable |
| `year` exclue des modèles | Pas de tendance marquée, et un arbre ne peut pas extrapoler à une année inconnue |
| Aucun volume passé parmi les variables | Une prédiction reste possible pour toute date et météo, malgré les heures absentes |

## 4. Variables et pipeline

Les étapes sont définies dans `src/preprocessing/pipeline.py` :

1. `SQLTransformer` : heure, jour, mois, jour de la semaine, week-end, jour férié, profil horaire.
2. `Imputer` : médianes de la température et de la couverture nuageuse.
3. `StringIndexer` et `OneHotEncoder` : encodage des variables catégorielles.
4. `VectorAssembler` : vecteur final.

Deux variantes existent. Pour la régression linéaire, l'heure, le jour et le mois sont encodés en
one-hot et `hour_profile` sépare les heures ouvrées des heures de week-end ou fériées. Pour les
arbres, les valeurs entières suffisent, car ils apprennent seuls les seuils et les interactions.

## 5. Découpage chronologique

| Partie | Période | Heures | Part | Volume moyen |
|---|---|---|---|---|
| Train | 02/10/2012 – 30/09/2016 | 23 159 | 57,1 % | 3 268 |
| Validation | 01/10/2016 – 30/09/2017 | 8 683 | 21,4 % | 3 318 |
| Test | 01/10/2017 – 30/09/2018 | 8 733 | 21,5 % | 3 323 |

Validation et test couvrent chacun une année complète, donc toutes les saisons et tous les jours
fériés. Un tirage aléatoire placerait des heures voisines dans le train et le test, ce qui
rendrait les scores trop optimistes.
