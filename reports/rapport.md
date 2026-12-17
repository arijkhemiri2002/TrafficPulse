# Prédiction du trafic urbain et détection de la congestion en temps réel

**Rapport de projet**

## Résumé

Ce projet prédit le volume horaire de trafic sur l'autoroute I-94 et en déduit un niveau de
congestion, avec Apache Spark en local. Le modèle retenu, un Random Forest, obtient sur une année
jamais vue une erreur absolue moyenne de 230 véhicules par heure, soit environ 7 % du volume moyen et
25 % de moins qu'une référence naïve. Le niveau de congestion est correct pour 90 % des heures. Le
modèle est utilisé dans une interface et dans un traitement continu avec Structured Streaming.

## 1. Problème étudié

Le trafic routier suit des rythmes réguliers, perturbés par les jours fériés, la météo et les
événements imprévus. Le projet comporte deux tâches :

- **Régression :** prédire un nombre de véhicules par heure.
- **Classification :** attribuer un niveau de congestion, Faible, Modérée ou Élevée.

Le modèle n'utilise que des informations connues à l'avance : la date, l'heure et la météo prévue. Il
peut donc estimer n'importe quelle situation, sans connaître le trafic des heures précédentes.

## 2. Données

Le dataset *Metro Interstate Traffic Volume* (UCI, ID 492) contient 48 204 lignes, du 2 octobre 2012
au 30 septembre 2018. Il mesure le trafic en direction de l'ouest, entre Minneapolis et Saint Paul.

Le fichier ne contient aucune cellule vide, mais l'analyse révèle plusieurs problèmes :

| Problème | Ampleur | Traitement |
|---|---|---|
| Plusieurs lignes pour une même heure | 48 204 lignes pour 40 575 heures | Une ligne par heure, météo la plus perturbante |
| Heures absentes | 11 976, dont 7 386 d'affilée | Signalées, non reconstituées |
| Températures à 0 K | 10 lignes | Valeur manquante, puis médiane du train |
| Pluie de 9 831 mm en une heure | 1 ligne | Valeur manquante |
| Jours fériés signalés à minuit seulement | Toutes les occurrences | Calendrier calculé |
| Pluie et neige souvent non mesurées | Pluie toujours nulle en 2012 et 2017 | Variables exclues |

## 3. Méthodologie

### 3.1 Étapes de développement

1. Vérification de l'environnement et configuration.
2. Téléchargement contrôlé et chargement avec un schéma explicite.
3. Analyse exploratoire et preprocessing.
4. Comparaison des modèles de régression.
5. Définition et évaluation de la congestion.
6. Traitement continu.
7. Interface utilisateur.
8. Documentation et validation finale.

### 3.2 Découpage chronologique

| Partie | Période | Heures | Rôle |
|---|---|---|---|
| Train | oct. 2012 – sept. 2016 | 23 159 (57 %) | Apprendre |
| Validation | oct. 2016 – sept. 2017 | 8 683 (21 %) | Choisir |
| Test | oct. 2017 – sept. 2018 | 8 733 (22 %) | Mesurer une seule fois |

Un tirage aléatoire placerait des heures voisines, donc très semblables, dans le train et le test : le
score serait trop optimiste. Validation et test couvrent chacun une année entière, pour inclure
toutes les saisons et tous les jours fériés.

### 3.3 Prévention des fuites de données

- Les médianes, les catégories et les seuils de congestion sont appris sur le train uniquement.
- Les modèles et l'approche de congestion sont choisis sur la validation.
- L'analyse des erreurs sur le test est descriptive : aucun modèle n'a été modifié ensuite.

L'analyse exploratoire porte, elle, sur toute la période. Elle a orienté le choix des variables, mais
aucune valeur calculée à cette étape n'est transmise aux modèles.

## 4. Analyse exploratoire

![Profil horaire](figures/02_profil_horaire.png)

- **L'heure domine.** Les jours ouvrés ont deux pics, à 7 h (6 194 véhicules) et 16 h (6 332). Les
  week-ends et jours fériés ont un plateau en milieu de journée.
- **La semaine compte.** Le trafic croît du lundi au vendredi, puis baisse le week-end.
- **Les saisons comptent peu.** Le volume moyen va de 3 127 en hiver à 3 392 au printemps.
- **Les jours fériés sont très inégaux :** -50 % à Noël, -1 % pour Columbus Day.

**Un piège : l'effet de la météo.** La comparaison brute suggère que le brouillard réduit le trafic
de 19 %. Or, il apparaît surtout aux heures creuses. En comparant chaque heure à la moyenne du même
jour et de la même heure, cet effet disparaît. Seule la neige garde un effet net (-9 %).

![Effet de la météo](figures/06_effet_meteo.png)

## 5. Choix techniques

| Choix | Justification |
|---|---|
| PySpark 4.0.5 et Java 21 | Versions officiellement compatibles entre elles et avec Python 3.12 |
| Spark en mode local | Le dataset tient sur une machine ; le code resterait valable sur un cluster |
| 8 partitions au lieu de 200 | Évite de créer des tâches presque vides |
| Dates sans fuseau (`TIMESTAMP_NTZ`) | Les heures locales ne sont jamais décalées par le fuseau du PC |
| `SQLTransformer` pour les variables temporelles | Étape native, sauvegardée avec le pipeline et utilisable en streaming |
| Pipeline complet sauvegardé | Même preprocessing à l'entraînement, en prédiction et en streaming |
| Source de fichiers pour le flux | Aucune infrastructure à installer pour la démonstration |

## 6. Expérimentations : volume de trafic

### 6.1 Modèles

- **Référence naïve :** moyenne du train pour la même heure et le même type de jour.
- **Linear Regression :** simple et rapide. L'heure, le jour et le mois sont encodés en one-hot, car
  leur effet n'est pas linéaire.
- **Random Forest :** moyenne de nombreux arbres indépendants, robuste au surapprentissage.
- **Gradient-Boosted Trees :** arbres successifs, chacun corrigeant les erreurs des précédents.

Onze configurations ont été testées. Le critère de choix est le RMSE, qui pénalise les grosses erreurs.

### 6.2 Résultats sur la validation

| Modèle (meilleure configuration) | MAE | RMSE | R² |
|---|---|---|---|
| Référence naïve | 308,2 | 463,6 | 0,944 |
| Linear Regression | 295,7 | 432,4 | 0,951 |
| Gradient-Boosted Trees | 257,5 | 385,0 | 0,961 |
| **Random Forest** | **241,8** | **376,3** | **0,963** |

### 6.3 Résultats sur le test

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Référence naïve | 308,0 | 487,4 | 0,939 |
| **Random Forest** | **230,4** | **395,4** | **0,960** |

![Réel et prédit](figures/10_reel_predit.png)

### 6.4 Interprétation

- Le R² de la référence est déjà de 0,94, car le trafic est très régulier. Le R² seul surestime donc
  l'apport du modèle ; la baisse de 25 % de la MAE est plus parlante.
- Les scores de validation et de test sont proches : le modèle se généralise.
- Augmenter la taille des GBT dégrade la validation, ce qui indique un surapprentissage.
- L'heure représente 87 % de l'importance des variables ; la météo et la température réunies, moins de 2 %.
- L'erreur est plus forte les jours fériés (520) et sous la neige (440). Le modèle connaît
  l'existence d'un jour férié, mais pas son ampleur, et ignore l'intensité de la neige.

## 7. Expérimentations : congestion

### 7.1 Seuils

| Niveau | Véhicules par heure | Définition |
|---|---|---|
| Faible | jusqu'à 3 351 | jusqu'à la médiane du train |
| Modérée | de 3 352 à 4 962 | jusqu'au troisième quartile |
| Élevée | plus de 4 962 | quart des heures les plus chargées |

### 7.2 Comparaison des approches

| Approche | F1 validation | F1 test | Accuracy test |
|---|---|---|---|
| Référence naïve et seuils | 0,843 | 0,842 | 0,867 |
| Classifieur Random Forest | 0,882 | 0,887 | 0,902 |
| **Volume prédit et seuils** | 0,882 | 0,887 | **0,902** |

Les deux approches sont équivalentes. La seconde est retenue : un seul modèle à maintenir, un niveau
cohérent avec le volume affiché et des seuils modifiables sans réentraînement.

![Matrices de confusion](figures/14_matrices_confusion.png)

### 7.3 Interprétation

- 87 % des heures de congestion élevée sont détectées et 90 % des alertes sont justifiées.
- Faible et Élevée ne sont confondues que pour 19 heures sur 8 733.
- 78 % des erreurs concernent un volume situé à moins de 10 % d'un seuil.

## 8. Traitement en continu

Un simulateur dépose des fichiers de 6 heures d'observations. Spark Structured Streaming les nettoie,
regroupe les lignes d'une même heure, applique le modèle et calcule des statistiques par fenêtre de
6 heures. L'entraînement reste séparé : le flux recharge seulement le modèle et les seuils.

- **Watermark :** une heure est publiée après 2 heures de retard toléré.
- **Checkpoint :** le flux reprend après un arrêt, sans perte ni doublon.

Sur la semaine du 1er au 7 juillet 2018, 166 heures sur 168 sont publiées ; les deux dernières
attendent des données plus récentes. Les prédictions sont identiques à celles du batch, à l'arrondi
près. Les 19 heures de congestion élevée sont toutes prévues, avec 14 fausses alertes. Le niveau est
correct pour 83 % des heures, moins que sur l'année entière : le modèle surestime le trafic le
4 juillet et les deux jours suivants.

![Page temps réel](screenshots/temps_reel.png)

## 9. Interface

L'interface Streamlit comprend cinq pages : vue d'ensemble, analyse des données, prédiction, résultats
des modèles et temps réel. Elle charge le modèle sauvegardé une seule fois et n'entraîne jamais.

![Page de prédiction](screenshots/prediction.png)

## 10. Tests et difficultés rencontrées

62 tests automatiques couvrent le chargement, le preprocessing, les variables, les modèles, les
prédictions, la congestion, le streaming et l'interface.

| Difficulté | Solution |
|---|---|
| Plusieurs versions de Spark et un `JAVA_HOME` invalide sur la machine | Le projet choisit lui-même des versions compatibles à son démarrage |
| Décalage d'une heure dû au fuseau du PC | Dates sans fuseau et test des bornes exactes |
| Création très lente de petits DataFrames sous Windows | Transmission directe par Arrow |
| Erreur de Spark sur un niveau de congestion absent | Conversion réécrite pour accepter les valeurs nulles |
| Fichiers verrouillés par Windows lors d'un nouveau flux | Un dossier par exécution |

## 11. Limites

- **Congestion approchée.** Sans vitesse ni densité, une route bloquée, donc à faible volume, serait
  classée Faible.
- **Événements imprévisibles.** Accidents, travaux et fermetures ne figurent pas dans les données.
- **Un seul point de mesure.** Le modèle et les seuils ne sont pas transposables à une autre route.
- **Grille réduite.** Le Random Forest retenu est à la limite des valeurs testées.
- **Données anciennes.** Les habitudes de circulation ont pu changer depuis 2018.
- **Exécution locale.** Le passage à l'échelle sur plusieurs machines n'a pas été mesuré.

## 12. Perspectives

1. Distinguer les jours fériés selon leur effet et ajouter les jours qui les entourent.
2. Ajouter le trafic récent comme variable, pour des prévisions à très court terme.
3. Utiliser une mesure fiable de la pluie et de la neige.
4. Réentraîner régulièrement le modèle sur les données récentes et surveiller son erreur.
5. Intégrer la vitesse ou le taux d'occupation pour mesurer une vraie congestion.

## Conclusion

Le projet couvre toute la chaîne, des données brutes à une application utilisable. Son principal
enseignement est que le trafic est très régulier : une simple moyenne par heure est déjà une bonne
prédiction. Le Random Forest l'améliore nettement, et ses erreurs restantes se concentrent sur les
jours fériés et la neige, qui sont donc les premières pistes de progrès.

## Référence

Hogue, J. (2019). *Metro Interstate Traffic Volume*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5X60B
