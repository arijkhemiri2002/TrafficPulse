# TrafficPulse

Prédiction du trafic urbain et détection de la congestion avec PySpark.

Le projet analyse six années de trafic sur l'autoroute I-94 (États-Unis), prédit le volume horaire de
véhicules, en déduit un niveau de congestion et traite un flux d'observations simulé. Tout s'exécute
en local.

![Vue d'ensemble de l'application](reports/screenshots/vue_ensemble.png)

## Résultats

| Tâche | Métrique (test : oct. 2017 – sept. 2018) | Référence naïve | Modèle retenu |
|---|---|---|---|
| Volume de trafic | MAE (véhicules par heure) | 308 | **230** |
| | RMSE (véhicules par heure) | 487 | **395** |
| | R² | 0,939 | **0,960** |
| Niveau de congestion | Accuracy | 0,867 | **0,902** |
| | F1-score macro | 0,842 | **0,887** |

Le modèle retenu est un Random Forest. La référence naïve prédit la moyenne historique de la même
heure et du même type de jour.

## Problématique et objectifs

Le trafic varie fortement selon l'heure, le jour et les conditions. L'anticiper aide à informer les
usagers et à gérer la route. Le projet répond à trois questions :

1. Quel volume de véhicules attendre à une date, une heure et une météo données ?
2. Ce volume correspond-il à une congestion faible, modérée ou élevée ?
3. Comment traiter les observations au fur et à mesure de leur arrivée ?

## Dataset

[Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
(UCI, ID 492) : 48 204 lignes, d'octobre 2012 à septembre 2018.

| Variable | Description |
|---|---|
| `holiday` | Jour férié ou State Fair, signalé uniquement à minuit |
| `temp` | Température moyenne, en kelvins |
| `rain_1h`, `snow_1h` | Pluie et neige tombées dans l'heure, en mm |
| `clouds_all` | Couverture nuageuse, en % |
| `weather_main`, `weather_description` | Météo, en bref et en détail |
| `date_time` | Date et heure locales |
| `traffic_volume` | **Cible** : nombre de véhicules par heure, en direction de l'ouest |

Le fichier est téléchargé automatiquement et contrôlé par son empreinte SHA-256.

## Architecture

```
Dataset UCI -> nettoyage -> train / validation / test (chronologique)
                                |
                 pipeline Spark ML + comparaison des modèles
                                |
                   modèle et seuils sauvegardés
                     |                     |
     interface Streamlit        Structured Streaming <- simulateur de fichiers
```

```
TrafficPulse/
├── main.py                 Commandes du projet
├── config/config.yaml      Chemins, découpage, grilles, seuils, streaming
├── src/
│   ├── data/               Téléchargement, schéma, chargement
│   ├── preprocessing/      Nettoyage, découpage, pipeline Spark ML
│   ├── features/           Variables temporelles, calendrier des jours fériés
│   ├── models/             Entraînement, évaluation, sauvegarde, prédiction
│   ├── congestion/         Seuils, classification, métriques
│   ├── streaming/          Simulateur et traitement continu
│   ├── visualization/      Agrégations de l'EDA et figures
│   └── utils/              Configuration, logs, environnement, session Spark
├── app/                    Interface Streamlit
├── notebooks/              Exploration et modélisation
├── reports/                Rapport, figures, tableaux, captures
├── tests/                  Tests Pytest
├── data/, models/, logs/   Fichiers régénérables, absents de Git
```

**Technologies :** Python 3.12, PySpark 4.0.5 (Spark SQL, Spark ML, Structured Streaming), Java 21,
Streamlit, Matplotlib, Seaborn, Altair et Pytest. Pandas ne sert qu'à afficher des tableaux déjà
agrégés et à écrire les fichiers du simulateur.

## Installation

**Prérequis**

- Python 3.12
- Un JDK 17 ou 21. Le projet utilise `JAVA_HOME` s'il est valide, sinon il cherche un JDK dans les
  emplacements habituels.
- Sous Windows : `winutils.exe` et `hadoop.dll` dans `C:\hadoop\bin`, ou dans `%HADOOP_HOME%\bin`.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py check-env
```

`check-env` vérifie Java, Hadoop et chaque fonction de Spark utilisée. Sous Linux ou macOS, remplacez
`.venv\Scripts\python.exe` par `.venv/bin/python` ; le projet n'a été testé que sous Windows 11.

## Exécution

À lancer dans cet ordre la première fois :

```powershell
.venv\Scripts\python.exe main.py download          # télécharger et vérifier le dataset
.venv\Scripts\python.exe main.py preprocess        # nettoyer les données
.venv\Scripts\python.exe main.py eda               # tableaux et figures de l'analyse
.venv\Scripts\python.exe main.py train             # modèles de volume (environ 7 minutes)
.venv\Scripts\python.exe main.py train-congestion  # seuils et congestion (environ 2 minutes)
```

Ensuite :

```powershell
# Interface, sur http://localhost:8501
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py

# Prédiction en ligne de commande
.venv\Scripts\python.exe main.py predict --date 2018-07-10T17:00 --temp 25 --clouds 20 --weather Clear

# Démonstration du flux (environ 2 minutes)
.venv\Scripts\python.exe main.py stream

# Tests (environ 2 minutes)
.venv\Scripts\python.exe -m pytest
```

Les notebooks s'ouvrent avec `.venv\Scripts\jupyter.exe notebook`, après ces étapes.

## Modèles

Les modèles sont entraînés sur quatre ans, choisis sur l'année suivante, puis évalués une seule fois
sur la dernière année.

| Modèle (meilleure configuration) | MAE validation | RMSE validation | R² validation |
|---|---|---|---|
| Référence naïve | 308 | 464 | 0,944 |
| Linear Regression | 296 | 432 | 0,951 |
| Gradient-Boosted Trees | 258 | 385 | 0,961 |
| **Random Forest** | **242** | **376** | **0,963** |

![Réel et prédit](reports/figures/10_reel_predit.png)

**Congestion.** Le volume prédit est comparé à deux seuils calculés sur le train : Faible jusqu'à
3 351 véhicules par heure (médiane), Modérée jusqu'à 4 962 (troisième quartile), Élevée au-delà. Un
classifieur dédié obtient le même F1-score ; l'approche par seuils est retenue pour sa simplicité.

![Matrices de confusion](reports/figures/14_matrices_confusion.png)

## Streaming

Un simulateur dépose toutes les 3 secondes un fichier de 6 heures d'observations. Spark Structured
Streaming les nettoie, applique le modèle déjà entraîné, détecte la congestion et calcule des
statistiques par fenêtre de 6 heures. Le flux n'entraîne aucun modèle et reprend sans perte ni doublon
après un arrêt.

![Page temps réel](reports/screenshots/temps_reel.png)

## Limites

- Le dataset ne contient ni vitesse ni densité : la congestion est relative au volume habituel.
- Le modèle est moins précis les jours fériés (MAE de 520) et sous la neige (440).
- Il ne peut pas anticiper un accident ou une fermeture de route.

## Documentation

- [Rapport détaillé](reports/rapport.md)
- Notes par étape : [analyse et preprocessing](reports/01_eda_et_preprocessing.md),
  [modélisation](reports/02_modelisation.md), [congestion](reports/03_congestion.md),
  [streaming](reports/04_streaming.md)

## Source des données

Hogue, J. (2019). *Metro Interstate Traffic Volume*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5X60B
