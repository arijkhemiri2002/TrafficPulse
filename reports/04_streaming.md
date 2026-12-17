# Traitement en continu avec Structured Streaming

Démonstration : `python main.py stream` (environ 2 minutes). Réglages : section `streaming` de
`config/config.yaml`.

## 1. Principe

```
Données brutes du test                     Dossier surveillé
(1er au 7 juillet 2018)  -- simulateur -->  <run>/input         (un CSV de 6 h toutes les 3 s)
                                                   |
                                       Spark Structured Streaming
                                  nettoyage, une observation par heure
                                          |                    |
                              modèle + seuils            fenêtres de 6 h
                                          |                    |
                         <run>/predictions           <run>/statistics
```

`<run>` est le dossier propre à chaque exécution, dans `data/stream/`.

Un dossier surveillé suffit pour une démonstration locale : Spark y détecte les nouveaux fichiers.
Un système de messages serait utile avec de nombreux capteurs et plusieurs machines ; il faudrait
alors surtout remplacer la source du flux.

## 2. Entraînement et streaming sont séparés

| | Entraînement | Streaming |
|---|---|---|
| Mode | Batch, sur l'historique | Continu, sur les nouvelles observations |
| Rôle | Apprendre le modèle et les seuils | Les appliquer |
| Fréquence | À la demande | À chaque nouveau fichier |
| Commandes | `train`, `train-congestion` | `stream` |

Le flux recharge le modèle et les seuils sauvegardés. Il n'apprend rien. Il réutilise les mêmes
fonctions de nettoyage et de prédiction que le batch.

## 3. Mécanismes utilisés

- **Micro-lots :** Spark traite un fichier à la fois (`maxFilesPerTrigger=1`).
- **Une observation par heure :** une agrégation à état regroupe les lignes d'une même heure, comme
  dans le nettoyage historique, même si elles arrivent dans des fichiers différents.
- **Watermark de 2 heures :** Spark attend d'éventuelles données en retard de 2 heures avant de
  publier une heure. Au-delà, les données tardives peuvent être ignorées.
- **Fenêtres de 6 heures :** volume moyen, volume maximal et nombre d'heures en congestion élevée.
- **Checkpoints :** après un arrêt, le flux reprend où il en était, sans perte ni doublon.
- **Lignes illisibles :** elles sont écartées sans interrompre le flux.

## 4. Résultats de la démonstration

La semaine choisie appartient au test et contient un jour férié, le 4 juillet. Sur 193 lignes
brutes, soit 168 heures, 166 heures sont publiées. Les deux dernières restent en attente, car
aucune donnée plus récente ne fait avancer le watermark.

| Jour | Heures | Erreur absolue moyenne | Biais (prévu moins observé) | Congestion élevée observée | Prévue |
|---|---|---|---|---|---|
| Dim. 1er juillet | 24 | 215 | +27 | 0 | 0 |
| Lun. 2 juillet | 24 | 204 | +124 | 5 | 7 |
| Mar. 3 juillet | 24 | 189 | +155 | 7 | 7 |
| Mer. 4 juillet (férié) | 24 | 473 | +445 | 0 | 0 |
| Jeu. 5 juillet | 24 | 499 | +480 | 4 | 9 |
| Ven. 6 juillet | 24 | 398 | +398 | 3 | 10 |
| Sam. 7 juillet | 22 | 180 | -65 | 0 | 0 |

- Les 19 heures de congestion élevée sont toutes prévues, avec 14 fausses alertes.
- Le niveau prévu est correct pour 83 % des heures, contre 90 % sur l'année de test complète.
- Le modèle surestime le trafic du 4 au 6 juillet. Il ne connaît que le jour férié lui-même, pas
  la baisse d'activité des jours qui suivent. Cette semaine est volontairement difficile.

Chaque micro-lot est traité en 2 à 3 secondes sur la machine de développement.

## 5. Vérifications

- Les 166 prédictions du flux sont identiques à celles du batch, à l'arrondi près.
- Des tests automatiques couvrent la reprise après arrêt, les répétitions d'une même heure, les
  lignes illisibles et les données en retard.

## 6. Limites

- Le temps est accéléré : 6 heures de trafic arrivent toutes les 3 secondes.
- Une heure n'est publiée qu'après le délai du watermark. Réduire ce délai accélère l'affichage,
  mais écarte davantage de données en retard.
- Le traitement s'exécute sur une seule machine.
