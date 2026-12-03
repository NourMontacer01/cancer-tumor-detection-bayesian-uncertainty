# Dossier `src/` — le code du projet

Tout le code Python est ici. Chaque fichier commence par un **en-tête de documentation** qui précise son rôle, ses entrées, ses sorties et la commande pour le lancer.

## Dans quel ordre lire les fichiers

| Ordre | Fichier | Rôle en une phrase | Étape du sujet |
|---|---|---|---|
| 1 | `telecharger_pcam.py` | Télécharge PCam et vérifie son intégrité (MD5) | 1 |
| 2 | `data.py` | Découpe en 4 jeux, prépare les lots, abîme les images | 1, 7 |
| 3 | `models.py` | Définit le CNN (le même pour les 3 méthodes) | 2, 3 |
| 4 | `train.py` | Entraîne un modèle et sauvegarde ses prédictions | 2, 3, 4 |
| 5 | `uncertainty.py` | MC Dropout, Deep Ensemble, temperature scaling, conforme | 3, 4, 6, 8 |
| 6 | `metrics.py` | Exactitude, AUC, Brier, NLL, ECE, entropie… | 5 |
| 7 | `robustesse.py` | Prédit sur des images dégradées et sur CIFAR-10 | 7 |
| 8 | `plots.py` | Dessine les figures | 5 à 8 |
| 9 | `analyse.py` | Relit tout et produit tableaux et figures | 5 à 8 |
| — | `lancer_tout.py` | Chef d'orchestre : lance les étapes 4 → 9 d'un coup | — |

## Qui appelle qui

```
lancer_tout.py
   ├── train.py ──────► data.py, models.py
   ├── uncertainty.py ► data.py, models.py, metrics.py
   ├── robustesse.py ─► data.py, models.py, train.py, uncertainty.py
   └── analyse.py ────► uncertainty.py, metrics.py, plots.py, data.py
```
