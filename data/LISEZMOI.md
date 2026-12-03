# Dossier `data/` — les données (jamais versionnées)

Ce dossier est **rempli automatiquement** par les scripts. Il pèse environ 15 Go et ne se met donc pas sur Git.

| Sous-dossier | Contenu | Créé par | Pourquoi |
|---|---|---|---|
| `pcam/` | 6 fichiers `.h5` officiels de PatchCamelyon (`train`, `valid`, `test` × images `_x` et labels `_y`) | `src/telecharger_pcam.py` | Les données brutes, telles que publiées par les auteurs |
| `cache/` | Nos 4 jeux en `.npy` (`train`, `val`, `calib`, `test`) et `stats.json` (moyenne et écart-type des pixels, graine) | `src/data.py` | Recharger en quelques secondes au lieu de relire les `.h5` ; découpage figé par la graine 42 |
| `cifar10/` | CIFAR-10, des images d'avions, de chats… | `src/data.py` (appelé par `robustesse.py`) | Images **hors domaine** pour tester la détection OOD (étape 7b) |

**Format des images** : tableaux `uint8` de forme `(N, 96, 96, 3)`, avec des valeurs de 0 à 255.
**Format des labels** : `0` = tissu sain, `1` = au moins un pixel tumoral dans le carré central 32 × 32.
