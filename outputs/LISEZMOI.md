# Dossier `outputs/` — tout ce que le projet produit

| Sous-dossier | Contenu | Créé par | À quoi ça sert |
|---|---|---|---|
| `models/` | `<modele>.pt` : les poids des réseaux entraînés. `<modele>_cout.json` : durée d'entraînement, mémoire GPU, temps d'inférence, historique des époques | `train.py`, `uncertainty.py` | Réutiliser les modèles sans réentraîner ; tableau du **coût de calcul** |
| `predictions/` | `<modele>_<jeu>_logits.npy` : scores bruts du réseau. `mcd_mc_*` : les 30 passes MC Dropout. `labels_<jeu>.npy` : les vraies réponses | `train.py`, `uncertainty.py` | **Règle d'or** : toute l'analyse repart de ces fichiers, sans réentraîner |
| `predictions/robustesse/` | Prédictions sur images floues, bruitées ou recolorées (niveaux 0 à 3) et sur CIFAR-10 | `robustesse.py` | Étape 7 : décalage de distribution et OOD |
| `resultats/` | `metriques_test.csv`, `cout_calcul.csv`, `decalage.csv`, `resultats.json` (**tous** les chiffres du rapport) | `analyse.py` | Les tableaux du rapport ; les PDF lisent `resultats.json` |
| `figures/` | Les figures PNG du rapport (fiabilité, décalage, OOD, conforme, courbes d'apprentissage…) | `data.py`, `analyse.py` | À insérer dans le rapport et la présentation |
| `journaux/` | Un journal par étape de calcul (`cnn_s0.log`…) et le résumé `lancer_tout.log` | `lancer_tout.py` | Suivre l'avancement et retrouver une erreur |

**Noms des modèles** : `cnn_s0` = CNN de référence (et membre 1 de l'ensemble) ; `mcd` = MC Dropout ; `cnn_s1`, `cnn_s2` = membres 2 et 3 du Deep Ensemble.
