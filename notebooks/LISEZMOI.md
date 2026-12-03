# Dossier `notebooks/` — la synthèse exécutable

`rapport.ipynb` est le **notebook de synthèse** du projet. Il :

1. relance `src/analyse.py`, qui relit les prédictions sauvegardées **sans réentraîner** (environ 1 minute) ;
2. affiche, dans l'ordre du rapport, les données, l'entraînement et le coût, les métriques, la calibration, l'incertitude et le conforme, le décalage de distribution, puis l'OOD.

C'est le fichier à ouvrir pendant l'oral pour montrer les résultats en direct.

Ouverture : VS Code (extension Jupyter), en choisissant le noyau Python de l'environnement virtuel du projet (voir README).
