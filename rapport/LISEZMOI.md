# Dossier `rapport/` — le rapport scientifique

| Fichier | Rôle |
|---|---|
| `Rapport_scientifique_PCam_incertitude.pdf` | **Le rapport scientifique** : problème, données, modélisation probabiliste, méthodes, résultats, discussion critique, limites, références |
| `rapport_scientifique.py` | Le script qui génère ce PDF |
| `pdf_commun.py` | Boîte à outils de mise en page (styles, tableaux, figures, numéros de page) |

**Aucun chiffre n'est tapé à la main.** Le script lit `outputs/resultats/resultats.json` et les figures de `outputs/figures/`. Si l'on relance `src/analyse.py`, il suffit de régénérer le PDF :

```powershell
# PowerShell, depuis pcam-incertitude\rapport
python rapport_scientifique.py
```
