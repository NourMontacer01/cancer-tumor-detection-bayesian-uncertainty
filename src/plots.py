r"""
==============================================================================
FICHIER : src/plots.py                    ÉTAPES DU PROJET : 5 à 8 (les figures)

EN UNE PHRASE
  On transforme les chiffres en images claires pour le rapport et l'oral.

L'HISTOIRE
  Un tableau de 50 chiffres ne parle à personne ; une bonne courbe se comprend en
  3 secondes. Chaque fonction de ce fichier dessine un type de figure et l'enregistre
  en image PNG dans outputs/figures/. Les couleurs sont fixes partout pour que le jury
  s'y retrouve : CNN = gris, MC Dropout = bleu, Deep Ensemble = orange.

LES FIGURES, ET COMMENT LES LIRE
  diagramme_fiabilite ..... confiance annoncée (x) vs réussite réelle (y). Une courbe SUR la
                            diagonale = modèle honnête ; SOUS la diagonale = trop sûr de lui.
  fiabilite_avant_apres ... la même chose avant / après temperature scaling : on doit voir
                            les courbes se rapprocher de la diagonale.
  histogrammes_entropie ... doute du modèle sur PCam (connu) et sur CIFAR-10 (inconnu). Si les
                            deux « bosses » sont bien séparées, le modèle repère l'inconnu.
  courbes_decalage ........ exactitude et ECE quand on abîme les images de plus en plus.
  couverture_decalage ..... couverture conforme (cible 90 %) sous les dégâts : montre quand la
                            garantie de 90 % ne tient plus.
  exemples_degradations ... à quoi ressemblent les images abîmées.
  courbes_apprentissage ... comment l'erreur a baissé au fil des époques.

POUR COMPRENDRE LES OUTILS
  MATPLOTLIB ...... LA bibliothèque Python pour dessiner des graphiques.
  PNG ............. format d'image sans perte, idéal pour des courbes.
  Agg ............. mode de matplotlib qui dessine dans un fichier sans ouvrir de fenêtre.

UTILISÉ PAR : analyse.py (ce fichier ne se lance pas seul)
==============================================================================
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # pas de fenêtre : on enregistre en PNG
import matplotlib.pyplot as plt
import numpy as np

from metrics import donnees_fiabilite

DOSSIER_FIGURES = Path(__file__).resolve().parent.parent / "outputs" / "figures"
COULEURS = {"cnn": "#6b7280", "mcd": "#2563eb", "ensemble": "#ea580c"}
NOMS = {"cnn": "CNN (référence)", "mcd": "MC Dropout (T=30)", "ensemble": "Deep Ensemble (M=3)"}


def enregistrer(fig, nom):
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / nom, dpi=150)
    plt.close(fig)
    print("Figure :", f"outputs/figures/{nom}")


# But : diagramme de fiabilité. Diagonale = calibration parfaite ;
#       courbe sous la diagonale = modèle sur-confiant.
def diagramme_fiabilite(probas_par_methode, y, titre, nom_fichier):
    fig, (haut, bas) = plt.subplots(2, 1, figsize=(6, 7), height_ratios=[3, 1], sharex=True)
    haut.plot([0.5, 1], [0.5, 1], "k--", lw=1, label="Calibration parfaite")
    for methode, probas in probas_par_methode.items():
        b = donnees_fiabilite(probas, y)
        conf = [x["confiance"] for x in b]
        haut.plot(conf, [x["exactitude"] for x in b], "o-", ms=4,
                  color=COULEURS[methode], label=NOMS[methode])
        bas.plot(conf, [x["effectif"] for x in b], "o-", ms=3, color=COULEURS[methode])
    haut.set_ylabel("Exactitude réelle")
    haut.set_title(titre)
    haut.legend(loc="upper left", fontsize=9)
    haut.grid(alpha=0.3)
    bas.set_yscale("log")
    bas.set_xlabel("Confiance annoncée (probabilité de la classe prédite)")
    bas.set_ylabel("Effectif")
    bas.grid(alpha=0.3)
    enregistrer(fig, nom_fichier)


# But : avant / après temperature scaling, une case par méthode.
def fiabilite_avant_apres(avant, apres, y, nom_fichier="fiabilite_avant_apres.png"):
    fig, axes = plt.subplots(1, len(avant), figsize=(5 * len(avant), 4.5), sharey=True)
    for ax, methode in zip(np.atleast_1d(axes), avant):
        ax.plot([0.5, 1], [0.5, 1], "k--", lw=1)
        for probas, style, etiquette in [(avant[methode], ":", "avant"), (apres[methode], "-", "après")]:
            b = donnees_fiabilite(probas, y)
            ax.plot([x["confiance"] for x in b], [x["exactitude"] for x in b], style,
                    marker="o", ms=3, color=COULEURS[methode], label=etiquette)
        ax.set_title(NOMS[methode])
        ax.set_xlabel("Confiance annoncée")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Exactitude réelle")
    enregistrer(fig, nom_fichier)


# But : comparer l'entropie sur PCam (dedans) et sur des images étrangères (dehors).
def histogrammes_entropie(entropies_dedans, entropies_dehors, aurocs, nom_fichier="ood_entropie.png"):
    methodes = list(entropies_dedans)
    fig, axes = plt.subplots(1, len(methodes), figsize=(5 * len(methodes), 3.8), sharey=True)
    bornes = np.linspace(0, np.log(2), 40)              # entropie binaire : entre 0 et ln 2
    for ax, m in zip(np.atleast_1d(axes), methodes):
        ax.hist(entropies_dedans[m], bins=bornes, alpha=0.6, density=True,
                color=COULEURS[m], label="PCam (dedans)")
        ax.hist(entropies_dehors[m], bins=bornes, density=True,
                color="#111827", histtype="step", lw=1.8, label="CIFAR-10 (dehors)")
        ax.set_title(f"{NOMS[m]}\nAUROC OOD = {aurocs[m]:.3f}")
        ax.set_xlabel("Entropie prédictive")
        ax.legend(fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("Densité")
    enregistrer(fig, nom_fichier)


# But : exactitude et ECE en fonction de l'intensité, pour chaque dégradation.
#       resultats[degradation][methode] = liste de dicts (intensité 0 à 3).
def courbes_decalage(resultats, nom_fichier="decalage_exactitude_ece.png"):
    degradations = list(resultats)
    fig, axes = plt.subplots(2, len(degradations), figsize=(4.5 * len(degradations), 7), sharex=True)
    for col, deg in enumerate(degradations):
        for m, serie in resultats[deg].items():
            intensites = range(len(serie))
            axes[0, col].plot(intensites, [s["exactitude"] for s in serie], "o-", color=COULEURS[m], label=NOMS[m])
            axes[1, col].plot(intensites, [s["ece"] for s in serie], "o-", color=COULEURS[m])
        axes[0, col].set_title(deg)
        axes[1, col].set_xlabel("Intensité (0 = image d'origine)")
        for ligne in range(2):
            axes[ligne, col].grid(alpha=0.3)
            axes[ligne, col].set_xticks([0, 1, 2, 3])
    axes[0, 0].set_ylabel("Exactitude")
    axes[1, 0].set_ylabel("ECE")
    axes[0, 0].legend(fontsize=8)
    enregistrer(fig, nom_fichier)


# But : couverture conforme (cible 90 %) en fonction de l'intensité de dégradation.
def couverture_decalage(couvertures, cible=0.9, nom_fichier="conforme_couverture_decalage.png"):
    degradations = list(couvertures)
    fig, axes = plt.subplots(1, len(degradations), figsize=(4.5 * len(degradations), 3.8), sharey=True)
    for ax, deg in zip(np.atleast_1d(axes), degradations):
        ax.axhline(cible, color="k", ls="--", lw=1, label="Cible 90 %")
        for m, serie in couvertures[deg].items():
            ax.plot(range(len(serie)), serie, "o-", color=COULEURS[m], label=NOMS[m])
        ax.set_title(deg)
        ax.set_xlabel("Intensité")
        ax.set_xticks([0, 1, 2, 3])
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Couverture empirique")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    enregistrer(fig, nom_fichier)


# But : montrer à quoi ressemblent les dégradations (une imagette, 4 intensités).
def exemples_degradations(images_par_degradation, nom_fichier="exemples_degradations.png"):
    degradations = list(images_par_degradation)
    fig, axes = plt.subplots(len(degradations), 4, figsize=(8, 2.1 * len(degradations)))
    for ligne, deg in enumerate(degradations):
        for col, img in enumerate(images_par_degradation[deg]):
            axes[ligne, col].imshow(img)
            axes[ligne, col].axis("off")
            axes[ligne, col].set_title(f"{deg} – {col}", fontsize=8)
    enregistrer(fig, nom_fichier)


# But : courbes d'apprentissage (perte train et NLL val par époque) des 4 modèles.
def courbes_apprentissage(historiques, nom_fichier="courbes_apprentissage.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for nom, h in historiques.items():
        ep = [e["epoque"] for e in h]
        axes[0].plot(ep, [e["perte_train"] for e in h], "o-", label=nom)
        axes[1].plot(ep, [e["nll_val"] for e in h], "o-", label=nom)
    axes[0].set_title("Perte d'entraînement")
    axes[1].set_title("NLL sur val (choix du meilleur modèle)")
    for ax in axes:
        ax.set_xlabel("Époque")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    enregistrer(fig, nom_fichier)
