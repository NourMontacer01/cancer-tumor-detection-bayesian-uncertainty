r"""
==============================================================================
FICHIER : src/robustesse.py              ÉTAPE DU PROJET : 7 (le crash-test)

EN UNE PHRASE
  Le crash-test : on montre au modèle des images abîmées ou totalement étrangères
  pour voir s'il s'en rend compte… ou s'il répond n'importe quoi avec assurance.

L'HISTOIRE
  Un modèle entraîné dans un hôpital sera un jour utilisé dans un autre, avec un autre
  microscope et d'autres colorants. Les images seront un peu différentes : c'est un
  DÉCALAGE DE DISTRIBUTION. Un bon modèle doit alors perdre en confiance, pas foncer
  tête baissée. Et face à une photo d'avion, il doit dire « je ne connais pas ».

CE QUE FAIT LE SCRIPT
  (a) DÉCALAGE DE DISTRIBUTION — sur 10 000 imagettes du test (toujours les mêmes, graine 42),
      3 types de dégâts × 3 intensités (+ l'image intacte = niveau 0) :
        FLOU GAUSSIEN   intensité 1, 2, 3 pixels → comme un microscope mal réglé
        BRUIT GAUSSIEN  intensité 0,05 / 0,10 / 0,20 → comme un capteur de mauvaise qualité
        COLORATION H&E  intensité 0,15 / 0,30 / 0,50 → comme une lame colorée dans un AUTRE
                        LABORATOIRE (plus de violet, moins de rose). C'est le décalage le
                        plus réaliste en histopathologie.
  (b) HORS DISTRIBUTION (OOD) — 10 000 photos CIFAR-10 (avions, voitures, chats…),
      agrandies en 96 x 96. Aucune n'est une image de tissu.
  Pour chaque cas, les 4 modèles prédisent (dont les 30 passes MC Dropout) et les
  résultats sont sauvegardés. analyse.py en tirera les notes.

POUR COMPRENDRE LES MOTS DE CE FICHIER
  DÉCALAGE DE DISTRIBUTION (distribution shift) .. les images de test ne ressemblent plus
                    tout à fait à celles d'entraînement.
  GAUSSIEN ........ qui suit une « courbe en cloche ». Le bruit gaussien ajoute à chaque
                    pixel une petite valeur au hasard, le plus souvent proche de 0.
  HÉMATOXYLINE / ÉOSINE .. les deux colorants des lames (noyaux violets / reste rose).
                    On sépare mathématiquement l'image en « quantité de chaque colorant »
                    (DÉCONVOLUTION DES COULEURS), on renforce l'un, on affaiblit l'autre,
                    puis on recompose l'image. Fait avec la bibliothèque scikit-image.
  OOD ............. Out-Of-Distribution : données d'un domaine totalement différent.
  CIFAR-10 ........ jeu public de 60 000 petites photos de 10 catégories d'objets du quotidien.
  SOUS-ENSEMBLE ... on utilise 10 000 imagettes sur 32 768 pour gagner du temps ; c'est
                    assez pour des mesures fiables (environ ±1 point d'exactitude).
  .npz ............ un fichier NumPy qui contient plusieurs tableaux d'un coup.

ENTRÉES  : modèles entraînés (outputs/models/*.pt), data/cache/test_*.npy, CIFAR-10
SORTIES  : outputs/predictions/robustesse/{flou,bruit,coloration}_{0..3}.npz,
           ood_cifar10.npz, labels.npz, exemples.npz
LANCER   : PY src\robustesse.py
==============================================================================
"""
from pathlib import Path

import numpy as np
import torch

from data import (NIVEAUX_DEGRADATION, charger_cifar10_96, charger_jeu, charger_stats,
                  degrader, fixer_graine)
from models import CNNPCam
from train import predire_logits
from uncertainty import predire_mc

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = DOSSIER_PROJET / "outputs" / "models"
DOSSIER_SORTIE = DOSSIER_PROJET / "outputs" / "predictions" / "robustesse"
TAILLE_SOUS_ENSEMBLE = 10_000     # sous-ensemble du test, pour tenir le délai (documenté)


def charger_modele(nom, p_dropout):
    modele = CNNPCam(p_dropout=p_dropout).cuda()
    modele.load_state_dict(torch.load(DOSSIER_MODELES / f"{nom}.pt"))
    return modele


# But : logits des 4 modèles sur un tableau d'images.
def predire_tout(modeles, x, stats):
    sortie = {nom: predire_logits(modeles[nom], x, stats) for nom in ["cnn_s0", "cnn_s1", "cnn_s2"]}
    sortie["mcd_mc"] = predire_mc(modeles["mcd"], x, stats)         # (30, N, 2)
    return sortie


if __name__ == "__main__":
    fixer_graine(0)
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    stats = charger_stats()
    modeles = {"cnn_s0": charger_modele("cnn_s0", 0.0), "cnn_s1": charger_modele("cnn_s1", 0.0),
               "cnn_s2": charger_modele("cnn_s2", 0.0), "mcd": charger_modele("mcd", 0.3)}

    # Sous-ensemble fixe du test (graine 42)
    x_test, y_test = charger_jeu("test")
    indices = np.sort(np.random.default_rng(42).choice(len(y_test), TAILLE_SOUS_ENSEMBLE, replace=False))
    x_sous, y_sous = x_test[indices], y_test[indices]
    np.savez(DOSSIER_SORTIE / "labels.npz", y=y_sous, indices=indices)

    # Décalage de distribution : 3 dégradations x 4 intensités (0 = origine, calculé une fois)
    exemples = {}
    propre = predire_tout(modeles, x_sous, stats)
    for degradation, niveaux in NIVEAUX_DEGRADATION.items():
        exemples[degradation] = []
        for i, intensite in enumerate(niveaux):
            x_deg = degrader(x_sous, degradation, intensite)
            exemples[degradation].append(x_deg[3])                 # une imagette pour la figure
            logits = propre if i == 0 else predire_tout(modeles, x_deg, stats)
            np.savez(DOSSIER_SORTIE / f"{degradation}_{i}.npz", **logits)
            print(f"{degradation} niveau {i} (intensité {intensite}) : fait", flush=True)
    np.savez(DOSSIER_SORTIE / "exemples.npz", **{k: np.stack(v) for k, v in exemples.items()})

    # Hors distribution : 10 000 images CIFAR-10 agrandies en 96x96
    x_ood = charger_cifar10_96(TAILLE_SOUS_ENSEMBLE)
    np.savez(DOSSIER_SORTIE / "ood_cifar10.npz", **predire_tout(modeles, x_ood, stats))
    print("OOD CIFAR-10 : fait", flush=True)
