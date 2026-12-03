r"""
==============================================================================
FICHIER : src/data.py        ÉTAPES DU PROJET : 1 (données) et 7 (images abîmées, OOD)

EN UNE PHRASE
  Tout ce qui concerne les images : les ranger en 4 piles, les servir au modèle par
  paquets, et les abîmer volontairement pour tester la solidité du modèle.

L'HISTOIRE
  Un élève qui révise a besoin de 4 choses bien séparées : des EXERCICES pour
  apprendre, des DEVOIRS pour vérifier qu'il progresse, un TEST DE RÉGLAGE pour
  corriger ses mauvaises habitudes, et un EXAMEN FINAL jamais vu avant. C'est
  exactement le rôle des 4 jeux construits ici.

LES 4 JEUX (fonction construire_cache, appelée une seule fois)
  train : 120 000 imagettes (60 000 saines + 60 000 tumeurs) → les EXERCICES.
          Le modèle apprend dessus. On en prend 120 000 sur 262 000 pour tenir le délai.
  val   : 16 384 imagettes → les DEVOIRS. Après chaque tour d'apprentissage, on
          regarde le score sur val et on garde la meilleure version du modèle.
  calib : 16 384 imagettes → le TEST DE RÉGLAGE. Il sert UNIQUEMENT à deux réglages
          faits après l'apprentissage (voir « temperature scaling » et « seuil
          conforme » ci-dessous). Il ne sert jamais à apprendre.
  test  : 32 768 imagettes → l'EXAMEN FINAL, utilisé une seule fois à la fin.

  Pourquoi séparer val et calib ? Val a servi à CHOISIR le modèle : il l'a donc
  influencé, comme un devoir corrigé qu'on a déjà vu. Pour que les réglages soient
  honnêtes, il faut des données neuves : c'est calib.

POUR COMPRENDRE LES MOTS DE CE FICHIER
  GRAINE (seed) .... le hasard d'un ordinateur est « faux » : c'est une suite de nombres
                     calculée à partir d'un nombre de départ, la graine. Même graine =
                     même suite de tirages. En fixant la graine (ici 42), on tire
                     EXACTEMENT les mêmes 120 000 imagettes à chaque exécution : un
                     correcteur obtient les mêmes résultats que nous. C'est ce qu'on
                     appelle la REPRODUCTIBILITÉ.
  ÉQUILIBRÉ / STRATIFIÉ ... on garde autant d'imagettes saines que de tumeurs (50/50),
                     pour que le modèle n'apprenne pas à répondre toujours la même chose.
  TEMPERATURE SCALING ..... réglage fait APRÈS l'apprentissage. Le modèle annonce
                     souvent « 99 % sûr » même quand il se trompe : il est trop sûr de
                     lui. On « baisse le volume » de sa confiance avec un seul bouton,
                     la température T, réglé sur calib. Comme un thermomètre qui
                     affiche 2 °C de trop : on ne le jette pas, on corrige l'affichage.
                     (Détails dans uncertainty.py.)
  SEUIL CONFORME ... réglage qui permet au modèle de répondre « je ne sais pas ». Au lieu
                     d'une seule réponse, il donne un ensemble : {sain}, {tumeur} ou
                     {sain, tumeur} = « à revoir par un médecin ». Le seuil, calculé sur
                     calib, garantit que la bonne réponse est dans l'ensemble au moins
                     90 % du temps. (Détails dans uncertainty.py.)
  CACHE / .npy ..... on sauvegarde nos 4 jeux dans des fichiers .npy (format natif de
                     NumPy, la bibliothèque de calcul sur tableaux). Les relire prend
                     quelques secondes au lieu de plusieurs minutes avec les .h5.
  uint8 ............ type de nombre entier de 0 à 255 : la façon standard de stocker un
                     pixel (0 = noir, 255 = intensité maximale). Une imagette est un
                     tableau 96 x 96 x 3 (3 = rouge, vert, bleu).
  PYTORCH .......... LA bibliothèque Python qui sert à construire et entraîner des réseaux
                     de neurones. Elle sait faire les calculs sur la carte graphique.
  GPU .............. la carte graphique (ici une GTX 1650). Conçue pour faire des milliers
                     de petits calculs en même temps : 10 à 50 fois plus rapide que le
                     processeur pour entraîner un réseau.
  DATASET .......... dans PyTorch, un objet qui sait donner « l'imagette n° i et son label ».
  LOT (batch) ...... on ne donne pas les images une par une au modèle, mais par paquets de
                     128 : c'est beaucoup plus rapide sur GPU.
  NORMALISER ....... ramener les pixels autour de 0 (on retire la moyenne, on divise par
                     l'écart-type). Le réseau apprend mieux avec des nombres « centrés ».
  AUGMENTATION ..... pendant l'apprentissage, on retourne ou tourne les imagettes au
                     hasard. Une coupe de tissu n'a ni haut ni bas : le label ne change
                     pas, et le modèle voit plus de variété sans nouvelles données.
  DÉGRADATION ...... on abîme volontairement des images (flou, bruit, couleurs) pour voir
                     si le modèle reste fiable. C'est l'étape 7 (voir robustesse.py).
  H&E .............. Hématoxyline & Éosine : les deux colorants utilisés en laboratoire.
                     L'hématoxyline colore les noyaux en violet, l'éosine le reste en rose.
                     Chaque labo colore un peu différemment : c'est le piège n° 1 en
                     pratique, et on le simule ici.
  OOD .............. « Out-Of-Distribution » : une image qui n'a RIEN à voir avec les
                     données d'apprentissage. On utilise CIFAR-10 (photos d'avions, de
                     chats…) pour vérifier que le modèle sait dire « je ne connais pas ».

ENTRÉES  : data/pcam/*.h5
SORTIES  : data/cache/{train,val,calib,test}_{x,y}.npy, data/cache/stats.json,
           outputs/figures/exemples_pcam.png
LANCER   : PowerShell, dossier pcam-incertitude →  PY src\data.py
==============================================================================
"""
import json
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_PCAM = DOSSIER_PROJET / "data" / "pcam"      # fichiers .h5 officiels
DOSSIER_CACHE = DOSSIER_PROJET / "data" / "cache"    # nos 4 jeux en .npy
GRAINE = 42
TAILLE_TRAIN = 120_000                               # sous-échantillon équilibré


# ---------------------------------------------------------------- reproductibilité
# But : fixer le hasard partout pour que deux exécutions donnent les mêmes résultats.
def fixer_graine(graine=GRAINE):
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    torch.cuda.manual_seed_all(graine)


# ---------------------------------------------------------------- lecture des .h5
# But : lire les labels d'un split officiel (fichier *_y.h5) sous forme de vecteur 0/1.
def lire_labels(split):
    with h5py.File(DOSSIER_PCAM / f"camelyonpatch_level_2_split_{split}_y.h5", "r") as f:
        return f["y"][:].reshape(-1).astype(np.int64)


# But : lire seulement les images demandées (indices triés), par blocs pour aller vite.
def lire_images(split, indices, taille_bloc=8192):
    indices = np.sort(indices)
    images = np.empty((len(indices), 96, 96, 3), dtype=np.uint8)
    with h5py.File(DOSSIER_PCAM / f"camelyonpatch_level_2_split_{split}_x.h5", "r") as f:
        x = f["x"]
        rempli = 0
        for debut in range(0, x.shape[0], taille_bloc):
            fin = debut + taille_bloc
            dans_bloc = indices[(indices >= debut) & (indices < fin)]
            if len(dans_bloc) == 0:
                continue
            bloc = x[debut:fin]                       # lecture séquentielle d'un bloc
            images[rempli:rempli + len(dans_bloc)] = bloc[dans_bloc - debut]
            rempli += len(dans_bloc)
    return images, indices


# But : tirer n indices au hasard en gardant exactement 50 % de chaque classe.
def tirage_equilibre(labels, n, rng):
    choisis = []
    for classe in [0, 1]:
        candidats = np.flatnonzero(labels == classe)
        choisis.append(rng.choice(candidats, size=n // 2, replace=False))
    return np.concatenate(choisis)


# ---------------------------------------------------------------- construction du cache
# But : créer une seule fois les 4 jeux et les sauvegarder en .npy (rechargement rapide).
def construire_cache():
    DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(GRAINE)

    # train : sous-échantillon équilibré du train officiel
    y_train_complet = lire_labels("train")
    idx_train = tirage_equilibre(y_train_complet, TAILLE_TRAIN, rng)

    # val et calib : le split officiel "valid" coupé en deux moitiés équilibrées
    y_valid = lire_labels("valid")
    idx_val, idx_calib = [], []
    for classe in [0, 1]:
        candidats = rng.permutation(np.flatnonzero(y_valid == classe))
        moitie = len(candidats) // 2
        idx_val.append(candidats[:moitie])
        idx_calib.append(candidats[moitie:])
    idx_val, idx_calib = np.concatenate(idx_val), np.concatenate(idx_calib)

    # test : le split officiel "test" en entier (touché une seule fois, à la fin)
    y_test = lire_labels("test")
    idx_test = np.arange(len(y_test))

    jeux = {"train": ("train", idx_train, y_train_complet),
            "val":   ("valid", idx_val,   y_valid),
            "calib": ("valid", idx_calib, y_valid),
            "test":  ("test",  idx_test,  y_test)}
    for nom, (split, idx, y_complet) in jeux.items():
        print(f"Lecture du jeu {nom} ({len(idx)} images)...", flush=True)
        images, idx_tries = lire_images(split, idx)
        np.save(DOSSIER_CACHE / f"{nom}_x.npy", images)
        np.save(DOSSIER_CACHE / f"{nom}_y.npy", y_complet[idx_tries])

    # Moyenne et écart-type par canal (R, V, B), calculés sur train uniquement
    x_train = np.load(DOSSIER_CACHE / "train_x.npy", mmap_mode="r")
    echantillon = x_train[:: 20].astype(np.float32) / 255.0
    stats = {"moyenne": echantillon.mean(axis=(0, 1, 2)).tolist(),
             "ecart_type": echantillon.std(axis=(0, 1, 2)).tolist(),
             "graine": GRAINE, "taille_train": TAILLE_TRAIN}
    (DOSSIER_CACHE / "stats.json").write_text(json.dumps(stats, indent=2))
    print("Cache construit : data/cache/")


# But : recharger un jeu depuis le cache (images uint8 + labels).
def charger_jeu(nom):
    x = np.load(DOSSIER_CACHE / f"{nom}_x.npy")
    y = np.load(DOSSIER_CACHE / f"{nom}_y.npy")
    return x, y


# ---------------------------------------------------------------- Dataset PyTorch
# But : distribuer les images une par une à PyTorch, avec augmentation sur train.
class DatasetPCam(Dataset):
    def __init__(self, x, y, augmenter=False):
        self.x = x                    # tableau (N, 96, 96, 3) en uint8
        self.y = y                    # labels 0/1
        self.augmenter = augmenter

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        image = torch.from_numpy(self.x[i]).permute(2, 0, 1)   # (3, 96, 96), reste en uint8
        if self.augmenter:
            # Une coupe de tissu n'a pas d'orientation : retournements et rotations
            # de 90° ne changent pas le label.
            if random.random() < 0.5:
                image = torch.flip(image, dims=[2])             # miroir gauche-droite
            if random.random() < 0.5:
                image = torch.flip(image, dims=[1])             # miroir haut-bas
            image = torch.rot90(image, k=random.randint(0, 3), dims=[1, 2])
        return image.contiguous(), int(self.y[i])


# But : convertir un lot uint8 en réels centrés-réduits, directement sur le GPU.
def normaliser_lot(x_uint8, stats):
    moyenne = torch.tensor(stats["moyenne"], device=x_uint8.device).view(1, 3, 1, 1)
    ecart = torch.tensor(stats["ecart_type"], device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - moyenne) / ecart


def charger_stats():
    return json.loads((DOSSIER_CACHE / "stats.json").read_text())


# ---------------------------------------------------------------- dégradations (étape 7)
# Intensités : index 0 = image d'origine, puis 3 niveaux croissants.
#   flou       : écart-type du flou gaussien, en pixels
#   bruit      : écart-type du bruit gaussien (pixels ramenés dans [0, 1])
#   coloration : variation de coloration H&E. On décompose l'image en hématoxyline (H,
#                noyaux, violet) et éosine (E, cytoplasme, rose), on renforce H de s et
#                on affaiblit E de s, puis on revient en RGB. Cela imite une lame colorée
#                dans un autre laboratoire (protocole ou réactifs différents).
NIVEAUX_DEGRADATION = {"flou": [0, 1.0, 2.0, 3.0],
                       "bruit": [0, 0.05, 0.10, 0.20],
                       "coloration": [0, 0.15, 0.30, 0.50]}


# But : appliquer une dégradation à un tableau d'images uint8 (N, 96, 96, 3).
def degrader(x_uint8, type_degradation, intensite, graine=GRAINE, taille_bloc=1000):
    if intensite == 0:
        return x_uint8
    from skimage.color import hed2rgb, rgb2hed
    from torchvision.transforms.functional import gaussian_blur

    rng = np.random.default_rng(graine)
    sortie = np.empty_like(x_uint8)
    for debut in range(0, len(x_uint8), taille_bloc):            # par blocs : mémoire maîtrisée
        x = x_uint8[debut:debut + taille_bloc].astype(np.float32) / 255.0
        if type_degradation == "flou":
            noyau = 2 * int(np.ceil(3 * intensite)) + 1           # taille du filtre ≈ 6 écarts-types
            t = torch.from_numpy(x).permute(0, 3, 1, 2)
            x = gaussian_blur(t, [noyau, noyau], [intensite, intensite]).permute(0, 2, 3, 1).numpy()
        elif type_degradation == "bruit":
            x = x + rng.normal(0.0, intensite, size=x.shape).astype(np.float32)
        elif type_degradation == "coloration":
            hed = rgb2hed(x)                                      # RGB → (H, E, DAB)
            hed[..., 0] *= 1 + intensite                          # plus d'hématoxyline
            hed[..., 1] *= 1 - intensite                          # moins d'éosine
            x = hed2rgb(hed)
        else:
            raise ValueError(type_degradation)
        sortie[debut:debut + taille_bloc] = (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
    return sortie


# But : images hors distribution (OOD) = CIFAR-10 (avions, chats…), agrandies en 96x96.
def charger_cifar10_96(nb_images=10000):
    from torchvision.datasets import CIFAR10
    jeu = CIFAR10(root=DOSSIER_PROJET / "data" / "cifar10", train=False, download=True)
    x = torch.from_numpy(jeu.data[:nb_images]).permute(0, 3, 1, 2).float()
    x = torch.nn.functional.interpolate(x, size=(96, 96), mode="bilinear", align_corners=False)
    return x.clamp(0, 255).round().byte().permute(0, 2, 3, 1).numpy()


# ---------------------------------------------------------------- exécution directe
# But : construire le cache, afficher un résumé et sauver une figure d'exemples.
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")                 # pas de fenêtre : on enregistre seulement l'image
    import matplotlib.pyplot as plt

    if not (DOSSIER_CACHE / "stats.json").exists():
        construire_cache()
    for nom in ["train", "val", "calib", "test"]:
        _, y = charger_jeu(nom)
        print(f"{nom:6s}: {len(y):6d} images, {y.mean():.1%} de tumeurs")

    x, y = charger_jeu("val")
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
    for ligne, classe in enumerate([0, 1]):
        for col, i in enumerate(np.flatnonzero(y == classe)[:8]):
            ax = axes[ligne, col]
            ax.imshow(x[i])
            # carré central 32x32 : c'est lui qui définit le label
            ax.add_patch(plt.Rectangle((32, 32), 32, 32, fill=False, color="lime", lw=1.2))
            ax.set_title("tumeur" if classe else "sain", fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    sortie = DOSSIER_PROJET / "outputs" / "figures" / "exemples_pcam.png"
    plt.savefig(sortie, dpi=130)
    print("Figure enregistrée : outputs/figures/exemples_pcam.png")
