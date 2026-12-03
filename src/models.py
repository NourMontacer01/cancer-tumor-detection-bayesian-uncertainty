r"""
==============================================================================
FICHIER : src/models.py               ÉTAPES DU PROJET : 2 (CNN) et 3 (MC Dropout)

EN UNE PHRASE
  On dessine le « cerveau » artificiel qui regarde une imagette et répond
  « sain » ou « tumeur ».

L'HISTOIRE
  Un RÉSEAU DE NEURONES est une grosse fonction mathématique avec des centaines de
  milliers de boutons réglables (les PARAMÈTRES ou POIDS). Au début, les boutons sont
  au hasard et le réseau répond n'importe quoi. L'apprentissage (train.py) tourne ces
  boutons petit à petit jusqu'à ce que les réponses deviennent bonnes.
  Notre réseau est un CNN, un réseau spécialisé dans les images. Il a 616 034 boutons.

L'ARCHITECTURE, DE L'IMAGE À LA RÉPONSE
  imagette 96x96 → [bloc 1] → [bloc 2] → [bloc 3] → [bloc 4] → moyenne → [tête] → 2 scores
  Chaque bloc détecte des motifs de plus en plus abstraits : d'abord des bords et des
  couleurs, puis des textures, puis des formes de cellules et de noyaux.
  Le réseau est coupé en deux parties :
     CORPS = les 4 blocs + la moyenne (« ce que je vois »)
     TÊTE  = les dernières couches (« ce que j'en conclus »)
  Le dropout n'est QUE dans la tête : c'est ce qui permettra d'accélérer MC Dropout.

UN SEUL MODÈLE POUR LES 3 MÉTHODES
  CNNPCam(p_dropout=0)   → CNN de référence et membres du Deep Ensemble
  CNNPCam(p_dropout=0.3) → modèle pour Monte Carlo Dropout
  Même architecture partout : la comparaison est équitable.

POUR COMPRENDRE LES MOTS DE CE FICHIER
  CNN .............. Convolutional Neural Network, réseau de neurones « convolutif ».
  CONVOLUTION ...... un petit filtre de 3 x 3 pixels qui glisse sur toute l'image et
                     réagit quand il voit un motif précis (un bord, une tache violette…).
                     Les valeurs du filtre sont APPRISES. Un bloc contient 32 à 256 filtres.
  BATCHNORM ........ « normalisation par lot » : recentre les nombres qui circulent dans
                     le réseau pour que l'apprentissage reste stable et rapide.
  ReLU ............. règle très simple : garder les nombres positifs, remplacer les
                     négatifs par 0. Sans elle, empiler des couches ne servirait à rien.
  MAXPOOL .......... réduit l'image de moitié (96 → 48 → 24 → 12 → 6) en gardant la valeur
                     la plus forte de chaque carré 2x2 : moins de calculs, vue plus large.
  GLOBAL AVERAGE POOLING ... fait la moyenne de chaque carte de motifs : on obtient 256
                     nombres qui résument l'image entière.
  COUCHE DENSE (Linear) ... combine ces 256 nombres pour fabriquer la décision.
  LOGIT ............ score brut de sortie, avant transformation en probabilité. Le réseau
                     sort 2 logits : un pour « sain », un pour « tumeur ».
  SOFTMAX .......... transforme les 2 logits en 2 probabilités positives qui font 100 %.
  DROPOUT .......... pendant l'apprentissage, éteint au hasard 30 % des neurones à chaque
                     lot. Ça oblige le réseau à ne pas dépendre d'un seul neurone
                     (comme une équipe qui s'entraîne avec des joueurs absents).
  MONTE CARLO DROPOUT ..... on GARDE ce dropout allumé au moment de prédire : chaque passage
                     donne une réponse légèrement différente. Si 30 passages sont d'accord,
                     le modèle est sûr ; s'ils se contredisent, il hésite.
  MODE train / eval ...... un réseau PyTorch a deux modes. « eval » = mode prédiction :
                     dropout éteint, BatchNorm figée. activer_dropout() met tout en
                     « eval » PUIS rallume SEULEMENT le dropout. Si on rallumait aussi la
                     BatchNorm, elle se recalculerait sur le lot en cours et fausserait
                     les réponses.
  VRAM ............. la mémoire de la carte graphique (4 Go ici). Ce modèle en utilise
                     environ 0,7 Go par lot de 128 : large marge.

ENTRÉES / SORTIES : aucune (on définit le modèle, on ne l'entraîne pas ici)
LANCER (test)     : PY src\models.py → nombre de boutons, mémoire, vérification MC Dropout
==============================================================================
"""
import torch
from torch import nn


# But : un bloc convolutif = convolution → BatchNorm → ReLU (répété), puis MaxPool.
def bloc_convolutif(entree, sortie, nb_convolutions):
    couches = []
    for i in range(nb_convolutions):
        # Convolution 3x3 : un petit filtre appris qui glisse sur l'image et détecte un motif.
        couches.append(nn.Conv2d(entree if i == 0 else sortie, sortie, kernel_size=3, padding=1, bias=False))
        # BatchNorm : recentre les activations pour stabiliser l'apprentissage.
        couches.append(nn.BatchNorm2d(sortie))
        # ReLU : non-linéarité max(0, x).
        couches.append(nn.ReLU(inplace=True))
    # MaxPool 2x2 : divise la résolution par 2 (96 → 48 → 24 → 12 → 6).
    couches.append(nn.MaxPool2d(2))
    return nn.Sequential(*couches)


class CNNPCam(nn.Module):
    # p_dropout = 0   → CNN de référence (dropout inactif)
    # p_dropout = 0.3 → modèle utilisé pour Monte Carlo Dropout
    def __init__(self, p_dropout=0.0):
        super().__init__()
        self.p_dropout = p_dropout
        # Corps : extrait les caractéristiques visuelles de l'image.
        self.corps = nn.Sequential(
            bloc_convolutif(3, 32, 2),       # 3×96×96   → 32×48×48
            bloc_convolutif(32, 64, 2),      #           → 64×24×24
            bloc_convolutif(64, 128, 2),     #           → 128×12×12
            bloc_convolutif(128, 256, 1),    #           → 256×6×6
            # Global Average Pooling : moyenne de chaque carte → vecteur de 256 nombres.
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        # Tête : décide « sain » ou « tumeur ». Le dropout éteint au hasard une part
        # p_dropout des neurones ; c'est lui qu'on garde actif pour MC Dropout.
        self.tete = nn.Sequential(
            nn.Dropout(p_dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p_dropout),
            nn.Linear(128, 2),               # 2 logits : [sain, tumeur]
        )

    def forward(self, x):
        return self.tete(self.corps(x))      # logits (avant softmax)


# But : MC Dropout = réseau en mode évaluation (BatchNorm figée, statistiques apprises),
#       SAUF les couches dropout, remises en mode entraînement (masques aléatoires).
def activer_dropout(modele):
    modele.eval()
    for couche in modele.modules():
        if isinstance(couche, nn.Dropout):
            couche.train()


def compter_parametres(modele):
    return sum(p.numel() for p in modele.parameters())


# But : vérifier que le modèle tourne sur le GPU et mesurer sa mémoire.
if __name__ == "__main__":
    appareil = "cuda"
    modele = CNNPCam(p_dropout=0.3).to(appareil)
    print(f"Nombre de paramètres : {compter_parametres(modele):,}")

    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(128, 3, 96, 96, device=appareil)       # un faux lot de 128 images
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = modele(x)
        perte = nn.functional.cross_entropy(logits, torch.randint(0, 2, (128,), device=appareil))
    perte.backward()
    print("Sortie :", tuple(logits.shape), "| VRAM max :",
          f"{torch.cuda.max_memory_allocated() / 1024**2:.0f} Mo sur 4096")

    # Vérification MC Dropout : deux passes sur la même image doivent différer.
    activer_dropout(modele)
    with torch.no_grad():
        p1 = modele(x[:1]).softmax(1)
        p2 = modele(x[:1]).softmax(1)
    print("Deux passes MC différentes :", not torch.allclose(p1, p2))
