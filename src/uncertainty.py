r"""
==============================================================================
FICHIER : src/uncertainty.py   ÉTAPES : 3 (MC Dropout), 4 (ensemble), 6 (calibration), 8 (conforme)

EN UNE PHRASE
  C'est le cœur du projet : on apprend au modèle à dire À QUEL POINT il est sûr de lui,
  et à avouer « je ne sais pas » quand il le faut.

L'HISTOIRE
  En médecine, un modèle qui se trompe avec assurance est dangereux. Un modèle qui
  dit « je ne suis pas sûr, un médecin devrait vérifier » est utile. Ce fichier
  contient les 3 façons de mesurer le doute, et 2 corrections.

LES 3 MÉTHODES
  1. CNN DE RÉFÉRENCE : une seule réponse ; sa « confiance » est le pourcentage du
     softmax. Défaut connu : il est souvent trop sûr de lui.
  2. MONTE CARLO DROPOUT (predire_mc) : on pose 30 fois la même question avec le dropout
     allumé. Comme demander l'avis à 30 versions légèrement différentes du même médecin.
     Moyenne des 30 réponses = réponse finale ; désaccord entre elles = doute.
     Astuce de vitesse : le corps du réseau ne change pas d'une passe à l'autre (le
     dropout n'est que dans la tête). On calcule donc le corps 1 fois et la tête 30 fois.
  3. DEEP ENSEMBLE : 3 réseaux entraînés séparément (graines 0, 1, 2). Comme demander
     l'avis à 3 médecins indépendants. Plus fiable en général, mais 3x plus cher.

LES 2 CORRECTIONS
  A. TEMPERATURE SCALING (ajuster_temperature)
     Problème : le modèle dit « 99 % » alors qu'il n'a raison que 90 % du temps.
     Solution : on divise tous ses scores bruts (logits) par un nombre T avant de les
     transformer en pourcentages. T > 1 rend les pourcentages moins extrêmes.
     T est choisi sur calib pour que les pourcentages collent à la réalité.
     Ça ne change JAMAIS la réponse (sain ou tumeur), seulement le niveau de confiance.
  B. PRÉDICTION CONFORME (seuil_conforme, ensembles_conformes)
     Au lieu d'une seule réponse, le modèle donne un ENSEMBLE de réponses possibles :
        {sain}  ou  {tumeur}  → il est sûr ;
        {sain, tumeur}        → « je ne peux pas trancher, à revoir par un médecin ».
     Garantie mathématique : la bonne réponse est dans l'ensemble au moins 90 % du temps.
     Comment ? Sur calib, on regarde à quel point le modèle se trompe sur chaque image,
     et on choisit le SEUIL q qui couvre 90 % des cas. On applique ensuite ce seuil.
     C'est comme un filet de sécurité réglé à l'avance pour rattraper 90 % des chutes.

POUR COMPRENDRE LES MOTS DE CE FICHIER
  INCERTITUDE ALÉATOIRE .. doute qui vient de l'image elle-même (floue, ambiguë). Même un
                     expert hésiterait. On ne peut pas la réduire.
  INCERTITUDE ÉPISTÉMIQUE  doute qui vient du MODÈLE, parce qu'il n'a jamais vu de cas
                     semblable. On peut la réduire avec plus de données. MC Dropout et
                     l'ensemble la mesurent par le désaccord entre leurs avis.
  CALIBRATION ...... un modèle est bien calibré si, quand il dit « 80 % », il a raison
                     8 fois sur 10. Comme un bulletin météo fiable.
  PASSES ........... les différentes réponses obtenues : 1 (CNN), 30 (MC Dropout), 3 (ensemble).
                     charger_passes() les range toutes au même format (passes, images, 2)
                     pour que le reste du code traite les 3 méthodes de la même façon.
  SCORE DE NON-CONFORMITÉ . 1 − (probabilité donnée à la vraie réponse). Petit = le modèle
                     avait raison et était sûr ; grand = il s'est trompé.
  QUANTILE ......... valeur sous laquelle se trouve un certain pourcentage des données.
                     Le quantile 90 % des scores = le score que 90 % des images ne dépassent pas.
  COUVERTURE ....... pourcentage d'images dont la vraie réponse est dans l'ensemble prédit.
                     Doit être proche de 90 %.
  ÉCHANGEABILITÉ ... la condition de la garantie : calib et test doivent « se ressembler »
                     (même type d'images). Si les images de test sont abîmées, la garantie
                     tombe — c'est justement ce qu'on montre à l'étape 7.
  SCIPY ............ bibliothèque de calcul scientifique ; on l'utilise pour trouver le
                     meilleur T (minimize_scalar = « cherche le T qui donne la plus petite NLL »).

LANCER   : PY src\uncertainty.py → calcule et sauvegarde les 30 passes MC Dropout
SORTIES  : outputs/predictions/mcd_mc_{val,calib,test}_logits.npy, outputs/models/mcd_mc_cout.json
==============================================================================
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from data import charger_jeu, charger_stats, fixer_graine, normaliser_lot
from metrics import nll, softmax
from models import CNNPCam, activer_dropout

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = DOSSIER_PROJET / "outputs" / "models"
DOSSIER_PREDICTIONS = DOSSIER_PROJET / "outputs" / "predictions"
T_PASSES = 30                                   # nombre de passes MC Dropout
MEMBRES_ENSEMBLE = ["cnn_s0", "cnn_s1", "cnn_s2"]


# ---------------------------------------------------------------- MC Dropout
# But : T passes avec dropout actif. Le dropout n'étant que dans la tête, on calcule
#       le corps (convolutions) UNE fois puis on répète la tête T fois : même
#       résultat que T passes complètes, beaucoup plus rapide.
@torch.no_grad()
def predire_mc(modele, x, stats, T=T_PASSES, taille_lot=512):
    activer_dropout(modele)                     # BatchNorm figée, dropout actif
    sorties = []
    for debut in range(0, len(x), taille_lot):
        lot = torch.from_numpy(x[debut:debut + taille_lot]).permute(0, 3, 1, 2).cuda()
        caracteristiques = modele.corps(normaliser_lot(lot, stats))   # float32 (voir train.py)
        passes = torch.stack([modele.tete(caracteristiques) for _ in range(T)])
        sorties.append(passes.cpu())            # forme (T, lot, 2)
    return torch.cat(sorties, dim=1).numpy()    # forme (T, N, 2)


# ---------------------------------------------------------------- format commun
# But : recharger les logits sauvegardés d'une méthode sous la forme (passes, N, 2).
def charger_passes(methode, jeu):
    if methode == "cnn":                        # 1 seul modèle, 1 seule passe
        return np.load(DOSSIER_PREDICTIONS / f"cnn_s0_{jeu}_logits.npy")[None]
    if methode == "mcd":                        # 30 passes MC Dropout
        return np.load(DOSSIER_PREDICTIONS / f"mcd_mc_{jeu}_logits.npy")
    if methode == "ensemble":                   # 3 membres indépendants
        return np.stack([np.load(DOSSIER_PREDICTIONS / f"{m}_{jeu}_logits.npy")
                         for m in MEMBRES_ENSEMBLE])
    raise ValueError(methode)


def charger_labels(jeu):
    return np.load(DOSSIER_PREDICTIONS / f"labels_{jeu}.npy")


# But : probabilités de chaque passe, puis moyenne = prédiction finale de la méthode.
def probas_passes(logits_passes, temperature=1.0):
    return softmax(logits_passes, temperature)  # (passes, N, 2)


def probas_moyennes(logits_passes, temperature=1.0):
    return probas_passes(logits_passes, temperature).mean(0)   # (N, 2)


# ---------------------------------------------------------------- temperature scaling
# But : trouver la température T qui minimise la NLL sur le jeu calib.
#       T > 1 adoucit les probabilités (corrige la sur-confiance).
def ajuster_temperature(logits_passes_calib, y_calib):
    def nll_selon_t(t):
        return nll(probas_moyennes(logits_passes_calib, t), y_calib)
    resultat = minimize_scalar(nll_selon_t, bounds=(0.05, 10.0), method="bounded")
    return float(resultat.x)


# ---------------------------------------------------------------- prédiction conforme
# But : seuil q tel que l'ensemble de prédiction contienne la vraie classe ≥ 90 % du temps.
def seuil_conforme(probas_calib, y_calib, alpha=0.1):
    n = len(y_calib)
    # Score de non-conformité : 1 − probabilité donnée à la vraie classe.
    scores = 1.0 - probas_calib[np.arange(n), y_calib]
    niveau = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)     # correction échantillon fini
    return float(np.quantile(scores, niveau, method="higher"))


# But : pour chaque image, l'ensemble des classes y telles que 1 − p(y|x) ≤ q.
def ensembles_conformes(probas, q):
    return (1.0 - probas) <= q                  # tableau booléen (N, 2)


def couverture_et_taille(ensembles, y):
    couverture = float(ensembles[np.arange(len(y)), y].mean())   # vraie classe dedans ?
    taille = float(ensembles.sum(1).mean())                       # 1 = sûr, 2 = « je ne sais pas »
    part_ambigus = float((ensembles.sum(1) == 2).mean())
    return {"couverture": couverture, "taille_moyenne": taille, "part_ambigus": part_ambigus}


# ---------------------------------------------------------------- exécution directe
# But : calculer et sauvegarder les 30 passes MC Dropout (règle d'or) + leur coût.
if __name__ == "__main__":
    fixer_graine(0)
    stats = charger_stats()
    modele = CNNPCam(p_dropout=0.3).cuda()
    modele.load_state_dict(torch.load(DOSSIER_MODELES / "mcd.pt"))

    cout = {"T": T_PASSES}
    torch.cuda.reset_peak_memory_stats()
    for jeu in ["val", "calib", "test"]:
        x, y = charger_jeu(jeu)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = predire_mc(modele, x, stats)
        torch.cuda.synchronize()
        cout[f"temps_inference_{jeu}_s"] = time.perf_counter() - t0
        np.save(DOSSIER_PREDICTIONS / f"mcd_mc_{jeu}_logits.npy", logits)
        print(f"{jeu:6s}: {logits.shape} en {cout[f'temps_inference_{jeu}_s']:.1f} s")
    cout["temps_inference_par_image_ms"] = 1000 * cout["temps_inference_test_s"] / len(y)
    cout["vram_max_inference_mo"] = torch.cuda.max_memory_allocated() / 1024**2
    (DOSSIER_MODELES / "mcd_mc_cout.json").write_text(json.dumps(cout, indent=2))
    print("Passes MC sauvegardées dans outputs/predictions/")
