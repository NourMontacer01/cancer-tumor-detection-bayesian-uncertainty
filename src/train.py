r"""
==============================================================================
FICHIER : src/train.py         ÉTAPES DU PROJET : 2, 3, 4 (entraîner les modèles)

EN UNE PHRASE
  On fait réviser le réseau sur 120 000 exemples jusqu'à ce qu'il reconnaisse les
  tumeurs, et on sauvegarde ses réponses et ce que ça a coûté.

L'HISTOIRE
  Apprendre, pour un réseau, c'est répéter la même boucle des milliers de fois :
    1. on lui montre un lot de 128 imagettes ;
    2. il répond (au début, au hasard) ;
    3. on mesure à quel point il s'est trompé : c'est la PERTE ;
    4. on calcule dans quel sens tourner chacun des 616 034 boutons pour se tromper
       un peu moins (RÉTROPROPAGATION) ;
    5. on tourne les boutons d'un petit pas (OPTIMISEUR).
  Un passage complet sur les 120 000 imagettes s'appelle une ÉPOQUE (~3 minutes ici).
  Après chaque époque, on passe les DEVOIRS (val) et on garde la meilleure version.

ON LE LANCE 4 FOIS
  --nom cnn_s0 --graine 0          → CNN de référence (et membre 1 de l'ensemble)
  --nom mcd    --p_dropout 0.3     → modèle MC Dropout
  --nom cnn_s1 --graine 1          → membre 2 du Deep Ensemble
  --nom cnn_s2 --graine 2          → membre 3 du Deep Ensemble
  Changer la graine change le point de départ des boutons et l'ordre des images :
  on obtient 3 modèles différents, nécessaires pour l'ensemble.

POUR COMPRENDRE LES MOTS DE CE FICHIER
  PERTE (loss) ..... un nombre qui mesure l'erreur. Plus il est petit, mieux c'est.
  ENTROPIE CROISÉE . la perte utilisée ici. Si la bonne réponse est « tumeur » et que le
                     modèle lui donne 90 %, la perte est petite (−log 0,9 ≈ 0,1) ; s'il lui
                     donne 1 %, la perte est énorme (−log 0,01 ≈ 4,6). Elle punit fort les
                     erreurs commises avec assurance.
  NLL .............. « Negative Log-Likelihood ». C'est EXACTEMENT l'entropie croisée, vue
                     sous l'angle des probabilités. L'appris par cœur pour l'oral :
                     « minimiser l'entropie croisée = maximiser la vraisemblance ».
  VRAISEMBLANCE .... la probabilité que le modèle donnait aux vraies réponses. Un bon modèle
                     rend les vraies réponses très probables.
  RÉTROPROPAGATION . méthode automatique (PyTorch la fait pour nous) qui calcule, pour
                     chaque bouton, s'il faut le tourner vers le haut ou le bas : le GRADIENT.
  OPTIMISEUR AdamW . la recette qui tourne les boutons. « Adam » adapte la taille du pas
                     pour chaque bouton ; le « W » ajoute le weight decay.
  TAUX D'APPRENTISSAGE (lr) ... la taille des pas (ici 0,001). Trop grand : on saute
                     par-dessus la bonne réponse ; trop petit : on n'avance pas.
  WEIGHT DECAY ..... pénalité qui empêche les boutons de prendre des valeurs énormes.
                     En langage probabiliste, c'est un A PRIORI : on suppose AVANT de voir
                     les données que les bons boutons sont proches de 0.
  MAP .............. « Maximum A Posteriori » : la meilleure combinaison de boutons en
                     tenant compte des données ET de l'a priori. C'est ce qu'on obtient ici.
  COSINE ANNEALING . on réduit doucement la taille des pas au fil des époques : grands
                     pas au début pour avancer vite, petits pas à la fin pour peaufiner.
  ÉPOQUE ........... un passage complet sur toutes les imagettes d'entraînement.
  EARLY STOPPING ... arrêt anticipé : si le score sur val ne s'améliore plus pendant 3
                     époques, on arrête (le modèle commence à apprendre par cœur).
  CHECKPOINT (.pt) . sauvegarde des boutons du modèle à un instant donné.
  SURAPPRENTISSAGE . quand le modèle apprend les exercices par cœur au lieu de comprendre :
                     très bon sur train, moins bon sur val. Val sert à le détecter.
  FLOAT32 / FLOAT16 . précision des nombres (32 ou 16 bits). Le float16 (« précision
                     mixte », AMP) va plus vite sur les cartes récentes, mais sur NOTRE
                     GTX 1650, on a MESURÉ qu'il était 2,3x plus lent et qu'il produisait
                     des erreurs (NaN = « Not a Number »). On reste donc en float32.
  TQDM ............. bibliothèque qui affiche la barre de progression et le temps restant.
  LOGITS SAUVEGARDÉS . à la fin, on enregistre les scores du modèle sur val, calib et test.
                     Toute l'analyse repartira de ces fichiers SANS réentraîner (règle d'or).

ENTRÉES  : data/cache/*.npy
SORTIES  : outputs/models/<nom>.pt (les boutons), outputs/models/<nom>_cout.json (temps,
           mémoire), outputs/predictions/<nom>_{val,calib,test}_logits.npy, labels_*.npy
LANCER   : PY src\train.py --nom cnn_s0 --graine 0 --epoques 6
==============================================================================
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import DatasetPCam, charger_jeu, charger_stats, fixer_graine, normaliser_lot
from models import CNNPCam, compter_parametres

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = DOSSIER_PROJET / "outputs" / "models"
DOSSIER_PREDICTIONS = DOSSIER_PROJET / "outputs" / "predictions"


# But : calculer les logits d'un modèle sur un tableau d'images, par lots, sans gradient.
@torch.no_grad()
def predire_logits(modele, x, stats, taille_lot=512):
    modele.eval()                                       # dropout OFF, BatchNorm figée
    sorties = []
    for debut in range(0, len(x), taille_lot):
        lot = torch.from_numpy(x[debut:debut + taille_lot]).permute(0, 3, 1, 2).cuda()
        # Évaluation en float32 : en float16, la GTX 1650 produit des NaN (mesuré).
        sorties.append(modele(normaliser_lot(lot, stats)).cpu())
    return torch.cat(sorties).numpy()


# But : NLL (= entropie croisée moyenne) et exactitude à partir des logits.
def nll_et_exactitude(logits, y):
    logits_t, y_t = torch.from_numpy(logits), torch.from_numpy(y)
    nll = nn.functional.cross_entropy(logits_t, y_t).item()
    exactitude = (logits_t.argmax(1) == y_t).float().mean().item()
    return nll, exactitude


def main():
    # ------------------------------------------------------------ options
    parser = argparse.ArgumentParser()
    parser.add_argument("--nom", required=True)              # ex. cnn_s0, mcd, cnn_s1
    parser.add_argument("--p_dropout", type=float, default=0.0)
    parser.add_argument("--graine", type=int, default=0)
    parser.add_argument("--epoques", type=int, default=10)
    parser.add_argument("--taille_lot", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max_images", type=int, default=None)  # essai rapide
    # Précision mixte désactivée par défaut : mesurée 2,3x PLUS LENTE sur GTX 1650
    # (pas de Tensor Cores) et source de NaN. On la garde en option pour comparaison.
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    DOSSIER_PREDICTIONS.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ données
    fixer_graine(args.graine)
    torch.backends.cudnn.benchmark = True      # cuDNN choisit l'algorithme le plus rapide
    stats = charger_stats()
    x_train, y_train = charger_jeu("train")
    x_val, y_val = charger_jeu("val")
    if args.max_images:                         # sous-ensemble pour un essai rapide
        rng = np.random.default_rng(args.graine)
        garde = rng.choice(len(y_train), args.max_images, replace=False)
        x_train, y_train = x_train[garde], y_train[garde]
    # num_workers=0 : les images sont déjà en mémoire, inutile de lancer des
    # sous-processus (coûteux sous Windows).
    chargeur = DataLoader(DatasetPCam(x_train, y_train, augmenter=True),
                          batch_size=args.taille_lot, shuffle=True, num_workers=0,
                          pin_memory=True, drop_last=True,
                          generator=torch.Generator().manual_seed(args.graine))

    # ------------------------------------------------------------ modèle et optimisation
    modele = CNNPCam(p_dropout=args.p_dropout).cuda()
    # AdamW : descente de gradient adaptative ; weight_decay = a priori gaussien sur les poids.
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Cosine annealing : le pas d'apprentissage diminue doucement au fil des époques.
    planificateur = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, T_max=args.epoques)
    critere = nn.CrossEntropyLoss()             # = NLL d'un modèle catégoriel
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)   # précision mixte (option)

    print(f"Modèle {args.nom} | p_dropout={args.p_dropout} | graine={args.graine} | "
          f"{compter_parametres(modele):,} paramètres | {len(y_train)} images d'entraînement")

    # ------------------------------------------------------------ entraînement
    historique, meilleure_nll, epoques_sans_progres = [], float("inf"), 0
    torch.cuda.reset_peak_memory_stats()
    debut_entrainement = time.perf_counter()
    for epoque in range(1, args.epoques + 1):
        modele.train()
        perte_cumulee = 0.0
        barre = tqdm(chargeur, desc=f"Époque {epoque}/{args.epoques}", unit="lot")
        for x, y in barre:
            x = normaliser_lot(x.cuda(non_blocking=True), stats)
            y = y.cuda(non_blocking=True)
            optimiseur.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                perte = critere(modele(x), y)
            scaler.scale(perte).backward()      # rétropropagation (perte mise à l'échelle)
            scaler.step(optimiseur)
            scaler.update()
            perte_cumulee += perte.item()
            barre.set_postfix(perte=f"{perte.item():.3f}")
        planificateur.step()

        # Évaluation sur val : c'est elle qui décide du meilleur modèle
        nll_val, acc_val = nll_et_exactitude(predire_logits(modele, x_val, stats), y_val)
        historique.append({"epoque": epoque, "perte_train": perte_cumulee / len(chargeur),
                           "nll_val": nll_val, "exactitude_val": acc_val})
        print(f"  → perte train {historique[-1]['perte_train']:.4f} | "
              f"NLL val {nll_val:.4f} | exactitude val {acc_val:.2%}", flush=True)

        if np.isfinite(nll_val) and nll_val < meilleure_nll:   # nouveau meilleur modèle
            meilleure_nll, epoques_sans_progres = nll_val, 0
            torch.save(modele.state_dict(), DOSSIER_MODELES / f"{args.nom}.pt")
        else:
            epoques_sans_progres += 1
            if epoques_sans_progres >= args.patience:   # early stopping
                print(f"Arrêt anticipé : pas de progrès depuis {args.patience} époques.")
                break
    torch.cuda.synchronize()
    duree_entrainement = time.perf_counter() - debut_entrainement
    vram_entrainement = torch.cuda.max_memory_allocated() / 1024**2

    # ------------------------------------------------------------ prédictions (règle d'or)
    modele.load_state_dict(torch.load(DOSSIER_MODELES / f"{args.nom}.pt"))
    temps_inference = {}
    for jeu in ["val", "calib", "test"]:
        x, y = charger_jeu(jeu)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = predire_logits(modele, x, stats)
        torch.cuda.synchronize()
        temps_inference[jeu] = time.perf_counter() - t0
        np.save(DOSSIER_PREDICTIONS / f"{args.nom}_{jeu}_logits.npy", logits)
        np.save(DOSSIER_PREDICTIONS / f"labels_{jeu}.npy", y)
        nll, acc = nll_et_exactitude(logits, y)
        print(f"{jeu:6s}: NLL {nll:.4f} | exactitude {acc:.2%}")

    # ------------------------------------------------------------ coût de calcul
    nb_test = len(charger_jeu("test")[1])
    cout = {"nom": args.nom, "p_dropout": args.p_dropout, "graine": args.graine,
            "nb_images_train": int(len(y_train)), "epoques_effectuees": len(historique),
            "duree_entrainement_s": duree_entrainement, "vram_max_entrainement_mo": vram_entrainement,
            "temps_inference_test_s": temps_inference["test"],
            "temps_inference_par_image_ms": 1000 * temps_inference["test"] / nb_test,
            "historique": historique, "options": vars(args)}
    (DOSSIER_MODELES / f"{args.nom}_cout.json").write_text(json.dumps(cout, indent=2))
    print(f"Terminé en {duree_entrainement / 60:.1f} min | VRAM max {vram_entrainement:.0f} Mo")


if __name__ == "__main__":   # obligatoire sous Windows
    main()
