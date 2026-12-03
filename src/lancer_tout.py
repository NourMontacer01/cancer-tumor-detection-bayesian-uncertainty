r"""
==============================================================================
FICHIER : src/lancer_tout.py                    RÔLE : le chef d'orchestre

EN UNE PHRASE
  Une seule commande pour lancer, dans le bon ordre, tous les calculs du projet.

L'HISTOIRE
  Il y a 7 calculs à enchaîner, dont 4 entraînements d'environ 20 minutes. Les lancer
  un par un à la main, c'est risquer d'en oublier un ou de se tromper d'ordre. Ce
  script les lance à la suite, tout seul :
     cnn_s0 → mcd → cnn_s1 → cnn_s2   (les 4 entraînements, train.py)
     → mc_dropout (uncertainty.py) → robustesse (robustesse.py) → analyse (analyse.py)

SES TROIS QUALITÉS
  - REPRISE : un calcul déjà terminé (son fichier de résultat existe) est sauté. Après une
    coupure (batterie vide, plantage), il suffit de relancer la même commande.
  - JOURNAUX : chaque calcul écrit ce qu'il fait dans outputs/journaux/<calcul>.log ; le
    résumé (début, fin, durée de chaque étape) est dans outputs/journaux/lancer_tout.log.
  - ANTI-VEILLE : pendant le calcul, il empêche Windows de mettre le PC en veille.

⚠ À SAVOIR
  Le PC doit être BRANCHÉ SUR SECTEUR. Sur batterie, Windows bride la carte graphique
  (300 MHz au lieu de 2 100) et tout devient environ 7 fois plus lent : c'est ce qui
  nous est arrivé la première nuit.

POUR COMPRENDRE LES MOTS DE CE FICHIER
  SUBPROCESS ...... lancer un autre programme Python depuis celui-ci et attendre qu'il finisse.
  JOURNAL (log) ... fichier texte où un programme note ce qu'il fait, au fur et à mesure.
  SetThreadExecutionState .. fonction de Windows qui dit « ne te mets pas en veille, je travaille ».

LANCER : PowerShell, dossier pcam-incertitude →  PY src\lancer_tout.py
==============================================================================
"""
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
JOURNAUX = RACINE / "outputs" / "journaux"
PY = sys.executable
EPOQUES = "6"

ETAPES = [
    ("cnn_s0", ["src/train.py", "--nom", "cnn_s0", "--graine", "0", "--epoques", EPOQUES], "outputs/models/cnn_s0_cout.json"),
    ("mcd", ["src/train.py", "--nom", "mcd", "--p_dropout", "0.3", "--graine", "0", "--epoques", EPOQUES], "outputs/models/mcd_cout.json"),
    ("cnn_s1", ["src/train.py", "--nom", "cnn_s1", "--graine", "1", "--epoques", EPOQUES], "outputs/models/cnn_s1_cout.json"),
    ("cnn_s2", ["src/train.py", "--nom", "cnn_s2", "--graine", "2", "--epoques", EPOQUES], "outputs/models/cnn_s2_cout.json"),
    ("mc_dropout", ["src/uncertainty.py"], "outputs/models/mcd_mc_cout.json"),
    ("robustesse", ["src/robustesse.py"], "outputs/predictions/robustesse/ood_cifar10.npz"),
    ("analyse", ["src/analyse.py"], None),
]


def empecher_veille(actif):
    # SetThreadExecutionState : ES_CONTINUOUS | ES_SYSTEM_REQUIRED (Windows uniquement)
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if actif else 0))


if __name__ == "__main__":
    JOURNAUX.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", TQDM_MININTERVAL="30")
    resume = open(JOURNAUX / "lancer_tout.log", "a", encoding="utf-8")
    empecher_veille(True)
    try:
        for nom, commande, fichier_fini in ETAPES:
            if fichier_fini and (RACINE / fichier_fini).exists():
                print(f"[déjà fait] {nom}", file=resume, flush=True)
                continue
            debut = time.time()
            print(f"[début] {nom} {time.strftime('%H:%M:%S')}", file=resume, flush=True)
            with open(JOURNAUX / f"{nom}.log", "w", encoding="utf-8") as journal:
                code = subprocess.run([PY, "-u", *commande], cwd=RACINE, env=env,
                                      stdout=journal, stderr=subprocess.STDOUT).returncode
            print(f"[fin] {nom} code={code} en {(time.time() - debut) / 60:.1f} min", file=resume, flush=True)
            if code != 0:
                print("ARRET : échec", file=resume, flush=True)
                sys.exit(code)
        print(f"TOUT EST TERMINE {time.strftime('%H:%M:%S')}", file=resume, flush=True)
    finally:
        empecher_veille(False)
