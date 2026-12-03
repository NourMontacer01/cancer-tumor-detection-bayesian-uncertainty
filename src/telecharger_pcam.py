r"""
==============================================================================
FICHIER : src/telecharger_pcam.py                 ÉTAPE DU PROJET : 1 (les données)

EN UNE PHRASE
  On va chercher sur internet les 327 680 petites photos de tissu du jeu PCam et on
  vérifie qu'elles sont arrivées intactes.

L'HISTOIRE
  Avant d'apprendre quoi que ce soit, un modèle a besoin d'exemples. PCam
  (PatchCamelyon) est une collection publique de photos de ganglions lymphatiques
  prises au microscope, découpées en petits carrés de 96 x 96 pixels appelés
  IMAGETTES. Pour chacune, un expert a noté si elle contient du cancer ou non.
  Ce script télécharge ces données, les vérifie et les décompresse.

CE QUE FAIT LE SCRIPT, PAS À PAS
  1. Il vérifie qu'il reste au moins 15 Go libres sur le disque.
  2. Il télécharge 6 fichiers : pour chacun des 3 « splits » officiels (train, valid,
     test), un fichier d'images (« _x ») et un fichier de réponses (« _y »).
  3. Il vérifie l'empreinte MD5 de chaque fichier (voir ci-dessous).
  4. Il décompresse les fichiers et affiche combien d'imagettes ils contiennent.

POUR COMPRENDRE LES MOTS DE CE FICHIER
  IMAGETTE ......... petite image de 96 x 96 pixels, en couleur. On dit aussi « patch ».
  LABEL ............ la bonne réponse associée à une imagette : 0 = tissu sain,
                     1 = présence de cancer (métastase) dans le carré central 32 x 32.
  SPLIT ............ une « part » du jeu de données. Les auteurs ont déjà coupé PCam en
                     3 parts : train (262 144 imagettes), valid (32 768), test (32 768).
  HDF5 (.h5) ....... un format de fichier conçu pour stocker d'énormes tableaux de
                     nombres (ici des milliers d'images) et en lire une partie seulement.
                     Pense à un classeur géant dont on peut ouvrir un seul tiroir.
  .gz .............. fichier compressé (comme un .zip) pour qu'il soit plus léger à
                     télécharger. Il faut le décompresser avant usage.
  ZENODO ........... site d'archivage scientifique du CERN. Les auteurs de PCam y ont
                     déposé une copie officielle de leurs fichiers.
  CURL ............. petit programme de téléchargement intégré à Windows. Son option
                     « -C - » REPREND un téléchargement coupé là où il s'était arrêté.
  MD5 / EMPREINTE .. un code de 32 caractères calculé à partir de TOUT le contenu d'un
                     fichier, comme une empreinte digitale. Si un seul octet change,
                     l'empreinte change complètement. On compare celle de notre fichier
                     à celle publiée officiellement : identiques = fichier intact.

POURQUOI PAS LA FONCTION TOUTE FAITE DE TORCHVISION ?
  Elle télécharge depuis Google Drive, qui a coupé à 84 % sans possibilité de reprise.
  Zenodo + curl reprend automatiquement en cas de coupure.

ENTRÉE   : internet
SORTIES  : data/pcam/camelyonpatch_level_2_split_{train,valid,test}_{x,y}.h5
LANCER   : PowerShell, dossier pcam-incertitude →  PY src\telecharger_pcam.py
           (PY = le python de l'environnement virtuel, voir README)
==============================================================================
"""
import gzip
import hashlib
import shutil
import subprocess
from pathlib import Path

import h5py

DOSSIER_PCAM = Path(__file__).resolve().parent.parent / "data" / "pcam"
URL_ZENODO = "https://zenodo.org/records/2546921/files/{}.gz?download=1"

# Nom du fichier et empreinte MD5 officielle du .gz (mêmes valeurs que torchvision)
FICHIERS = {
    "camelyonpatch_level_2_split_train_x.h5": "1571f514728f59376b705fc836ff4b63",
    "camelyonpatch_level_2_split_train_y.h5": "35c2d7259d906cfc8143347bb8e05be7",
    "camelyonpatch_level_2_split_valid_x.h5": "d5b63470df7cfa627aeec8b9dc0c066e",
    "camelyonpatch_level_2_split_valid_y.h5": "2b85f58b927af9964a4c15b8f7e8f179",
    "camelyonpatch_level_2_split_test_x.h5":  "d8c2d60d490dbd479f8199bdfa0cf6ec",
    "camelyonpatch_level_2_split_test_y.h5":  "60a7035772fbdb7f34eb86d4420cf66a",
}


def verifier_espace_disque(minimum_go=15):
    libre_go = shutil.disk_usage(DOSSIER_PCAM).free / 1024**3
    print(f"Espace libre : {libre_go:.1f} Go", flush=True)
    if libre_go < minimum_go:
        raise SystemExit(f"Pas assez de place : il faut au moins {minimum_go} Go.")


# But : calculer l'empreinte MD5 d'un fichier (sa « carte d'identité » numérique).
def md5_fichier(chemin):
    h = hashlib.md5()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(morceau)
    return h.hexdigest()


# But : télécharger un .gz avec reprise, vérifier son MD5, puis le décompresser.
def telecharger_un_fichier(nom, md5_attendu):
    h5 = DOSSIER_PCAM / nom
    gz = DOSSIER_PCAM / (nom + ".gz")
    if h5.exists():
        print(f"[déjà présent] {nom}", flush=True)
        return
    for essai in [1, 2]:
        print(f"[téléchargement] {nom} (essai {essai})", flush=True)
        subprocess.run(["curl.exe", "-L", "-C", "-", "--retry", "20", "--retry-delay", "5",
                        "--retry-all-errors", "-o", str(gz), URL_ZENODO.format(nom)], check=True)
        if md5_fichier(gz) == md5_attendu:
            break
        print(f"[MD5 incorrect] {nom} : on recommence depuis zéro", flush=True)
        gz.unlink()
    else:
        raise SystemExit(f"Échec du téléchargement de {nom}")
    print(f"[décompression] {nom}", flush=True)
    with gzip.open(gz, "rb") as source, open(h5, "wb") as cible:
        shutil.copyfileobj(source, cible, length=16 * 1024 * 1024)
    gz.unlink()                                  # on libère la place du .gz


def verifier_contenu():
    for nom in sorted(FICHIERS):
        if nom.endswith("_y.h5"):
            with h5py.File(DOSSIER_PCAM / nom, "r") as f:
                y = f["y"][:].ravel()            # labels 0 (sain) ou 1 (tumeur)
            print(f"{nom} : {len(y)} imagettes, {y.mean():.1%} de tumeurs", flush=True)


if __name__ == "__main__":  # obligatoire sous Windows (voir dossier, section 12)
    DOSSIER_PCAM.mkdir(parents=True, exist_ok=True)
    verifier_espace_disque()
    for nom, md5 in FICHIERS.items():
        telecharger_un_fichier(nom, md5)
    verifier_contenu()
    print("TERMINE", flush=True)
