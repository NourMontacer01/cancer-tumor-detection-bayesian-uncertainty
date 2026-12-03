r"""
==============================================================================
FICHIER : src/analyse.py           ÉTAPES DU PROJET : 5, 6, 7, 8 (l'analyse complète)

EN UNE PHRASE
  Le grand bilan : on relit TOUTES les réponses sauvegardées des modèles et on produit
  tous les tableaux et toutes les figures du rapport, en une minute, sans réentraîner.

L'HISTOIRE
  Entraîner les modèles prend plus d'une heure. Si on devait réentraîner à chaque
  fois qu'on veut changer un graphique, on n'aurait jamais fini. C'est pour ça que
  chaque modèle a sauvegardé ses réponses (règle d'or) : ce script n'a plus qu'à les
  relire et à calculer.

CE QUE FAIT LE SCRIPT, DANS L'ORDRE
  1. TEMPERATURE SCALING — trouve, sur calib, la température qui corrige la confiance de
     chaque méthode (voir uncertainty.py).
  2. NOTES SUR L'EXAMEN (test) — exactitude, AUC, Brier, NLL, ECE, avant et après correction
     (voir metrics.py).
  3. LE DOUTE AIDE-T-IL ? — le modèle doute-t-il davantage sur les images qu'il rate ? Si oui,
     son incertitude permet de repérer ses propres erreurs.
  4. PRÉDICTION CONFORME — seuil sur calib, puis couverture (doit valoir ≈ 90 %) et
     proportion de réponses « je ne sais pas » sur test.
  5. COÛT — temps d'entraînement, temps de réponse, mémoire de chaque méthode.
  6. CRASH-TEST — mêmes mesures sur les images abîmées (voir robustesse.py).
  7. IMAGES INCONNUES — le modèle sépare-t-il PCam de CIFAR-10 grâce à son doute ?

POUR COMPRENDRE LES MOTS DE CE FICHIER
  AUROC DE DÉTECTION .. même idée que l'AUC, appliquée à une autre question : « le doute
                    du modèle permet-il de distinguer les cas A des cas B ? » (erreurs vs
                    bonnes réponses, ou CIFAR-10 vs PCam). 0,5 = non, 1 = parfaitement.
  CSV ............. tableau en texte simple, lisible dans Excel.
  JSON ............ fichier texte structuré (dictionnaires, listes). resultats.json
                    contient TOUS les chiffres du rapport ; les PDF le lisent directement.
  PANDAS .......... bibliothèque Python pour manipuler des tableaux (comme Excel en code).

ENTRÉES  : outputs/predictions/**, outputs/models/*_cout.json
SORTIES  : outputs/resultats/metriques_test.csv, cout_calcul.csv, decalage.csv,
           outputs/resultats/resultats.json, outputs/figures/*.png
LANCER   : PY src\analyse.py
==============================================================================
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import plots
from data import NIVEAUX_DEGRADATION
from metrics import entropie, info_mutuelle, toutes_les_metriques
from uncertainty import (ajuster_temperature, charger_labels, charger_passes,
                         couverture_et_taille, ensembles_conformes, probas_moyennes,
                         probas_passes, seuil_conforme)

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = DOSSIER_PROJET / "outputs" / "models"
DOSSIER_ROBUSTESSE = DOSSIER_PROJET / "outputs" / "predictions" / "robustesse"
DOSSIER_RESULTATS = DOSSIER_PROJET / "outputs" / "resultats"
METHODES = ["cnn", "mcd", "ensemble"]
ALPHA = 0.10                                   # prédiction conforme à 90 %


def lire_json(nom):
    return json.loads((DOSSIER_MODELES / nom).read_text(encoding="utf-8"))


# But : transformer un fichier .npz de robustesse en logits (passes, N, 2) par méthode.
def passes_depuis_npz(npz, methode):
    if methode == "cnn":
        return npz["cnn_s0"][None]
    if methode == "mcd":
        return npz["mcd_mc"]
    return np.stack([npz["cnn_s0"], npz["cnn_s1"], npz["cnn_s2"]])


def main():
    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)
    resultats = {}
    y_calib, y_test = charger_labels("calib"), charger_labels("test")

    # ------------------------------------------------------------ 1. temperature (sur calib)
    temperatures = {m: ajuster_temperature(charger_passes(m, "calib"), y_calib) for m in METHODES}
    resultats["temperatures"] = temperatures
    print("Températures :", {m: round(t, 3) for m, t in temperatures.items()})

    # ------------------------------------------------------------ 2. métriques sur test
    lignes, avant, apres, seuils_q = [], {}, {}, {}
    incertitudes = {}
    for m in METHODES:
        L = charger_passes(m, "test")
        avant[m] = probas_moyennes(L)
        apres[m] = probas_moyennes(L, temperatures[m])
        for etat, p in [("avant", avant[m]), ("après", apres[m])]:
            lignes.append({"methode": m, "temperature_scaling": etat, **toutes_les_metriques(p, y_test)})

        # Incertitude : entropie (totale) et information mutuelle (épistémique)
        pp = probas_passes(L, temperatures[m])
        ent, mi = entropie(apres[m]), info_mutuelle(pp)
        erreur = (apres[m].argmax(1) != y_test).astype(int)
        incertitudes[m] = {
            "entropie_moy_correct": float(ent[erreur == 0].mean()),
            "entropie_moy_erreur": float(ent[erreur == 1].mean()),
            "info_mutuelle_moy": float(mi.mean()),
            # Peut-on repérer les erreurs grâce à l'incertitude ? (0,5 = non, 1 = parfaitement)
            "auroc_detection_erreurs_entropie": float(roc_auc_score(erreur, ent)),
            "auroc_detection_erreurs_info_mutuelle": float(roc_auc_score(erreur, mi)) if mi.max() > 0 else None,
        }

        # Prédiction conforme : seuil sur calib (probas après température), mesure sur test
        p_calib = probas_moyennes(charger_passes(m, "calib"), temperatures[m])
        seuils_q[m] = seuil_conforme(p_calib, y_calib, ALPHA)
        incertitudes[m]["conforme_test"] = couverture_et_taille(ensembles_conformes(apres[m], seuils_q[m]), y_test)
        incertitudes[m]["seuil_conforme_q"] = seuils_q[m]

        # Contrôle d'échangeabilité : seuil appris sur une moitié de calib, couverture
        # mesurée sur l'AUTRE moitié (mêmes conditions). Si on retrouve ≈ 90 %, la
        # méthode est correcte ; un écart sur test vient alors des données, pas du code.
        moities = np.random.default_rng(0).permutation(len(y_calib))
        a, b = moities[: len(y_calib) // 2], moities[len(y_calib) // 2:]
        q_a = seuil_conforme(p_calib[a], y_calib[a], ALPHA)
        incertitudes[m]["conforme_calib_moitie"] = couverture_et_taille(ensembles_conformes(p_calib[b], q_a), y_calib[b])

        # Écart de distribution entre calib (split officiel « valid ») et test
        p_calib_avant = probas_moyennes(charger_passes(m, "calib"))
        incertitudes[m]["exactitude_calib"] = float((p_calib_avant.argmax(1) == y_calib).mean())

    tableau = pd.DataFrame(lignes)
    tableau.to_csv(DOSSIER_RESULTATS / "metriques_test.csv", index=False)
    resultats["metriques_test"] = lignes
    resultats["incertitude_test"] = incertitudes
    print(tableau.round(4).to_string(index=False))

    # ------------------------------------------------------------ 3. coût de calcul
    c0, cm, mc = lire_json("cnn_s0_cout.json"), lire_json("mcd_cout.json"), lire_json("mcd_mc_cout.json")
    membres = [lire_json(f"cnn_s{i}_cout.json") for i in range(3)]
    couts = {
        "cnn": {"entrainements": 1, "passes_inference": 1,
                "duree_entrainement_min": c0["duree_entrainement_s"] / 60,
                "inference_ms_par_image": c0["temps_inference_par_image_ms"],
                "vram_max_mo": c0["vram_max_entrainement_mo"], "epoques": c0["epoques_effectuees"]},
        "mcd": {"entrainements": 1, "passes_inference": mc["T"],
                "duree_entrainement_min": cm["duree_entrainement_s"] / 60,
                "inference_ms_par_image": mc["temps_inference_par_image_ms"],
                "vram_max_mo": max(cm["vram_max_entrainement_mo"], mc["vram_max_inference_mo"]),
                "epoques": cm["epoques_effectuees"]},
        "ensemble": {"entrainements": 3, "passes_inference": 3,
                     "duree_entrainement_min": sum(c["duree_entrainement_s"] for c in membres) / 60,
                     "inference_ms_par_image": sum(c["temps_inference_par_image_ms"] for c in membres),
                     "vram_max_mo": max(c["vram_max_entrainement_mo"] for c in membres),
                     "epoques": [c["epoques_effectuees"] for c in membres]},
    }
    pd.DataFrame(couts).T.to_csv(DOSSIER_RESULTATS / "cout_calcul.csv")
    resultats["couts"] = couts

    # ------------------------------------------------------------ 4. figures de calibration
    plots.diagramme_fiabilite(avant, y_test, "Fiabilité sur test (avant temperature scaling)",
                              "fiabilite_test_avant.png")
    plots.diagramme_fiabilite(apres, y_test, "Fiabilité sur test (après temperature scaling)",
                              "fiabilite_test_apres.png")
    plots.fiabilite_avant_apres(avant, apres, y_test)
    plots.courbes_apprentissage({n: lire_json(f"{n}_cout.json")["historique"]
                                 for n in ["cnn_s0", "mcd", "cnn_s1", "cnn_s2"]})

    # ------------------------------------------------------------ 5. décalage de distribution
    if (DOSSIER_ROBUSTESSE / "labels.npz").exists():
        y_sous = np.load(DOSSIER_ROBUSTESSE / "labels.npz")["y"]
        decalage, couvertures = {}, {}
        for deg, niveaux in NIVEAUX_DEGRADATION.items():
            decalage[deg] = {m: [] for m in METHODES}
            couvertures[deg] = {m: [] for m in METHODES}
            for i, intensite in enumerate(niveaux):
                npz = np.load(DOSSIER_ROBUSTESSE / f"{deg}_{i}.npz")
                for m in METHODES:
                    p = probas_moyennes(passes_depuis_npz(npz, m), temperatures[m])
                    mesures = toutes_les_metriques(p, y_sous)
                    conf = couverture_et_taille(ensembles_conformes(p, seuils_q[m]), y_sous)
                    mesures.update({"intensite": intensite, **conf,
                                    "entropie_moy": float(entropie(p).mean())})
                    decalage[deg][m].append(mesures)
                    couvertures[deg][m].append(conf["couverture"])
        resultats["decalage"] = decalage
        pd.DataFrame([{"degradation": d, "niveau": i, "methode": m, **s}
                      for d in decalage for m in METHODES for i, s in enumerate(decalage[d][m])]
                     ).to_csv(DOSSIER_RESULTATS / "decalage.csv", index=False)
        plots.courbes_decalage(decalage)
        plots.couverture_decalage(couvertures)
        ex = np.load(DOSSIER_ROBUSTESSE / "exemples.npz")
        plots.exemples_degradations({k: list(ex[k]) for k in ex.files})

        # -------------------------------------------------------- 6. hors distribution (OOD)
        if (DOSSIER_ROBUSTESSE / "ood_cifar10.npz").exists():
            dedans_npz = np.load(DOSSIER_ROBUSTESSE / "flou_0.npz")       # test d'origine
            dehors_npz = np.load(DOSSIER_ROBUSTESSE / "ood_cifar10.npz")
            ent_in, ent_out, ood = {}, {}, {}
            for m in METHODES:
                Lin, Lout = passes_depuis_npz(dedans_npz, m), passes_depuis_npz(dehors_npz, m)
                pin, pout = probas_moyennes(Lin, temperatures[m]), probas_moyennes(Lout, temperatures[m])
                ent_in[m], ent_out[m] = entropie(pin), entropie(pout)
                etiquettes = np.r_[np.zeros(len(pin)), np.ones(len(pout))]   # 1 = image étrangère
                mi_in = info_mutuelle(probas_passes(Lin, temperatures[m]))
                mi_out = info_mutuelle(probas_passes(Lout, temperatures[m]))
                ood[m] = {"auroc_entropie": float(roc_auc_score(etiquettes, np.r_[ent_in[m], ent_out[m]])),
                          "auroc_info_mutuelle": float(roc_auc_score(etiquettes, np.r_[mi_in, mi_out]))
                          if m != "cnn" else None,
                          "entropie_moy_pcam": float(ent_in[m].mean()),
                          "entropie_moy_cifar": float(ent_out[m].mean()),
                          "part_cifar_predit_tumeur": float((pout.argmax(1) == 1).mean())}
            resultats["ood"] = ood
            plots.histogrammes_entropie(ent_in, ent_out, {m: ood[m]["auroc_entropie"] for m in METHODES})

    (DOSSIER_RESULTATS / "resultats.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Résultats écrits dans outputs/resultats/")


if __name__ == "__main__":
    main()
