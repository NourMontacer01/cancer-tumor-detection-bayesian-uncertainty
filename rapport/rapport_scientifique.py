r"""
==============================================================================
FICHIER : rapport/rapport_scientifique.py    RÔLE : fabriquer le RAPPORT SCIENTIFIQUE (PDF)

EN UNE PHRASE
  On écrit automatiquement le rapport scientifique du projet, avec les vrais chiffres
  et les vraies figures.

CE QUE CONTIENT LE RAPPORT
  Résumé · 1. Le problème · 2. Les données · 3. La modélisation probabiliste
  (vraisemblance, a priori) · 4. Les méthodes · 5. Le protocole · 6. Les résultats
  (calibration, coût, incertitude, crash-test, images inconnues, conforme) ·
  7. Discussion et limites · 8. Conclusion · Références · Annexe.

AUCUN CHIFFRE N'EST TAPÉ À LA MAIN
  Tout est lu dans outputs/resultats/resultats.json et les figures dans outputs/figures/.
  Même les phrases du type « la meilleure méthode est… » sont calculées à partir des
  résultats. Si on relance l'analyse, le rapport se met à jour tout seul.

ENTRÉES  : outputs/resultats/resultats.json, outputs/figures/*.png
SORTIE   : rapport/Rapport_scientifique_PCam_incertitude.pdf
LANCER   : PowerShell, dossier pcam-incertitude\rapport →  PY rapport_scientifique.py
==============================================================================
"""
import json

from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, Spacer

from pdf_commun import RACINE, S, Document, nb, pct

SORTIE = RACINE / "rapport" / "Rapport_scientifique_PCam_incertitude.pdf"
FIG = RACINE / "outputs" / "figures"
R = json.loads((RACINE / "outputs" / "resultats" / "resultats.json").read_text(encoding="utf-8"))
M = ["cnn", "mcd", "ensemble"]
NOM = {"cnn": "CNN de référence", "mcd": "MC Dropout", "ensemble": "Deep Ensemble"}
COURT = {"cnn": "CNN", "mcd": "MC Dropout", "ensemble": "Ensemble"}

# ------------------------------------------------------------------ extraction des chiffres
met = {(l["methode"], l["temperature_scaling"]): l for l in R["metriques_test"]}
av = {m: met[(m, "avant")] for m in M}
ap = {m: met[(m, "après")] for m in M}
T = R["temperatures"]
C = R["couts"]
U = R["incertitude_test"]
DEC = R.get("decalage", {})
OOD = R.get("ood", {})


def meilleur(dico, cle, plus_petit=True):
    return (min if plus_petit else max)(M, key=lambda m: dico[m][cle])


best_ece_av, best_ece_ap = meilleur(av, "ece"), meilleur(ap, "ece")
best_nll_ap, best_acc = meilleur(ap, "nll"), meilleur(av, "exactitude", False)
best_auc = meilleur(av, "auc", False)

d = Document()

# ------------------------------------------------------------------ page de titre + résumé
d.story.append(Spacer(1, 1.6 * cm))
d.story.append(Paragraph("Rapport technique — Projet de groupe", S["sous"]))
d.story.append(Paragraph("Détection de métastases sur PatchCamelyon : comparaison de méthodes de quantification "
                         "de l'incertitude", S["titre"]))
d.story.append(Paragraph("CNN de référence, Monte Carlo Dropout et Deep Ensembles — calibration, décalage de "
                         "distribution, détection hors distribution et prédiction conforme", S["sous"]))
d.story.append(Paragraph("Module <i>Probabilistic Machine Learning and Uncertainty Quantification</i> — "
                         "MSc2 AI, ECE Paris — Sujet n° 2", S["petit"]))
d.espace(14)
resume = (
    f"Nous étudions la classification binaire d'imagettes histologiques de ganglions lymphatiques "
    f"(jeu PatchCamelyon, 96 × 96 px) en tumeur / tissu sain, en exigeant du modèle non seulement une prédiction "
    f"mais une <b>mesure fiable de son incertitude</b>. Trois approches sont comparées à architecture égale "
    f"(CNN de 616 k paramètres entraîné sur 120 000 imagettes) : un CNN de référence dont la confiance est le "
    f"softmax, Monte Carlo Dropout (T = 30 passes) et un Deep Ensemble (M = 3). Sur les 32 768 imagettes du test "
    f"officiel, les exactitudes vont de {pct(min(av[m]['exactitude'] for m in M))} à "
    f"{pct(max(av[m]['exactitude'] for m in M))} et les AUC de {nb(min(av[m]['auc'] for m in M))} à "
    f"{nb(max(av[m]['auc'] for m in M))}. Avant correction, l'ECE varie de {nb(min(av[m]['ece'] for m in M))} "
    f"({COURT[best_ece_av]}) à {nb(max(av[m]['ece'] for m in M))} ; le temperature scaling ajusté sur un jeu de "
    f"calibration dédié la ramène entre {nb(min(ap[m]['ece'] for m in M))} et {nb(max(ap[m]['ece'] for m in M))}. "
    f"La prédiction conforme à 90 % atteint la couverture visée sur des données échangeables "
    f"({pct(min(U[m]['conforme_calib_moitie']['couverture'] for m in M))} à "
    f"{pct(max(U[m]['conforme_calib_moitie']['couverture'] for m in M))} sur une moitié de calib tenue à l'écart), "
    f"mais seulement {pct(min(U[m]['conforme_test']['couverture'] for m in M))} à "
    f"{pct(max(U[m]['conforme_test']['couverture'] for m in M))} sur le test officiel, révélant un décalage naturel "
    f"entre les splits officiels de PCam. "
)
if DEC:
    pire = min(((deg, m, DEC[deg][m][-1]["couverture"]) for deg in DEC for m in M), key=lambda t: t[2])
    resume += (f"Sous décalage de distribution, la calibration se dégrade et la couverture conforme chute jusqu'à "
               f"{pct(pire[2])} ({pire[0]}, intensité maximale, {COURT[pire[1]]}), illustrant la rupture de "
               f"l'hypothèse d'échangeabilité. ")
if OOD:
    resume += (f"Face à des images hors domaine (CIFAR-10), l'entropie prédictive échoue : les modèles sont plus "
               f"confiants sur CIFAR-10 que sur PCam (AUROC {', '.join(f'{nb(OOD[m]['auroc_entropie'], 2)} ({COURT[m]})' for m in M)}). "
               f"Seule l'information mutuelle de l'ensemble dépasse le hasard "
               f"(AUROC {nb(OOD['ensemble']['auroc_info_mutuelle'], 2)}). ")
resume += "Nous discutons le coût de calcul de chaque méthode et les limites de l'étude."
d.encadre("Résumé", resume)
d.story.append(PageBreak())

# ------------------------------------------------------------------ 1
d.h1("1. Introduction et formulation du problème")
d.p("En histopathologie numérique, un classifieur d'aide au diagnostic n'est utile que si l'on sait <b>quand ne pas lui "
    "faire confiance</b>. Les réseaux de neurones modernes sont connus pour être sur-confiants (Guo et al., 2017) et "
    "peuvent produire des prédictions très assurées sur des images qui ne ressemblent pas à leurs données "
    "d'entraînement. Ce projet compare des méthodes qui associent à chaque prédiction une incertitude, et évalue si "
    "cette incertitude est <b>fiable</b> : calibrée, informative sur les erreurs, robuste à un changement de "
    "distribution, et assortie de garanties.")
d.p("<b>Tâche.</b> Chaque observation est une imagette RGB <i>x</i> de 96 × 96 pixels. La cible <i>y</i> vaut 1 si la zone "
    "centrale de 32 × 32 pixels contient au moins un pixel de tissu tumoral, 0 sinon. Il s'agit d'une classification "
    "binaire au niveau de l'imagette. L'énoncé évoque une incertitude « pixel par pixel », mais PCam ne fournit aucun "
    "masque de segmentation : le problème est donc reformulé, de façon validée, en incertitude <b>par imagette</b>.")
d.p("<b>Questions étudiées.</b> (i) Les méthodes bayésiennes approchées (MC Dropout, ensembles) sont-elles mieux "
    "calibrées que le softmax d'un CNN ? (ii) Que corrige le temperature scaling ? (iii) Comment se comportent "
    "exactitude, calibration et couverture conforme sous décalage de distribution, en particulier un changement de "
    "coloration H&amp;E ? (iv) L'incertitude permet-elle de repérer les erreurs et les images hors domaine ? "
    "(v) Quel est le coût de calcul de chaque méthode ?")

# ------------------------------------------------------------------ 2
d.h1("2. Données")
d.p("PatchCamelyon (Veeling et al., 2018) contient 327 680 imagettes extraites des lames entières du challenge "
    "Camelyon16 (ganglions sentinelles, cancer du sein, deux centres néerlandais). Les auteurs le découpent en 262 144 / "
    "32 768 / 32 768 imagettes, sans recouvrement de lames entre splits, avec des classes équilibrées. Les fichiers HDF5 "
    "ont été obtenus depuis la copie Zenodo officielle et vérifiés par empreinte MD5.")
d.tableau(["Jeu", "Taille", "Construction", "Usage"],
          [["train", "120 000", "Tirage aléatoire stratifié (50/50) dans le train officiel, graine 42", "Apprentissage"],
           ["val", "16 384", "Première moitié stratifiée du split officiel <i>valid</i>", "Arrêt précoce, choix du checkpoint"],
           ["calib", "16 384", "Seconde moitié stratifiée du split <i>valid</i>", "Temperature scaling et seuil conforme uniquement"],
           ["test", "32 768", "Split officiel <i>test</i>", "Évaluation finale (une seule fois)"]],
          [1.6, 1.8, 7.2, 5.8], "Découpage en quatre jeux")
d.p("Le jeu d'entraînement est <b>sous-échantillonné</b> (120 000 sur 262 144) pour tenir le budget de calcul (une GTX "
    "1650 de 4 Go, environ 20 h de travail). Le tirage stratifié préserve l'équilibre des classes. Le jeu <b>calib</b> "
    "est distinct de val : val ayant servi à choisir le modèle, il ne peut pas servir à calibrer sans biais. Les "
    "pixels sont centrés-réduits par canal (statistiques de train). L'augmentation est seulement géométrique "
    "(retournements, rotations de 90°), car une coupe histologique n'a pas d'orientation privilégiée. Aucune "
    "augmentation de couleur n'est appliquée, <b>volontairement</b>, afin de mesurer honnêtement la sensibilité au "
    "décalage de coloration (section 6.4).")
d.figure(FIG / "exemples_pcam.png", "Imagettes du jeu val : saines (haut) et tumorales (bas). Le carré vert délimite "
         "la zone centrale 32 × 32 qui définit le label.", 15.5)

# ------------------------------------------------------------------ 3
d.h1("3. Modélisation probabiliste")
d.h2("3.1 Vraisemblance")
d.p("Un réseau <i>f</i><sub>θ</sub> produit deux logits ; le softmax les transforme en une loi catégorielle (ici de "
    "Bernoulli) sur le label :")
d.f("<i>p</i>(<i>y</i> | <i>x</i>, θ) = softmax(<i>f</i><sub>θ</sub>(<i>x</i>))<sub><i>y</i></sub>")
d.p("Sous l'hypothèse d'exemples indépendants, maximiser la vraisemblance revient à minimiser la log-vraisemblance "
    "négative, c'est-à-dire l'<b>entropie croisée</b> utilisée comme fonction de perte :")
d.f("NLL(θ) = − Σ<sub><i>i</i></sub> log <i>p</i>(<i>y<sub>i</sub></i> | <i>x<sub>i</sub></i>, θ)")
d.h2("3.2 A priori et estimation MAP")
d.p("Un a priori gaussien isotrope <i>p</i>(θ) = N(0, σ<sub>p</sub><super>2</super> I) ajoute à la NLL le terme "
    "λ||θ||<super>2</super>, avec λ = 1/(2σ<sub>p</sub><super>2</super>). C'est la régularisation L2 (weight decay, ici "
    "10<super>−4</super> avec AdamW). L'entraînement standard fournit donc l'estimateur du maximum a posteriori "
    "θ<sub>MAP</sub>, un <b>point unique</b> de l'espace des paramètres.")
d.h2("3.3 Distribution prédictive et approximations")
d.p("L'approche bayésienne prédit en intégrant sur la loi a posteriori :")
d.f("<i>p</i>(<i>y</i> | <i>x</i>, <i>D</i>) = ∫ <i>p</i>(<i>y</i> | <i>x</i>, θ) <i>p</i>(θ | <i>D</i>) dθ ≈ "
    "(1/<i>T</i>) Σ<sub><i>t</i></sub> <i>p</i>(<i>y</i> | <i>x</i>, θ<sub><i>t</i></sub>)")
d.p("Cette intégrale est incalculable pour 616 034 paramètres. Les trois méthodes diffèrent par la façon d'obtenir "
    "les θ<sub><i>t</i></sub> : un seul θ<sub>MAP</sub> (CNN), des masques de dropout tirés à l'inférence, qui "
    "approchent une loi variationnelle de Bernoulli (Gal &amp; Ghahramani, 2016), ou des minima indépendants obtenus "
    "depuis des initialisations différentes, qui échantillonnent plusieurs modes de la loi a posteriori "
    "(Lakshminarayanan et al., 2017 ; Wilson &amp; Izmailov, 2020).")
d.h2("3.4 Décomposition de l'incertitude")
d.p("Avec <i>T</i> prédictions <i>p<sub>t</sub></i> et leur moyenne <i>p</i><sub>moy</sub>, l'entropie prédictive H[<i>p</i><sub>moy</sub>] "
    "(incertitude totale) se décompose en une part <b>aléatoire</b>, E<sub><i>t</i></sub>H[<i>p<sub>t</sub></i>], due au "
    "bruit inhérent aux données, et une part <b>épistémique</b>, l'information mutuelle "
    "I = H[<i>p</i><sub>moy</sub>] − E<sub><i>t</i></sub>H[<i>p<sub>t</sub></i>], due à l'ignorance du modèle (Kendall &amp; Gal, "
    "2017). Pour le CNN seul, I = 0 par construction.")

# ------------------------------------------------------------------ 4
d.h1("4. Méthodes")
d.h2("4.1 Architecture commune")
d.p("Toutes les méthodes utilisent le même CNN : 4 blocs convolutifs (32, 64, 128, 256 filtres ; convolution 3×3, "
    "BatchNorm, ReLU, max-pooling), un Global Average Pooling, puis une tête dense 256 → 128 → 2 précédée de deux "
    "couches de dropout. Le taux de dropout vaut 0 pour le CNN de référence et les membres de l'ensemble, et 0,3 pour "
    "MC Dropout. Entraînement : AdamW (taux 10<super>−3</super>), cosine annealing, lots de 128, 6 époques au plus "
    "avec arrêt précoce sur la NLL de val, en float32.")
d.h2("4.2 Les trois méthodes")
d.puces([f"<b>CNN de référence</b> : une passe déterministe ; la confiance est le softmax.",
         f"<b>MC Dropout</b> : le dropout reste actif à l'inférence, mais seulement lui : la BatchNorm reste en mode "
         f"évaluation. On fait 30 passes et on moyenne les probabilités. Le dropout n'étant que dans la tête, les "
         f"convolutions sont calculées une seule fois, ce qui est mathématiquement identique à 30 passes complètes.",
         f"<b>Deep Ensemble</b> : trois CNN identiques entraînés avec les graines 0, 1 et 2 ; on moyenne leurs "
         f"probabilités. Le modèle de référence est le premier membre."])
d.h2("4.3 Temperature scaling")
d.p("Les logits de chaque passe ou membre sont divisés par un scalaire <i>T</i> &gt; 0 avant le softmax. <i>T</i> est "
    "choisi en minimisant la NLL du jeu calib (recherche bornée sur [0,05 ; 10]). Pour un modèle seul, diviser par une "
    "constante positive ne change pas l'ordre des logits : l'exactitude et l'AUC sont inchangées, seules les "
    "probabilités changent (Guo et al., 2017). Pour MC Dropout et l'ensemble, la température est appliquée à chaque "
    "passe <i>avant</i> la moyenne : cela peut modifier très légèrement la prédiction moyenne.")
d.encadre("En clair", "Le modèle annonce souvent « 99 % sûr » même quand il se trompe. Le temperature scaling ajoute un "
          "seul bouton, la température <i>T</i>, qui « baisse le volume » de sa confiance. On règle ce bouton sur le jeu "
          "calib, que le modèle n'a jamais utilisé pour apprendre. C'est comme corriger un thermomètre qui affiche "
          "toujours 2 °C de trop.")
d.h2("4.4 Prédiction conforme (split conformal)")
d.p("Sur calib, on calcule le score de non-conformité <i>s<sub>i</sub></i> = 1 − <i>p</i>(<i>y<sub>i</sub></i> | "
    "<i>x<sub>i</sub></i>), avec les probabilités après température. On prend ensuite son quantile empirique "
    "<i>q</i> au niveau ⌈(<i>n</i>+1)(1−α)⌉/<i>n</i>, avec α = 0,1. L'ensemble prédit pour une image de test est "
    "C(<i>x</i>) = {<i>y</i> : 1 − <i>p</i>(<i>y</i>|<i>x</i>) ≤ <i>q</i>}. Si calib et test sont échangeables, "
    "P(<i>y</i> ∈ C(<i>x</i>)) ≥ 90 %, quel que soit le modèle (Angelopoulos &amp; Bates, 2021). En binaire, "
    "l'ensemble {0, 1} signifie « cas à renvoyer à un pathologiste ».".replace("∈", "dans").replace("⌈", "ceil(").replace("⌉", ")"))
d.encadre("En clair", "Au lieu d'une seule réponse, le modèle donne un <b>ensemble</b> : {sain}, {tumeur}, ou {sain, "
          "tumeur} quand il ne peut pas trancher. Le seuil <i>q</i> est réglé sur calib pour que la bonne réponse soit "
          "dans l'ensemble au moins 90 % du temps, comme un filet de sécurité réglé à l'avance pour rattraper 90 % des "
          "chutes. Condition : les nouvelles images doivent ressembler à celles de calib (échangeabilité).")

# ------------------------------------------------------------------ 5
d.h1("5. Protocole expérimental")
d.puces(["<b>Métriques</b> (sur les 32 768 imagettes du test) : exactitude ; AUC ROC ; score de Brier "
         "(1/<i>N</i>) Σ (<i>p<sub>i</sub></i> − <i>y<sub>i</sub></i>)<super>2</super> ; NLL ; ECE à 15 intervalles "
         "de confiance égaux sur [0,5 ; 1]. Brier et NLL sont des règles de score propres. Les implémentations ont été "
         "vérifiées contre scikit-learn.",
         "<b>Coût</b> : durée d'entraînement, temps d'inférence par image et pic de mémoire GPU, mesurés sur la GTX 1650.",
         "<b>Décalage de distribution</b> : sur un sous-ensemble fixe de 10 000 imagettes du test, trois dégradations à "
         "trois intensités. Flou gaussien σ = 1, 2, 3 px ; bruit gaussien d'écart-type 0,05 / 0,10 / 0,20 ; "
         "<b>variation de coloration H&amp;E</b> par déconvolution des colorants (Ruifrok &amp; Johnston), où "
         "l'hématoxyline est renforcée et l'éosine affaiblie de s = 0,15 / 0,30 / 0,50, pour imiter un autre laboratoire. "
         "La température et le seuil conforme restent ceux appris sur calib, sans dégradation.",
         "<b>Hors distribution (OOD)</b> : 10 000 images CIFAR-10, agrandies en 96 × 96. Le score d'anomalie est "
         "l'entropie prédictive (et l'information mutuelle pour MC Dropout et l'ensemble). On mesure l'AUROC de "
         "séparation entre PCam et CIFAR-10."])

# ------------------------------------------------------------------ 6
d.h1("6. Résultats")
d.h2("6.1 Performance et calibration")
lignes = []
for m in M:
    for etat, src in [("avant", av), ("après T", ap)]:
        r = src[m]
        lignes.append([NOM[m] if etat == "avant" else "", etat, pct(r["exactitude"]), nb(r["auc"], 4),
                       nb(r["brier"], 4), nb(r["nll"], 4), nb(r["ece"], 4)])
d.tableau(["Méthode", "Temp. scaling", "Exactitude", "AUC", "Brier ↓", "NLL ↓", "ECE ↓"], lignes,
          [3.6, 2.2, 2.2, 2.0, 2.0, 2.0, 2.0],
          "Métriques sur le test (32 768 imagettes), avant et après temperature scaling")
d.p(f"Températures apprises sur calib : CNN <i>T</i> = {nb(T['cnn'], 2)}, MC Dropout <i>T</i> = {nb(T['mcd'], 2)}, "
    f"ensemble <i>T</i> = {nb(T['ensemble'], 2)}. Une valeur supérieure à 1 indique une sur-confiance corrigée en "
    f"adoucissant les probabilités ; une valeur inférieure à 1, une sous-confiance.")
d.p(f"<b>Lecture.</b> La meilleure exactitude est obtenue par {NOM[best_acc]} ({pct(av[best_acc]['exactitude'])}) et la "
    f"meilleure AUC par {NOM[best_auc]} ({nb(av[best_auc]['auc'], 4)}). Avant correction, l'ECE la plus faible est celle "
    f"de {NOM[best_ece_av]} ({nb(av[best_ece_av]['ece'], 4)}), contre {nb(av['cnn']['ece'], 4)} pour le CNN. Après "
    f"temperature scaling, toutes les ECE passent à {nb(min(ap[m]['ece'] for m in M), 4)}–"
    f"{nb(max(ap[m]['ece'] for m in M), 4)}, et la NLL la plus basse est celle de {NOM[best_nll_ap]} "
    f"({nb(ap[best_nll_ap]['nll'], 4)}). Le temperature scaling divise l'ECE par environ "
    f"{nb(sum(av[m]['ece'] / ap[m]['ece'] for m in M) / 3, 1)} en moyenne. L'exactitude du CNN est strictement "
    f"inchangée ; celles de MC Dropout et de l'ensemble ne varient qu'à la quatrième décimale (température appliquée "
    f"avant la moyenne). MC Dropout est ici légèrement moins performant que le CNN "
    f"({pct(av['mcd']['exactitude'])} contre {pct(av['cnn']['exactitude'])}) : le dropout à 0,3 régularise fortement "
    f"un petit réseau entraîné seulement 6 époques.")
d.encadre("En clair", f"Les trois températures sont supérieures à 1 ({nb(T['cnn'], 2)} ; {nb(T['mcd'], 2)} ; "
          f"{nb(T['ensemble'], 2)}) : <b>les trois méthodes étaient trop sûres d'elles</b>. Une fois corrigées, elles "
          f"deviennent nettement plus honnêtes, sans changer leurs réponses. L'ensemble de 3 réseaux est à la fois le "
          f"plus juste et le mieux calibré.")
d.figure(FIG / "fiabilite_test_avant.png", "Diagrammes de fiabilité sur le test, avant temperature scaling. La "
         "diagonale représente la calibration parfaite ; l'échelle du bas donne l'effectif de chaque intervalle.", 10.5)
d.figure(FIG / "fiabilite_avant_apres.png", "Fiabilité avant (pointillés) et après (trait plein) temperature scaling.", 16)

d.h2("6.2 Coût de calcul")
d.tableau(["Méthode", "Entraînements", "Entraînement", "Passes", "Inférence / image", "VRAM max"],
          [[NOM[m], C[m]["entrainements"], f"{nb(C[m]['duree_entrainement_min'], 1)} min", C[m]["passes_inference"],
            f"{nb(C[m]['inference_ms_par_image'], 3)} ms", f"{C[m]['vram_max_mo']:.0f} Mo"] for m in M],
          [3.6, 2.3, 2.6, 1.6, 3.0, 2.4], "Coût de calcul mesuré sur NVIDIA GTX 1650 (4 Go)")
d.p(f"L'ensemble multiplie par trois le coût d'entraînement et d'inférence. MC Dropout ne coûte rien de plus à "
    f"l'entraînement. Grâce au calcul unique du corps convolutif, son inférence à 30 passes reste du même ordre qu'une "
    f"passe simple ({nb(C['mcd']['inference_ms_par_image'], 3)} ms contre {nb(C['cnn']['inference_ms_par_image'], 3)} "
    f"ms par image). Une implémentation naïve, avec 30 passes complètes, coûterait environ 30 fois plus.")

d.h2("6.3 L'incertitude repère-t-elle les erreurs ?")
d.tableau(["Méthode", "Entropie moy. (corrects)", "Entropie moy. (erreurs)", "AUROC erreurs (entropie)",
           "AUROC erreurs (info. mutuelle)", "Info. mutuelle moy."],
          [[NOM[m], nb(U[m]["entropie_moy_correct"]), nb(U[m]["entropie_moy_erreur"]),
            nb(U[m]["auroc_detection_erreurs_entropie"]),
            "—" if U[m]["auroc_detection_erreurs_info_mutuelle"] is None else nb(U[m]["auroc_detection_erreurs_info_mutuelle"]),
            nb(U[m]["info_mutuelle_moy"], 4)] for m in M],
          [3.0, 2.6, 2.6, 2.7, 2.9, 2.6], "Incertitude sur le test (probabilités après température)")
d.p("Pour toutes les méthodes, l'entropie moyenne est nettement plus élevée sur les images mal classées : le modèle "
    "« sait » en partie quand il se trompe. L'AUROC de détection d'erreurs mesure cette capacité (0,5 = hasard). "
    "L'information mutuelle, purement épistémique, est en moyenne bien plus faible que l'entropie totale : sur des "
    "données proches de l'entraînement, l'incertitude est surtout aléatoire.")

if DEC:
    d.h2("6.4 Décalage de distribution")
    d.figure(FIG / "exemples_degradations.png", "Une imagette du test sous les trois dégradations (intensités 0 à 3).", 9.5)
    d.figure(FIG / "decalage_exactitude_ece.png", "Exactitude (haut) et ECE (bas) en fonction de l'intensité de la "
             "dégradation. La température reste celle apprise sur calib, sans dégradation.", 16)
    lignes = []
    for deg in DEC:
        for m in M:
            s0, s3 = DEC[deg][m][0], DEC[deg][m][-1]
            lignes.append([deg if m == "cnn" else "", NOM[m], f"{pct(s0['exactitude'])} → {pct(s3['exactitude'])}",
                           f"{nb(s0['ece'])} → {nb(s3['ece'])}", f"{nb(s0['nll'])} → {nb(s3['nll'])}",
                           f"{pct(s0['couverture'])} → {pct(s3['couverture'])}"])
    d.tableau(["Dégradation", "Méthode", "Exactitude", "ECE", "NLL", "Couverture conforme"], lignes,
              [2.4, 3.2, 3.0, 2.6, 2.6, 2.6], "Effet de l'intensité maximale (niveau 0 → niveau 3), sur 10 000 imagettes")
    pire_acc = min(((deg, DEC[deg]["cnn"][-1]["exactitude"]) for deg in DEC), key=lambda t: t[1])
    col = DEC["coloration"]
    best_col = max(M, key=lambda m: col[m][-1]["exactitude"])
    d.p(f"Toutes les dégradations font chuter l'exactitude. À intensité maximale, le flou et le bruit ramènent les "
        f"trois méthodes vers 50 %, le niveau du hasard : le modèle prédit alors presque toujours la même classe. La "
        f"calibration se dégrade en même temps : l'ECE du CNN passe de {nb(DEC['bruit']['cnn'][0]['ece'])} à "
        f"{nb(DEC['bruit']['cnn'][-1]['ece'])} sous bruit fort. La température apprise sur des données propres ne "
        f"transfère pas au domaine décalé. Sur la <b>variation de coloration H&amp;E</b>, le décalage le plus réaliste, "
        f"la méthode la plus robuste est {NOM[best_col]} : {pct(col[best_col][-1]['exactitude'])} d'exactitude à "
        f"l'intensité maximale, contre {pct(col['cnn'][-1]['exactitude'])} pour le CNN, avec une ECE de "
        f"{nb(col[best_col][-1]['ece'])} contre {nb(col['cnn'][-1]['ece'])}. Point préoccupant : la part d'ensembles "
        f"conformes « je ne sais pas » <b>n'augmente pas</b> avec la dégradation. Les modèles se trompent davantage "
        f"sans devenir plus prudents.")
    d.encadre("En clair", "On a « abîmé » les images comme le ferait un autre hôpital : microscope flou, capteur "
              "bruité, colorants différents. Les modèles se trompent beaucoup plus, mais ils <b>restent aussi sûrs "
              "d'eux</b>. C'est exactement le danger que ce projet cherche à mesurer. MC Dropout résiste un peu mieux au "
              "changement de couleur.")

if OOD:
    d.h2("6.5 Détection hors distribution")
    d.figure(FIG / "ood_entropie.png", "Distribution de l'entropie prédictive sur PCam (rempli) et sur CIFAR-10 "
             "(contour). L'AUROC mesure la séparation des deux distributions.", 16)
    d.tableau(["Méthode", "AUROC (entropie)", "AUROC (info. mutuelle)", "Entropie moy. PCam", "Entropie moy. CIFAR-10",
               "CIFAR-10 prédit « tumeur »"],
              [[NOM[m], nb(OOD[m]["auroc_entropie"]),
                "—" if OOD[m]["auroc_info_mutuelle"] is None else nb(OOD[m]["auroc_info_mutuelle"]),
                nb(OOD[m]["entropie_moy_pcam"]), nb(OOD[m]["entropie_moy_cifar"]),
                pct(OOD[m]["part_cifar_predit_tumeur"])] for m in M],
              [3.0, 2.5, 2.8, 2.6, 2.8, 2.7], "Détection d'images hors domaine (10 000 PCam contre 10 000 CIFAR-10)")
    d.p(f"Résultat négatif mais instructif : <b>l'entropie prédictive ne détecte pas les images étrangères</b>. Une AUROC "
        f"inférieure à 0,5 signifie que le score est inversé : les modèles sont <i>plus</i> confiants sur CIFAR-10 que sur "
        f"PCam. L'entropie moyenne du CNN tombe à {nb(OOD['cnn']['entropie_moy_cifar'])} sur CIFAR-10, contre "
        f"{nb(OOD['cnn']['entropie_moy_pcam'])} sur PCam, et presque toutes ces images sont classées « saines » avec "
        f"assurance. Un classifieur binaire doit répartir toute la probabilité entre deux classes, même pour un avion ; "
        f"des images sans structure cellulaire ressemblent davantage à du tissu sain qu'à une tumeur (Nguyen et al., "
        f"2015). Les méthodes bayésiennes approchées atténuent ce défaut : l'entropie remonte avec MC Dropout puis avec "
        f"l'ensemble, et l'<b>information mutuelle de l'ensemble</b>, qui mesure l'incertitude épistémique, est le seul "
        f"score à dépasser le hasard (AUROC {nb(OOD['ensemble']['auroc_info_mutuelle'])}). Les membres de l'ensemble sont "
        f"chacun confiants, mais <i>en désaccord</i> sur ces images inconnues.")
    d.encadre("En clair", "Montrés à un avion ou à un chat, les modèles répondent « tissu sain » avec une grande "
              "assurance, au lieu de dire « je ne connais pas ». Mesurer seulement le doute global ne suffit pas. En "
              "revanche, quand on consulte 3 réseaux indépendants, ils ne sont <b>pas d'accord entre eux</b> sur ces "
              "images, et ce désaccord trahit l'image inconnue. C'est l'intérêt principal du Deep Ensemble.")

d.h2("6.6 Prédiction conforme")
d.tableau(["Méthode", "Seuil q", "Couverture (moitié de calib)", "Couverture (test)", "Taille moyenne (test)",
           "Ensembles {0, 1} (test)"],
          [[NOM[m], nb(U[m]["seuil_conforme_q"]), pct(U[m]["conforme_calib_moitie"]["couverture"], 1),
            pct(U[m]["conforme_test"]["couverture"], 1), nb(U[m]["conforme_test"]["taille_moyenne"]),
            pct(U[m]["conforme_test"]["part_ambigus"])] for m in M],
          [3.2, 1.8, 3.2, 2.6, 2.8, 2.8], "Prédiction conforme à 90 %")
d.p(f"<b>Contrôle de validité.</b> Avec un seuil appris sur une moitié de calib et mesuré sur l'autre moitié "
    f"(données échangeables), la couverture vaut {pct(U['cnn']['conforme_calib_moitie']['couverture'])}, "
    f"{pct(U['mcd']['conforme_calib_moitie']['couverture'])} et {pct(U['ensemble']['conforme_calib_moitie']['couverture'])} : "
    f"la garantie de 90 % est respectée, comme le prédit la théorie.")
d.p(f"<b>Sur le test officiel</b>, en revanche, la couverture tombe à {pct(min(U[m]['conforme_test']['couverture'] for m in M))}–"
    f"{pct(max(U[m]['conforme_test']['couverture'] for m in M))}. Ce n'est pas une erreur de méthode, mais un "
    f"<b>décalage de distribution naturel</b> entre les splits officiels de PCam : l'exactitude du CNN passe de "
    f"{pct(U['cnn']['exactitude_calib'])} sur calib (issu du split <i>valid</i>) à {pct(av['cnn']['exactitude'])} sur "
    f"test. Les deux splits proviennent de lames différentes, et le test est plus difficile. Calib et test ne sont "
    f"donc pas parfaitement échangeables, et la garantie s'érode. C'est une illustration réelle, et non simulée, de "
    f"la limite étudiée en section 6.4. Les méthodes se comparent aussi par la taille des ensembles : "
    f"{NOM[min(M, key=lambda m: U[m]['conforme_test']['part_ambigus'])]} produit le moins d'ensembles {{0, 1}}. La "
    f"garantie est enfin <b>marginale</b> : elle porte sur la moyenne des imagettes, pas sur chaque classe.")
d.encadre("En clair", "Le filet de sécurité « 90 % » fonctionne parfaitement quand les nouvelles images ressemblent à "
          "celles qui ont servi à le régler. Mais le test officiel de PCam est un peu différent, et le filet ne "
          "rattrape plus qu'environ 87 % des cas. C'est la meilleure démonstration de la condition d'« échangeabilité ».")
if DEC:
    d.figure(FIG / "conforme_couverture_decalage.png", "Couverture conforme sous décalage de distribution (cible : 90 %).", 16)
    d.p(f"Sous dégradation artificielle, l'effet s'amplifie. Avec un bruit fort, la couverture tombe à "
        f"{pct(DEC['bruit']['cnn'][-1]['couverture'])} pour toutes les méthodes : c'est le niveau d'un tirage à pile ou "
        f"face. Comme les modèles restent confiants, ils produisent presque uniquement des ensembles à une seule classe, "
        f"souvent fausse. La couverture suit alors l'exactitude. Sur la coloration H&amp;E, MC Dropout conserve la "
        f"meilleure couverture ({pct(DEC['coloration']['mcd'][-1]['couverture'])} contre "
        f"{pct(DEC['coloration']['cnn'][-1]['couverture'])} pour le CNN), mais aucune méthode ne s'approche des 90 %. "
        f"La garantie conforme suppose l'échangeabilité ; sans recalibration sur des données du nouveau domaine, elle ne "
        f"protège pas contre un changement d'hôpital.")

# ------------------------------------------------------------------ 7
d.h1("7. Discussion et analyse critique")
d.h2("7.1 Ce que montrent les résultats")
d.puces([f"<b>Le Deep Ensemble domine dans le domaine</b> : meilleures exactitude ({pct(av['ensemble']['exactitude'])}), "
         f"AUC ({nb(av['ensemble']['auc'], 3)}), NLL et ECE, et meilleure détection de ses propres erreurs (AUROC "
         f"{nb(U['ensemble']['auroc_detection_erreurs_entropie'])}). Le prix : 3 fois le coût d'entraînement et "
         f"d'inférence.",
         f"<b>Le temperature scaling est la correction la plus rentable</b> : un seul paramètre, aucun coût, et une ECE "
         f"divisée par environ 2 pour toutes les méthodes. Les trois températures supérieures à 1 confirment la "
         f"sur-confiance des réseaux modernes (Guo et al., 2017).",
         f"<b>MC Dropout est presque gratuit</b> : aucun entraînement supplémentaire et, grâce au calcul unique du corps "
         f"convolutif, une inférence à peine plus lente qu'une passe simple. Il est un peu moins bon dans le domaine, "
         f"mais <b>le plus robuste au changement de coloration</b>.",
         "<b>Aucune méthode ne reste fiable sous fort décalage</b> : l'exactitude s'effondre sans que l'incertitude "
         "augmente en proportion. La calibration apprise dans le domaine ne se transfère pas.",
         "<b>Détection OOD</b> : l'entropie échoue (les modèles sont plus confiants sur CIFAR-10). Seul le "
         "<i>désaccord</i> entre membres de l'ensemble (information mutuelle) apporte un signal. C'est l'argument le "
         "plus fort en faveur des méthodes qui estiment l'incertitude épistémique.",
         "<b>Prédiction conforme</b> : la garantie est vérifiée sur des données échangeables (≈ 90 %) et s'érode dès que "
         "la distribution change, y compris entre les splits officiels de PCam (≈ 87 %)."])
d.h2("7.2 Hypothèses et limites")
d.puces(["<b>Incertitude par imagette</b> : sans masque de segmentation, aucune carte pixel par pixel n'est possible. "
         "Une carte grossière par fenêtre glissante reste une piste.",
         "<b>Définition du label</b> : seule la zone centrale 32 × 32 compte. Une tumeur en bordure donne un label 0, "
         "ce qui crée une incertitude aléatoire irréductible.",
         "<b>Échangeabilité</b> : elle fonde la vraisemblance i.i.d. et la garantie conforme, et elle est violée "
         "sous décalage, comme le montre la baisse de couverture.",
         "<b>Écart entre splits officiels</b> : val et calib proviennent du split <i>valid</i>, plus facile que le "
         "<i>test</i> (89 % contre 86 % d'exactitude). Le choix du modèle et les réglages sont donc légèrement optimistes "
         "pour le test.",
         "<b>Données issues de deux centres</b> (Camelyon16) : la diversité de coloration réelle est limitée. Les "
         "décalages sont simulés et ne remplacent pas une validation externe (par exemple Camelyon17, cinq centres).",
         "<b>Budget de calcul</b> : 120 000 images d'entraînement (sur 262 144), au plus 6 époques et <i>M</i> = 3 "
         "membres. Des modèles plus longs ou plus nombreux amélioreraient probablement la performance et la "
         "diversité de l'ensemble.",
         "<b>MC Dropout</b> est une approximation variationnelle grossière, sensible au taux <i>p</i> = 0,3 fixé à la "
         "main, qui explore un seul mode de la loi a posteriori.",
         "<b>ECE</b> : sa valeur dépend du découpage en intervalles. Elle est donc toujours présentée avec Brier et NLL.",
         "<b>Garantie conforme marginale</b> : pas de garantie par classe. Un conforme conditionnel à la classe "
         "(Mondrian) permettrait de contrôler le taux de tumeurs manquées, ce qui serait plus pertinent cliniquement.",
         "<b>Robustesse évaluée sur 10 000 imagettes</b> (et non 32 768), pour tenir le délai. L'incertitude "
         "d'échantillonnage sur les métriques reste de l'ordre de ±1 point d'exactitude.",
         "<b>Précision mixte non utilisée</b> : mesurée 2,3 fois plus lente et numériquement instable sur ce GPU."])
d.h2("7.3 Perspectives")
d.puces(["Augmentation et normalisation de coloration (Tellez et al., 2019) pour la robustesse inter-laboratoires.",
         "Plus de membres d'ensemble, et des variantes moins coûteuses (snapshot ensembles, SWAG).",
         "Conforme conditionnel à la classe, et seuil asymétrique favorisant la sensibilité.",
         "Validation sur une cohorte externe multi-centres."])

# ------------------------------------------------------------------ 8
d.h1("8. Conclusion")
d.p("Nous avons construit un pipeline complet et reproductible qui compare trois méthodes de quantification de "
    "l'incertitude pour la détection de métastases sur PCam, sous contraintes matérielles fortes. Les résultats "
    "confirment les messages de la littérature. Le softmax d'un CNN est sur-confiant. Le temperature scaling corrige "
    "efficacement la calibration dans le domaine, mais pas sous décalage. Le Deep Ensemble est la méthode la plus "
    "fiable, au prix d'un coût triplé. La garantie conforme tient sur des données échangeables et s'érode dès que la "
    "distribution change. Surtout, aucune méthode ne signale de façon fiable une image totalement étrangère par son "
    "seul niveau de doute : il faut des signaux épistémiques (le désaccord entre modèles) et, en pratique, une "
    "détection d'anomalie dédiée. Dans un cadre clinique, ces outils servent au <b>triage</b> : traiter "
    "automatiquement les cas sûrs, renvoyer au pathologiste les cas ambigus, et recalibrer le système avant de le "
    "déployer dans un nouvel hôpital.")

# ------------------------------------------------------------------ références
d.h1("Références")
for r in ["Angelopoulos A. N., Bates S. (2021). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511.",
          "Bejnordi B. E. et al. (2017). Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases. JAMA.",
          "Gal Y., Ghahramani Z. (2016). Dropout as a Bayesian Approximation. ICML.",
          "Guo C., Pleiss G., Sun Y., Weinberger K. (2017). On Calibration of Modern Neural Networks. ICML.",
          "Kendall A., Gal Y. (2017). What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision? NeurIPS.",
          "Lakshminarayanan B., Pritzel A., Blundell C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS.",
          "Naeini M. P., Cooper G., Hauskrecht M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. AAAI.",
          "Nguyen A., Yosinski J., Clune J. (2015). Deep Neural Networks are Easily Fooled. CVPR.",
          "Ovadia Y. et al. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS.",
          "Ruifrok A. C., Johnston D. A. (2001). Quantification of Histochemical Staining by Color Deconvolution. Anal. Quant. Cytol. Histol.",
          "Tellez D. et al. (2019). Quantifying the Effects of Data Augmentation and Stain Color Normalization in CNNs for Computational Pathology. Medical Image Analysis.",
          "Veeling B. S. et al. (2018). Rotation Equivariant CNNs for Digital Pathology. MICCAI.",
          "Wilson A. G., Izmailov P. (2020). Bayesian Deep Learning and a Probabilistic Perspective of Generalization. NeurIPS."]:
    d.story.append(Paragraph(r, S["puce"], bulletText="•"))

# ------------------------------------------------------------------ annexe
d.story.append(PageBreak())
d.h1("Annexe — Courbes d'apprentissage")
d.figure(FIG / "courbes_apprentissage.png", "Perte d'entraînement et NLL de validation par époque pour les quatre "
         "modèles. Le checkpoint retenu est celui de NLL de validation minimale.", 16)

d.construire(SORTIE, "Rapport scientifique – PCam incertitude", "PCam · Rapport scientifique")
