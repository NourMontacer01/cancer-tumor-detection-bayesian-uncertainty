r"""
==============================================================================
FICHIER : src/metrics.py                       ÉTAPES DU PROJET : 5 et 6 (les notes)

EN UNE PHRASE
  Le bulletin de notes des modèles : on mesure s'ils ont raison, ET s'ils sont
  honnêtes sur leur niveau de confiance.

L'HISTOIRE
  Avoir de bonnes réponses ne suffit pas. Un modèle peut avoir 90 % de bonnes
  réponses tout en annonçant « 99 % sûr » à chaque fois : il ment sur sa confiance.
  Les mesures de ce fichier détectent les deux problèmes.

LES MESURES (et comment les lire)
  EXACTITUDE (accuracy) ... sur 100 imagettes, combien de bonnes réponses ? Plus haut = mieux.
  AUC ............ « Area Under the Curve ». Si on prend une imagette tumorale et une saine
                   au hasard, probabilité que le modèle donne un score plus élevé à la
                   tumorale. 0,5 = hasard, 1 = parfait. Avantage : ne dépend d'aucun seuil.
  BRIER .......... moyenne de (probabilité annoncée − vraie réponse)². Exemple : dire 0,9
                   pour une tumeur coûte (0,9 − 1)² = 0,01 ; dire 0,1 coûte 0,81.
                   Plus bas = mieux.
  NLL ............ moyenne de −log(probabilité donnée à la vraie réponse). Comme Brier, mais
                   punit BEAUCOUP plus les erreurs commises avec assurance. Plus bas = mieux.
  ECE ............ « Expected Calibration Error ». On range les prédictions en 15 tranches de
                   confiance (50-53 %, 53-57 %, …). Dans chaque tranche, on compare la
                   confiance moyenne annoncée au taux réel de bonnes réponses. L'ECE est
                   l'écart moyen. 0 = parfaitement honnête. Plus bas = mieux.
  DIAGRAMME DE FIABILITÉ .. le dessin de ces 15 tranches : confiance annoncée en x, réussite
                   réelle en y. Sur la diagonale = parfait ; sous la diagonale = trop sûr de soi.
  ENTROPIE ....... mesure du doute d'une prédiction : 0 = certitude totale ; 0,693 (= ln 2) =
                   50/50, doute maximal. C'est l'incertitude TOTALE.
  INFORMATION MUTUELLE .... la part du doute qui vient du désaccord entre les passes ou les
                   membres : l'incertitude ÉPISTÉMIQUE (« je n'ai jamais vu ça »). Toujours 0
                   pour le CNN seul, qui n'a qu'un seul avis.

UN PIÈGE À CONNAÎTRE POUR L'ORAL
  Un modèle qui répond toujours « 50 % » a une ECE quasi nulle (parfaitement honnête…)
  mais il est inutile. C'est pourquoi on présente TOUJOURS l'ECE avec Brier, NLL et AUC.
  Brier et NLL sont des « RÈGLES DE SCORE PROPRES » : elles sont à leur meilleur seulement
  quand le modèle annonce les vraies probabilités, donc on ne peut pas les tromper.

POUR COMPRENDRE LES OUTILS
  NUMPY ......... bibliothèque Python de calcul sur de grands tableaux de nombres.
  SCIKIT-LEARN .. bibliothèque d'apprentissage automatique « classique » ; on utilise son
                  calcul d'AUC, et on vérifie nos propres formules contre les siennes.

LANCER (auto-test) : PY src\metrics.py → compare nos formules à scikit-learn
==============================================================================
"""
import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-12   # petite valeur pour éviter log(0)


# But : transformer des logits (scores bruts) en probabilités avec le softmax.
def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)          # stabilité numérique
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# ----------------------------------------------------------------- justesse
# Exactitude : part des images dont la classe la plus probable est la bonne.
def exactitude(probas, y):
    return float((probas.argmax(1) == y).mean())


# AUC : probabilité qu'une tumeur reçoive un score plus élevé qu'un tissu sain.
def auc(probas, y):
    return float(roc_auc_score(y, probas[:, 1]))


# ----------------------------------------------------------------- probabilités
# Brier : erreur quadratique moyenne entre la probabilité « tumeur » et le vrai label.
def brier(probas, y):
    return float(np.mean((probas[:, 1] - y) ** 2))


# NLL : moyenne de −log(probabilité donnée à la vraie classe).
def nll(probas, y):
    return float(-np.mean(np.log(probas[np.arange(len(y)), y] + EPS)))


# ----------------------------------------------------------------- calibration
# But : ranger les prédictions en 15 intervalles de confiance et comparer, dans
#       chacun, la confiance moyenne à l'exactitude réelle.
def donnees_fiabilite(probas, y, nb_intervalles=15):
    confiance = probas.max(1)                      # probabilité de la classe prédite
    correct = (probas.argmax(1) == y).astype(float)
    # En binaire, la confiance est toujours entre 0,5 et 1.
    bornes = np.linspace(0.5, 1.0, nb_intervalles + 1)
    resultats = []
    for bas, haut in zip(bornes[:-1], bornes[1:]):
        dedans = (confiance > bas) & (confiance <= haut)
        if bas == 0.5:
            dedans |= confiance == 0.5
        if dedans.sum() > 0:
            resultats.append({"bas": bas, "haut": haut, "effectif": int(dedans.sum()),
                              "confiance": float(confiance[dedans].mean()),
                              "exactitude": float(correct[dedans].mean())})
    return resultats


# ECE : moyenne des écarts |exactitude − confiance|, pondérée par l'effectif.
def ece(probas, y, nb_intervalles=15):
    n = len(y)
    return float(sum(b["effectif"] / n * abs(b["exactitude"] - b["confiance"])
                     for b in donnees_fiabilite(probas, y, nb_intervalles)))


# ----------------------------------------------------------------- incertitude
# Entropie prédictive : doute total ; 0 = certitude, ln 2 ≈ 0,693 = 50/50.
def entropie(probas):
    return -np.sum(probas * np.log(probas + EPS), axis=-1)


# Information mutuelle (épistémique) : désaccord entre les passes MC ou les membres.
# probas_passes a la forme (T, N, 2) : T passes, N images.
def info_mutuelle(probas_passes):
    moyenne = probas_passes.mean(0)
    return entropie(moyenne) - entropie(probas_passes).mean(0)


# ----------------------------------------------------------------- tableau complet
# But : toutes les métriques d'une méthode sur un jeu, dans un dictionnaire.
def toutes_les_metriques(probas, y):
    return {"exactitude": exactitude(probas, y), "auc": auc(probas, y),
            "brier": brier(probas, y), "nll": nll(probas, y), "ece": ece(probas, y)}


# But : vérifier nos formules contre scikit-learn sur des données factices.
if __name__ == "__main__":
    from sklearn.metrics import brier_score_loss, log_loss

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    p1 = np.clip(0.7 * y + 0.3 * rng.random(5000), 0.01, 0.99)    # prédictions bruitées
    probas = np.stack([1 - p1, p1], axis=1)

    assert np.isclose(brier(probas, y), brier_score_loss(y, p1)), "Brier faux"
    assert np.isclose(nll(probas, y), log_loss(y, p1)), "NLL fausse"
    assert np.isclose(auc(probas, y), roc_auc_score(y, p1)), "AUC fausse"
    print("Vérification contre scikit-learn : OK")
    print({k: round(v, 4) for k, v in toutes_les_metriques(probas, y).items()})

    # Cas parfaitement calibré : prédire 50 % partout → ECE ≈ 0 (mais modèle inutile !)
    print("ECE d'un modèle qui dit toujours 50 % :",
          round(ece(np.full((5000, 2), 0.5), y), 4))
