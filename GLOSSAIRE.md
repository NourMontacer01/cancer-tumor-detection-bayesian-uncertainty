# Glossaire du projet : tous les mots techniques, expliqués simplement

> Un mot vous bloque dans un fichier ? Il est expliqué ici, en deux ou trois phrases, souvent avec une image du quotidien.
> Les mots sont regroupés par thème, dans l'ordre où on les rencontre dans le projet.

---

## 1. Le problème et les données

| Mot | Explication |
|---|---|
| **Imagette (patch)** | Petite photo de 96 × 96 pixels, en couleur, découpée dans une grande lame de microscope. |
| **PCam (PatchCamelyon)** | Collection publique de 327 680 imagettes de ganglions lymphatiques, avec la bonne réponse pour chacune. |
| **Label** | La bonne réponse d'une imagette : **0** = tissu sain, **1** = du cancer (métastase) dans le **carré central 32 × 32**. |
| **Métastase** | Cellules cancéreuses qui ont migré d'une tumeur (ici, du sein) vers un ganglion. |
| **Split** | Une « part » du jeu de données. PCam est livré en 3 parts : train, valid et test. |
| **train / val / calib / test** | Nos 4 piles. **train** = les exercices pour apprendre ; **val** = les devoirs pour choisir la meilleure version du modèle ; **calib** = le test de réglage, qui sert seulement aux deux réglages d'après l'apprentissage ; **test** = l'examen final, utilisé une seule fois. |
| **Équilibré / stratifié** | Autant d'exemples sains que de tumeurs (50/50), pour que le modèle n'apprenne pas à répondre toujours la même chose. |
| **Sous-échantillonnage** | On n'utilise qu'une partie des données (120 000 imagettes d'entraînement sur 262 000) pour tenir le délai. |
| **Graine (seed)** | Le hasard d'un ordinateur est calculé à partir d'un nombre de départ, la graine. **Même graine = mêmes tirages.** En la fixant (ici 42), on obtient exactement les mêmes résultats à chaque exécution. |
| **Reproductibilité** | La possibilité, pour quelqu'un d'autre, de relancer le projet et d'obtenir les mêmes résultats. Elle compte pour 10 % de la note. |
| **HDF5 (.h5)** | Format de fichier pour d'énormes tableaux de nombres. On peut n'en lire qu'un morceau, comme un classeur géant dont on n'ouvre qu'un tiroir. |
| **.npy / .npz** | Formats de fichiers de NumPy : un tableau (.npy) ou plusieurs tableaux (.npz). Très rapides à relire. |
| **MD5 (empreinte)** | Code de 32 caractères calculé à partir de tout le contenu d'un fichier, comme une empreinte digitale. Si un seul octet change, l'empreinte change. Il sert à vérifier qu'un téléchargement est intact. |
| **uint8** | Nombre entier de 0 à 255 : la façon standard de stocker un pixel. |
| **H&E** | Les deux colorants des lames : l'**H**ématoxyline (noyaux en violet) et l'**É**osine (le reste en rose). Chaque laboratoire colore un peu différemment. |

## 2. Les outils (bibliothèques et matériel)

| Mot | Explication |
|---|---|
| **Python** | Le langage de programmation du projet. |
| **Bibliothèque** | Un ensemble de fonctions toutes faites qu'on importe au lieu de tout réécrire. |
| **PyTorch** | LA bibliothèque pour construire et entraîner des réseaux de neurones. Elle fait les calculs sur la carte graphique et calcule les gradients automatiquement. |
| **torchvision** | Complément de PyTorch pour les images : transformations (flou…) et jeux de données (CIFAR-10). |
| **NumPy** | Calculs rapides sur de grands tableaux de nombres. |
| **scikit-learn** | Bibliothèque d'apprentissage automatique « classique ». On l'utilise pour l'AUC et pour vérifier nos formules. |
| **SciPy** | Calcul scientifique. Elle sert à trouver la meilleure température. |
| **scikit-image** | Traitement d'images. Elle sert à séparer les colorants H&E. |
| **matplotlib** | Pour dessiner les graphiques. |
| **pandas** | Pour manipuler des tableaux, comme Excel en code. |
| **tqdm** | Affiche une barre de progression avec le temps restant. |
| **h5py** | Pour lire les fichiers HDF5. |
| **reportlab** | Pour fabriquer des PDF à partir de code. |
| **GPU (carte graphique)** | Puce conçue pour faire des milliers de calculs en parallèle : 10 à 50 fois plus rapide que le processeur pour entraîner un réseau. Ici, une GTX 1650. |
| **CUDA** | La technologie de NVIDIA qui permet à PyTorch d'utiliser la carte graphique. |
| **VRAM** | La mémoire de la carte graphique (4 Go ici). |
| **Environnement virtuel (venv)** | Une « boîte » Python propre au projet, où l'on installe les bonnes versions des bibliothèques sans toucher au reste de l'ordinateur. |
| **requirements.txt** | La liste exacte des bibliothèques et de leurs versions, pour recréer la même boîte. |

## 3. Le réseau de neurones

| Mot | Explication |
|---|---|
| **Réseau de neurones** | Une grosse fonction mathématique avec des centaines de milliers de **boutons réglables**. L'apprentissage consiste à régler ces boutons. |
| **Paramètres / poids** | Les boutons réglables du réseau (616 034 ici). |
| **CNN** | Réseau de neurones **convolutif**, spécialisé dans les images. |
| **Convolution / filtre** | Petit carré de 3 × 3 qui glisse sur l'image et réagit à un motif précis (un bord, une tache violette…). Ses valeurs sont apprises. |
| **BatchNorm** | Recentre les nombres qui circulent dans le réseau, pour que l'apprentissage reste stable. |
| **ReLU** | Garde les nombres positifs et remplace les négatifs par 0. C'est la « non-linéarité » qui rend le réseau puissant. |
| **MaxPool** | Réduit l'image de moitié en gardant la valeur la plus forte de chaque carré 2 × 2. |
| **Global Average Pooling** | Fait la moyenne de chaque carte de motifs : on obtient un petit résumé de l'image entière. |
| **Couche dense (Linear)** | Combine toutes les informations pour fabriquer la décision. |
| **Corps / tête** | Corps = la partie qui « voit » (les convolutions) ; tête = la partie qui « conclut » (les dernières couches). |
| **Logit** | Le score brut de sortie du réseau, avant d'en faire une probabilité. |
| **Softmax** | Transforme les scores bruts en probabilités positives qui font 100 % au total. |
| **Dropout** | Éteint au hasard une partie des neurones pendant l'apprentissage, comme une équipe qui s'entraîne avec des joueurs absents. Le réseau devient plus robuste. |
| **Mode train / eval** | Deux modes d'un réseau PyTorch. En « eval » (prédiction), le dropout est éteint et la BatchNorm est figée. |

## 4. L'apprentissage

| Mot | Explication |
|---|---|
| **Entraînement** | Le réglage automatique des boutons à partir d'exemples. |
| **Lot (batch)** | Paquet d'images traitées ensemble (128 ici). C'est plus rapide qu'une par une. |
| **Époque** | Un passage complet sur toutes les images d'entraînement (environ 3 minutes ici). |
| **Perte (loss)** | Le nombre qui mesure l'erreur du modèle. On cherche à le faire baisser. |
| **Entropie croisée** | La perte utilisée ici. Elle punit fort les erreurs commises avec assurance. |
| **Vraisemblance** | La probabilité que le modèle donnait aux vraies réponses. Plus elle est haute, mieux c'est. |
| **NLL** | *Negative Log-Likelihood*, c'est-à-dire −log de la vraisemblance. C'est exactement l'entropie croisée. **Minimiser la NLL revient à maximiser la vraisemblance.** |
| **Gradient / rétropropagation** | Le calcul automatique qui indique dans quel sens tourner chaque bouton pour réduire l'erreur. |
| **Optimiseur (AdamW)** | La recette qui tourne les boutons, d'un petit pas à chaque lot. |
| **Taux d'apprentissage (lr)** | La taille des pas. Trop grand, on dépasse le but ; trop petit, on n'avance pas. |
| **Weight decay** | Une pénalité qui empêche les boutons de prendre des valeurs énormes. |
| **A priori (prior)** | Ce qu'on suppose avant de voir les données. Le weight decay revient à supposer que les bons boutons sont proches de 0. |
| **A posteriori (posterior)** | Ce qu'on sait après avoir vu les données. |
| **MAP** | *Maximum A Posteriori* : la combinaison de boutons la plus probable, compte tenu des données et de l'a priori. C'est ce que donne un entraînement classique. |
| **Cosine annealing** | On réduit doucement la taille des pas au fil des époques : grands pas au début, petits pas à la fin. |
| **Early stopping** | On arrête l'entraînement quand le score sur val ne s'améliore plus. |
| **Surapprentissage** | Le modèle apprend les exercices par cœur au lieu de comprendre : il est bon sur train, moins bon sur val. |
| **Checkpoint (.pt)** | Sauvegarde des boutons du modèle à un instant donné. |
| **float32 / float16 (AMP)** | Précision des nombres (32 ou 16 bits). Le float16 est plus rapide sur les cartes récentes, mais il a été mesuré plus lent et instable sur notre GTX 1650. |
| **NaN** | *Not a Number* : un résultat de calcul invalide, souvent dû à un nombre trop grand. |

## 5. L'incertitude : le cœur du projet

| Mot | Explication |
|---|---|
| **Incertitude** | À quel point le modèle doute de sa réponse. |
| **Incertitude aléatoire** | Doute dû à l'image elle-même (floue, ambiguë) : même un expert hésiterait. On ne peut pas la réduire. |
| **Incertitude épistémique** | Doute dû au modèle, qui n'a jamais vu de cas semblable. Elle diminue avec plus de données. |
| **CNN de référence** | La méthode classique : une seule réponse, dont la confiance est donnée par le softmax. Souvent trop sûre d'elle. |
| **Monte Carlo Dropout** | On garde le dropout allumé au moment de prédire et on pose 30 fois la question, comme si on consultait 30 versions d'un même médecin. Si elles sont d'accord, le modèle est sûr ; si elles se contredisent, il doute. |
| **Deep Ensemble** | 3 réseaux entraînés séparément (graines différentes), qu'on consulte comme 3 médecins indépendants. Plus fiable, mais 3 fois plus cher. |
| **Passes / membres** | Les différents avis : 1 pour le CNN, 30 passes pour MC Dropout, 3 membres pour l'ensemble. On fait la moyenne pour obtenir la réponse finale. |
| **Inférence variationnelle** | Méthode qui remplace une loi de probabilité trop compliquée par une loi plus simple. C'est la justification théorique de MC Dropout. |
| **Calibration** | Un modèle bien calibré qui dit « 80 % » a raison 8 fois sur 10, comme un bulletin météo fiable. |
| **Temperature scaling** | Correction faite **après** l'apprentissage : on divise les scores bruts par un nombre T, réglé sur calib, pour rendre les pourcentages honnêtes. C'est comme corriger un thermomètre qui affiche 2 °C de trop. La réponse (sain ou tumeur) ne change jamais, seule la confiance change. |
| **Température T** | Le bouton du temperature scaling. **T > 1** : le modèle était trop sûr de lui, on adoucit. **T < 1** : il ne l'était pas assez. |
| **Prédiction conforme** | Le modèle répond par un **ensemble** : {sain}, {tumeur} ou {sain, tumeur}, ce qui veut dire « je ne sais pas, à faire vérifier par un médecin ». Il y a une garantie : la bonne réponse est dedans au moins 90 % du temps. |
| **Seuil conforme q** | Le réglage de la prédiction conforme, calculé sur calib pour couvrir 90 % des cas, comme un filet de sécurité réglé à l'avance pour rattraper 90 % des chutes. |
| **Score de non-conformité** | 1 − (probabilité donnée à la vraie réponse). Plus il est grand, plus le modèle s'est trompé. |
| **Quantile** | La valeur sous laquelle se trouve un certain pourcentage des données. Le quantile 90 % est la valeur que 90 % des cas ne dépassent pas. |
| **Couverture** | Le pourcentage d'images dont la bonne réponse est dans l'ensemble prédit. La cible est 90 %. |
| **Échangeabilité** | La condition de la garantie conforme : calib et test doivent « se ressembler ». Si les images de test sont abîmées, la garantie ne tient plus. |

## 6. Les mesures (le bulletin de notes)

| Mot | Explication |
|---|---|
| **Exactitude (accuracy)** | Sur 100 images, le nombre de bonnes réponses. |
| **AUC / ROC** | La probabilité que le modèle donne un score plus élevé à une tumeur qu'à un tissu sain. 0,5 = hasard, 1 = parfait. Elle ne dépend d'aucun seuil. |
| **Score de Brier** | La moyenne de (probabilité annoncée − vraie réponse)². Plus bas = mieux. |
| **NLL** | Comme Brier, mais elle punit beaucoup plus les erreurs commises avec assurance. Plus bas = mieux. |
| **ECE** | *Expected Calibration Error* : l'écart moyen entre la confiance annoncée et la réussite réelle, calculé sur 15 tranches. 0 = parfaitement honnête. |
| **Diagramme de fiabilité** | Le dessin de l'ECE : confiance annoncée en x, réussite réelle en y. Une courbe sur la diagonale est parfaite ; sous la diagonale, le modèle est trop sûr de lui. |
| **Règle de score propre** | Une mesure qu'on ne peut pas tromper : elle n'est à son meilleur que si le modèle annonce les vraies probabilités (Brier, NLL). |
| **Entropie prédictive** | Le doute total d'une prédiction : 0 = certitude, 0,693 = 50/50. |
| **Information mutuelle** | La part du doute qui vient du désaccord entre les avis : l'incertitude épistémique. |
| **AUROC de détection** | La même idée que l'AUC, appliquée à la question : « le doute du modèle permet-il de séparer A de B ? » (ses erreurs de ses bonnes réponses, ou les images inconnues des images connues). |
| **Coût de calcul** | Temps d'entraînement, temps de réponse par image et mémoire utilisée. Il est noté dans la grille. |

## 7. Le crash-test (robustesse)

| Mot | Explication |
|---|---|
| **Décalage de distribution (shift)** | Les images de test ne ressemblent plus tout à fait à celles d'entraînement (autre hôpital, autre microscope…). |
| **Flou gaussien** | Floute l'image, comme un microscope mal réglé. |
| **Bruit gaussien** | Ajoute de petites valeurs aléatoires à chaque pixel, comme un capteur de mauvaise qualité. |
| **Variation de coloration H&E** | Plus de violet, moins de rose : l'image imite une lame colorée dans un autre laboratoire. C'est le décalage le plus réaliste. |
| **Déconvolution des couleurs** | Séparer mathématiquement une image en « quantité de chaque colorant ». |
| **OOD (Out-Of-Distribution)** | Une image d'un domaine totalement différent. Le modèle devrait dire « je ne connais pas ». |
| **CIFAR-10** | Jeu public de photos d'avions, de voitures, de chats… Il sert d'images « inconnues ». |

## 8. Organisation du code

| Mot | Explication |
|---|---|
| **Pipeline** | La chaîne d'étapes, de la donnée brute au rapport final. |
| **Script** | Un fichier Python qu'on lance pour faire une tâche. |
| **Orchestrateur** | Le script qui lance les autres dans le bon ordre (`lancer_tout.py`). |
| **Journal (log)** | Un fichier texte où un programme note ce qu'il fait. |
| **CSV** | Un tableau en texte simple, qui s'ouvre dans Excel. |
| **JSON** | Un fichier texte structuré. `resultats.json` contient tous les chiffres du rapport. |
| **Notebook (.ipynb)** | Un document qui mélange code, résultats et texte, exécutable cellule par cellule. |
| **Règle d'or** | Notre principe : sauvegarder les réponses des modèles pour pouvoir tout réanalyser **sans réentraîner**. |
