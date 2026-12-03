# 🔬 Détecter les métastases… et savoir quand l'IA doute

### Quantification de l'incertitude pour la détection de tumeurs sur PatchCamelyon : CNN · Monte Carlo Dropout · Deep Ensembles · Calibration · Décalage de distribution · Détection hors distribution · Prédiction conforme

> **Projet du module *Probabilistic Machine Learning and Uncertainty Quantification*, MSc2 Intelligence Artificielle, ECE Paris (2026).**
> **Auteur : Nour Montacer**

---

> *« Une bonne IA médicale n'est pas celle qui a toujours raison : c'est celle qui sait quand elle peut se tromper. »*

---

## 📌 En une minute

| | |
|---|---|
| **Le problème** | Détecter automatiquement des **métastases de cancer du sein** sur des images microscopiques de ganglions lymphatiques, **et** mesurer à quel point le modèle est sûr de chaque réponse. |
| **Les données** | **PatchCamelyon (PCam)** : 327 680 imagettes couleur de 96 × 96 pixels, étiquetées « tumeur » ou « sain ». |
| **Ce que l'on compare** | Trois façons de mesurer le doute d'un réseau de neurones : **CNN classique**, **Monte Carlo Dropout** (30 passes) et **Deep Ensemble** (3 réseaux). |
| **Ce que l'on évalue** | La **calibration** (l'IA est-elle honnête sur sa confiance ?), la **robustesse** (et si les images venaient d'un autre hôpital ?), la **détection d'images inconnues**, une **garantie statistique** (prédiction conforme à 90 %) et le **coût de calcul**. |
| **Le résultat principal** | Le Deep Ensemble est le plus fiable (86,5 % d'exactitude, AUC 0,953, meilleure calibration). Une simple correction de température divise l'erreur de calibration par 2. Mais **aucune méthode ne reste fiable quand les images changent fortement**, et toutes sont *plus* confiantes sur des images totalement étrangères que sur les vraies. |
| **Matériel** | Un ordinateur portable grand public : NVIDIA GTX 1650 avec **4 Go** de mémoire graphique. |

---

## 📚 Sommaire

1. [Pourquoi ce projet ? Le contexte et l'enjeu](#1-pourquoi-ce-projet--le-contexte-et-lenjeu)
2. [Le problème, formulé précisément](#2-le-problème-formulé-précisément)
3. [Les données : PatchCamelyon](#3-les-données--patchcamelyon)
4. [La modélisation probabiliste](#4-la-modélisation-probabiliste)
5. [Le modèle : un CNN conçu pour 4 Go de mémoire](#5-le-modèle--un-cnn-conçu-pour-4-go-de-mémoire)
6. [Les trois méthodes d'incertitude](#6-les-trois-méthodes-dincertitude)
7. [Les deux corrections : temperature scaling et prédiction conforme](#7-les-deux-corrections--temperature-scaling-et-prédiction-conforme)
8. [Comment on mesure : les métriques](#8-comment-on-mesure--les-métriques)
9. [Le protocole expérimental](#9-le-protocole-expérimental)
10. [Résultats](#10-résultats)
11. [Discussion : ce qu'il faut retenir](#11-discussion--ce-quil-faut-retenir)
12. [Limites et perspectives](#12-limites-et-perspectives)
13. [Installation](#13-installation)
14. [Reproduire les résultats](#14-reproduire-les-résultats)
15. [Organisation du dépôt](#15-organisation-du-dépôt)
16. [Guide des fichiers de code](#16-guide-des-fichiers-de-code)
17. [Choix techniques et problèmes résolus](#17-choix-techniques-et-problèmes-résolus)
18. [FAQ](#18-faq)
19. [Glossaire express](#19-glossaire-express)
20. [Références](#20-références)
21. [Auteur](#21-auteur)

---

## 1. Pourquoi ce projet ? Le contexte et l'enjeu

### 1.1 Le problème médical

Lorsqu'une patiente est atteinte d'un cancer du sein, l'une des questions les plus importantes pour choisir le traitement est : **le cancer s'est-il propagé aux ganglions lymphatiques ?** Pour y répondre, on prélève le *ganglion sentinelle*, le premier ganglion qui draine la tumeur. Un **pathologiste** l'examine ensuite au microscope à la recherche de **métastases**, c'est-à-dire de cellules cancéreuses qui ont migré.

Ce travail est **long, minutieux et fatigant**. Une seule lame numérisée peut contenir des milliards de pixels, et une micro-métastase peut n'occuper qu'une infime partie de l'image. C'est précisément le type de tâche où l'intelligence artificielle peut aider : analyser très vite des milliers de zones et **signaler les zones suspectes** au médecin.

### 1.2 Le danger : une IA qui se trompe… avec assurance

Les réseaux de neurones modernes ont un défaut bien documenté : ils sont **sur-confiants**. Ils annoncent volontiers « tumeur, sûr à 99 % » même lorsqu'ils se trompent (Guo et al., 2017). En médecine, c'est dangereux : un médecin qui fait confiance à un « 99 % » n'a aucune raison de revérifier.

Le problème s'aggrave quand le modèle est utilisé **dans un autre hôpital**. Le microscope, le scanner et surtout les **colorants** y sont différents. Les images ne ressemblent plus exactement à celles de l'entraînement : c'est un **décalage de distribution**. Un modèle naïf ne s'en rend pas compte et continue d'afficher la même assurance.

### 1.3 L'objectif : une IA qui sait dire « je ne sais pas »

Ce projet ne cherche pas seulement le modèle le plus précis. Il cherche un modèle dont **le niveau de confiance est fiable** :

- quand il dit « 80 % », il doit avoir raison environ 8 fois sur 10 : il est **calibré** ;
- quand il ne sait pas, il doit **le dire**, pour que le cas soit envoyé à un humain ;
- face à une image qu'il n'a jamais vue, il devrait **douter**.

Un tel modèle permet un **triage** utile : les cas sûrs sont traités automatiquement, les cas douteux sont confiés au pathologiste. C'est aussi ce que demandent les réglementations récentes sur l'IA à haut risque (comme l'AI Act européen) : transparence, robustesse, contrôle humain.

---

## 2. Le problème, formulé précisément

- **Entrée** *x* : une imagette couleur de 96 × 96 pixels (un tableau 3 × 96 × 96).
- **Sortie** *y* : **1** si la **zone centrale de 32 × 32 pixels** contient au moins un pixel de tissu tumoral, **0** sinon.
- **Type de problème** : **classification binaire supervisée**, au niveau de l'imagette.
- **Exigence supplémentaire** : chaque prédiction doit être accompagnée d'une **mesure d'incertitude fiable**.

> **Note sur l'énoncé.** Le sujet évoquait une incertitude « pixel par pixel ». Or PCam ne fournit **qu'un label par imagette**, sans masque de segmentation : il est impossible d'entraîner ou d'évaluer un modèle pixel par pixel. Le problème a donc été reformulé, de façon justifiée, en **incertitude par imagette**, ce qui couvre toutes les exigences méthodologiques. Une carte d'incertitude grossière reste possible en faisant glisser le modèle sur une lame entière : c'est une perspective (section 12).

---

## 3. Les données : PatchCamelyon

### 3.1 Présentation

**PatchCamelyon** (Veeling et al., 2018) est un jeu de données public construit à partir des lames entières du challenge **Camelyon16** : des ganglions sentinelles de patientes atteintes d'un cancer du sein, provenant de deux centres hospitaliers néerlandais.

| Propriété | Valeur |
|---|---|
| Nombre d'imagettes | 327 680 |
| Taille | 96 × 96 pixels, couleur (RVB) |
| Classes | 0 = sain, 1 = métastase (≈ 50 / 50, équilibré) |
| Splits officiels | train 262 144 · valid 32 768 · test 32 768 |
| Règle du label | ≥ 1 pixel tumoral dans le **carré central 32 × 32** ; le pourtour sert de contexte |
| Format | HDF5 (`.h5`), téléchargé depuis la copie officielle Zenodo (record 2546921) |
| Intégrité | Chaque fichier est vérifié par son **empreinte MD5** officielle |

![Exemples d'imagettes PCam](outputs/figures/exemples_pcam.png)
*Imagettes saines (haut) et tumorales (bas). Le carré vert délimite la zone centrale qui définit le label.*

### 3.2 Pourquoi quatre jeux de données, et non trois ?

Le découpage classique est entraînement / validation / test. Nous en utilisons **quatre**, et c'est un point clé de la méthode :

| Jeu | Taille | Construction | Rôle | Analogie |
|---|---|---|---|---|
| **train** | 120 000 | Tirage aléatoire **équilibré** (60 000 + 60 000) dans le train officiel, graine 42 | Apprendre | Les exercices |
| **val** | 16 384 | 1re moitié stratifiée du split officiel *valid* | Choisir le meilleur modèle, arrêter l'entraînement | Les devoirs |
| **calib** | 16 384 | 2e moitié stratifiée du split officiel *valid* | **Uniquement** le temperature scaling et le seuil conforme | Le test de réglage |
| **test** | 32 768 | Split officiel *test* | Évaluation finale, utilisée une seule fois | L'examen |

**Pourquoi séparer val et calib ?** Val a servi à **choisir** le modèle : il l'a donc influencé, comme un devoir déjà corrigé. Pour que les réglages faits après l'entraînement soient honnêtes, il faut des données neuves. C'est aussi la condition mathématique de la garantie de la prédiction conforme : les données de calib et de test doivent être **échangeables**, c'est-à-dire statistiquement interchangeables.

### 3.3 Sous-échantillonnage et prétraitement

- **120 000 imagettes d'entraînement** sur 262 144, pour tenir le budget de calcul (environ 20 minutes par modèle). Le tirage est **aléatoire, équilibré et à graine fixe** : il est reproductible et n'introduit pas de biais de classe.
- **Normalisation** : les pixels sont centrés et réduits canal par canal, avec la moyenne et l'écart-type calculés sur train.
- **Augmentation géométrique** : retournements et rotations de 90°. Une coupe de tissu n'a ni haut ni bas, donc le label ne change pas.
- **Pas d'augmentation de couleur, volontairement** : on veut mesurer honnêtement la sensibilité du modèle à un changement de coloration (section 10.4).

---

## 4. La modélisation probabiliste

Un point souvent mal compris : **un réseau de neurones classique est déjà un modèle probabiliste**. Voici pourquoi.

### 4.1 La vraisemblance

Le réseau *f*<sub>θ</sub>, de paramètres θ, produit deux scores bruts (les **logits**). La fonction **softmax** les transforme en probabilités. Le modèle suppose donc que le label suit une **loi de Bernoulli** :

$$p(y \mid x, \theta) = \mathrm{softmax}\big(f_\theta(x)\big)_y$$

Si les exemples sont indépendants, **maximiser la vraisemblance** des données revient à **minimiser la log-vraisemblance négative (NLL)** :

$$\mathrm{NLL}(\theta) = -\sum_i \log p(y_i \mid x_i, \theta)$$

C'est **exactement** l'**entropie croisée**, la fonction de perte utilisée pour entraîner le réseau. Entraîner un CNN, c'est donc faire du **maximum de vraisemblance**.

### 4.2 L'a priori

Le cadre bayésien ajoute une **loi a priori** *p*(θ) : ce que l'on croit sur les paramètres avant de voir les données. Avec un a priori gaussien centré, *p*(θ) = 𝒩(0, σ²I), maximiser la loi a posteriori ajoute à la NLL un terme λ‖θ‖², avec λ = 1/(2σ²). C'est exactement la **régularisation L2**, le *weight decay* de l'optimiseur (ici 10⁻⁴ avec AdamW).

> **Vraisemblance = entropie croisée ; a priori = weight decay.** L'entraînement standard fournit l'estimation **MAP** (*maximum a posteriori*) : **un seul** jeu de paramètres.

### 4.3 La distribution prédictive : ce qui manque au modèle classique

L'approche bayésienne complète ne garde pas un seul θ. Elle moyenne les prédictions de **tous** les modèles plausibles, pondérés par leur probabilité a posteriori :

$$p(y \mid x, \mathcal{D}) = \int p(y \mid x, \theta)\, p(\theta \mid \mathcal{D})\, d\theta \;\approx\; \frac{1}{T}\sum_{t=1}^{T} p(y \mid x, \theta_t)$$

Cette intégrale porte sur 616 034 paramètres : elle est **incalculable** exactement. On l'approche par une moyenne sur *T* jeux de paramètres θ<sub>t</sub>. **Toute la différence entre nos trois méthodes tient à la façon d'obtenir ces θ<sub>t</sub>.**

### 4.4 Deux sortes d'incertitude

| Type | D'où vient le doute ? | Exemple | Réductible ? |
|---|---|---|---|
| **Aléatoire** | De la donnée elle-même : bruit, ambiguïté | Tumeur tout juste au bord du carré central ; image floue | Non |
| **Épistémique** | Du **modèle**, qui n'a jamais vu de cas semblable | Coloration d'un autre laboratoire ; image étrangère | Oui, avec plus de données |

Avec *T* prédictions *p*<sub>t</sub> et leur moyenne *p̄* :

$$\underbrace{H[\bar p]}_{\text{entropie totale}} \;=\; \underbrace{\mathbb{E}_t\, H[p_t]}_{\text{aléatoire}} \;+\; \underbrace{I}_{\text{épistémique (information mutuelle)}}$$

Le CNN seul n'ayant qu'un avis, son information mutuelle vaut **toujours 0** : il ne peut pas exprimer d'incertitude épistémique.

---

## 5. Le modèle : un CNN conçu pour 4 Go de mémoire

Toutes les méthodes utilisent **exactement la même architecture**, ce qui rend la comparaison équitable.

```
Imagette 3×96×96
 ├─ Bloc 1 : [Conv 3×3 → BatchNorm → ReLU] ×2 → MaxPool   →  32 × 48 × 48
 ├─ Bloc 2 : [Conv 3×3 → BatchNorm → ReLU] ×2 → MaxPool   →  64 × 24 × 24
 ├─ Bloc 3 : [Conv 3×3 → BatchNorm → ReLU] ×2 → MaxPool   → 128 × 12 × 12
 ├─ Bloc 4 :  Conv 3×3 → BatchNorm → ReLU     → MaxPool   → 256 ×  6 ×  6
 ├─ Global Average Pooling                                 → 256
 │                                   ── fin du « corps » ──
 └─ Tête : Dropout(p) → Linear(256→128) → ReLU → Dropout(p) → Linear(128→2)  → 2 logits
```

| Caractéristique | Valeur |
|---|---|
| Paramètres | **616 034** |
| Mémoire GPU à l'entraînement | ≈ 2,7 Go (lots de 128) |
| Taux de dropout | **0** pour le CNN et l'ensemble, **0,3** pour MC Dropout |
| Optimiseur | AdamW (taux d'apprentissage 10⁻³, weight decay 10⁻⁴) |
| Planification | *Cosine annealing* sur 6 époques |
| Arrêt anticipé | Sur la NLL de val (patience 3) ; on garde le meilleur checkpoint |
| Précision numérique | float32 (voir section 17) |

**Pourquoi un petit CNN « maison » ?** La carte graphique n'a que 4 Go de mémoire, et le projet devait tenir en environ 20 heures. Un ResNet-50 ou un Vision Transformer étaient exclus. Comme l'objectif est d'étudier **la qualité de l'incertitude** plutôt que de battre un record d'exactitude, un modèle moyen bien analysé est plus instructif qu'un gros modèle mal compris.

---

## 6. Les trois méthodes d'incertitude

| Méthode | Comment obtient-on plusieurs avis ? | Analogie | Coût |
|---|---|---|---|
| **CNN de référence** | Aucun : un seul jeu de poids (MAP), une seule réponse | Un médecin | 1 entraînement, 1 passe |
| **Monte Carlo Dropout** | Le dropout reste **actif à la prédiction** : 30 passes = 30 sous-réseaux différents | 30 avis d'un même médecin, un peu distrait à chaque fois | 1 entraînement, 30 passes |
| **Deep Ensemble** | **3 réseaux** entraînés séparément (graines 0, 1, 2) | 3 médecins indépendants | 3 entraînements, 3 passes |

### 6.1 CNN de référence

On entraîne le réseau normalement, puis on prédit en mode évaluation (dropout éteint). La « confiance » est le pourcentage donné par le softmax. C'est la méthode à battre. Son défaut connu est la sur-confiance.

### 6.2 Monte Carlo Dropout

Pendant l'entraînement, le *dropout* éteint au hasard 30 % des neurones de la tête à chaque lot. D'habitude, on l'éteint pour prédire. **MC Dropout le garde allumé** : chaque passage sur la même image utilise un sous-réseau différent et donne une réponse légèrement différente. On fait **30 passes** :

- la **moyenne** des 30 probabilités est la prédiction finale ;
- leur **désaccord** mesure l'incertitude épistémique.

**Justification théorique** : Gal et Ghahramani (2016) ont montré qu'entraîner avec dropout et weight decay revient à faire de l'**inférence variationnelle**. Garder le dropout à la prédiction revient à tirer des échantillons d'une approximation de la loi a posteriori.

**Deux détails d'implémentation importants :**
1. **Ne jamais remettre tout le réseau en mode entraînement.** La BatchNorm utiliserait alors les statistiques du lot en cours et fausserait les prédictions. La fonction `activer_dropout` met le réseau en mode évaluation, puis **rallume seulement les couches dropout**.
2. **Calculer le corps une seule fois.** Le dropout n'étant que dans la tête, le corps convolutif donne toujours la même sortie. On le calcule une fois, puis on répète seulement la tête 30 fois. C'est **mathématiquement identique** à 30 passes complètes, mais beaucoup plus rapide : 0,55 ms par image, contre 0,51 ms pour une passe simple.

### 6.3 Deep Ensemble

On entraîne **trois fois** le même réseau, avec des graines différentes (point de départ et ordre des images différents). Chaque réseau converge vers une solution différente, c'est-à-dire un **mode différent** de la loi a posteriori. On moyenne leurs probabilités. Là où ils sont d'accord, on peut avoir confiance ; là où ils divergent, le modèle « ne sait pas » (Lakshminarayanan et al., 2017).

> **Astuce de budget.** Le CNN de référence (graine 0) sert aussi de **premier membre** de l'ensemble. Seuls deux entraînements supplémentaires sont nécessaires.

---

## 7. Les deux corrections : temperature scaling et prédiction conforme

### 7.1 Temperature scaling : rendre la confiance honnête

On divise tous les logits par un nombre **T > 0** avant le softmax :

$$p_{\text{cal}}(y \mid x) = \mathrm{softmax}(z / T)$$

- **T > 1** adoucit les probabilités et corrige la sur-confiance ; **T < 1** les rend plus tranchées.
- T est choisi pour **minimiser la NLL sur le jeu calib**, et uniquement sur lui.
- Pour un modèle seul, diviser par une constante **ne change pas l'ordre** des scores : l'exactitude et l'AUC sont inchangées, seule la confiance change (Guo et al., 2017).
- Pour MC Dropout et l'ensemble, T est appliqué à chaque passe **avant** la moyenne.

> **Analogie** : un thermomètre qui affiche toujours 2 °C de trop. On ne le jette pas, on corrige l'affichage.

### 7.2 Prédiction conforme : une garantie statistique

Au lieu d'une seule réponse, le modèle renvoie un **ensemble** de réponses possibles :

- **{sain}** ou **{tumeur}** : le modèle est sûr ;
- **{sain, tumeur}** : « je ne peux pas trancher, à faire vérifier par un pathologiste ».

**Algorithme (split conformal)**, avec α = 0,1 :
1. Sur calib, calculer pour chaque image le **score de non-conformité** *s<sub>i</sub>* = 1 − *p*(*y<sub>i</sub>* | *x<sub>i</sub>*), où *y<sub>i</sub>* est la vraie classe.
2. Prendre le **quantile** *q* de ces scores au niveau ⌈(*n*+1)(1−α)⌉ / *n*.
3. Pour une nouvelle image : C(*x*) = { *y* : 1 − *p*(*y* | *x*) ≤ *q* }.

**Garantie** : si calib et test sont échangeables, la vraie classe est dans l'ensemble **au moins 90 % du temps**, **quel que soit le modèle** (Angelopoulos & Bates, 2021). La qualité du modèle ne joue que sur la **taille** des ensembles.

> **Analogie** : un filet de sécurité réglé à l'avance pour rattraper au moins 90 % des chutes. Il ne fonctionne que si l'on tombe du même endroit que lors du réglage.

---

## 8. Comment on mesure : les métriques

| Métrique | Question posée | Formule / principe | Sens |
|---|---|---|---|
| **Exactitude** | Combien de bonnes réponses ? | Part des prédictions correctes au seuil 0,5 | ↑ |
| **AUC** | Le modèle classe-t-il les tumeurs au-dessus des tissus sains ? | Aire sous la courbe ROC ; indépendante du seuil | ↑ |
| **Brier** | Les probabilités sont-elles justes ? | (1/N) Σ (p<sub>i</sub> − y<sub>i</sub>)² | ↓ |
| **NLL** | Le modèle se trompe-t-il avec assurance ? | −(1/N) Σ log p(y<sub>i</sub> \| x<sub>i</sub>) | ↓ |
| **ECE** (15 intervalles) | La confiance annoncée correspond-elle à la réussite réelle ? | Σ (\|B<sub>b</sub>\|/N) · \|exactitude(B<sub>b</sub>) − confiance(B<sub>b</sub>)\| | ↓ |
| **Entropie prédictive** | Quel est le doute total ? | −Σ p log p ; 0 = certain, ln 2 ≈ 0,693 = 50/50 | — |
| **Information mutuelle** | Quelle part du doute vient du modèle ? | Entropie totale − entropie moyenne des passes | — |
| **AUROC de détection** | Le doute permet-il de séparer A de B ? | AUC appliquée aux erreurs contre les bonnes réponses, ou à l'OOD contre PCam | ↑ |
| **Couverture conforme** | La vraie classe est-elle dans l'ensemble ? | Part des images couvertes ; cible 90 % | ≈ 90 % |
| **Coût** | Combien ça coûte ? | Temps d'entraînement, temps d'inférence par image, mémoire GPU | ↓ |

> **Piège à connaître.** Un modèle qui répond toujours « 50 % » a une ECE quasi nulle (0,002, vérifié dans `metrics.py`) mais il est inutile. C'est pourquoi l'ECE est toujours présentée avec **Brier et NLL**, des *règles de score propres* qu'on ne peut pas tromper. Nos implémentations de Brier, NLL et AUC sont **vérifiées automatiquement contre scikit-learn**.

---

## 9. Le protocole expérimental

1. **Entraînement** des 4 modèles (`cnn_s0`, `mcd`, `cnn_s1`, `cnn_s2`), 6 époques chacun, sur les mêmes 120 000 imagettes.
2. **Prédictions sauvegardées** (logits) sur val, calib et test. Toute l'analyse repart de ces fichiers **sans jamais réentraîner**.
3. **30 passes MC Dropout** sur val, calib et test.
4. **Temperature scaling** : une température par méthode, ajustée sur calib.
5. **Métriques** sur les 32 768 imagettes du test, avant et après correction.
6. **Prédiction conforme** : seuil sur calib, couverture sur test. S'y ajoute un **contrôle de validité** : seuil appris sur une moitié de calib, couverture mesurée sur l'autre moitié.
7. **Décalage de distribution** sur un sous-ensemble fixe de 10 000 imagettes du test, avec 3 dégradations à 3 intensités :

   | Dégradation | Intensités | Ce qu'elle imite |
   |---|---|---|
   | Flou gaussien | σ = 1, 2, 3 px | Microscope mal mis au point |
   | Bruit gaussien | écart-type 0,05 / 0,10 / 0,20 | Capteur de mauvaise qualité |
   | **Coloration H&E** | s = 0,15 / 0,30 / 0,50 | **Lame colorée dans un autre laboratoire** : l'hématoxyline (violet) est renforcée et l'éosine (rose) affaiblie, par déconvolution des couleurs |

   La température et le seuil conforme restent ceux appris sur des données **non dégradées**, comme dans un vrai déploiement.

8. **Détection hors distribution (OOD)** : 10 000 images **CIFAR-10** (avions, voitures, chats…) agrandies en 96 × 96. Le score d'anomalie est l'entropie prédictive (et l'information mutuelle pour MC Dropout et l'ensemble).

![Exemples de dégradations](outputs/figures/exemples_degradations.png)
*Une imagette du test sous les trois dégradations (intensités 0 à 3).*

---

## 10. Résultats

> Tous les chiffres ci-dessous proviennent de `outputs/resultats/resultats.json`. Ils sont recalculables à tout moment avec `python src/analyse.py`.

### 10.1 Performance et calibration (test, 32 768 imagettes)

| Méthode | Temperature scaling | Exactitude | AUC | Brier ↓ | NLL ↓ | ECE ↓ |
|---|---|---|---|---|---|---|
| CNN de référence | avant | 85,6 % | 0,941 | 0,111 | 0,399 | 0,067 |
| | **après** (T = 1,39) | 85,6 % | 0,941 | 0,106 | 0,353 | **0,032** |
| MC Dropout (T = 30) | avant | 84,3 % | 0,914 | 0,122 | 0,443 | 0,064 |
| | **après** (T = 1,31) | 84,3 % | 0,914 | 0,119 | 0,401 | **0,038** |
| Deep Ensemble (M = 3) | avant | **86,5 %** | **0,953** | **0,100** | **0,332** | 0,043 |
| | **après** (T = 1,30) | **86,5 %** | **0,953** | **0,098** | **0,316** | **0,020** |

**Ce que l'on observe :**
- **Les trois températures sont supérieures à 1** : les trois méthodes étaient **trop sûres d'elles**, comme le prédit la littérature.
- Le **temperature scaling divise l'ECE par environ 2** pour toutes les méthodes, gratuitement et sans changer les réponses.
- Le **Deep Ensemble** est le meilleur sur **toutes** les métriques.
- **MC Dropout** est un peu en retrait dans le domaine : le dropout à 0,3 régularise fortement un petit réseau entraîné 6 époques.

![Diagramme de fiabilité](outputs/figures/fiabilite_test_avant.png)
*Diagramme de fiabilité avant correction : les courbes sous la diagonale traduisent une sur-confiance.*

![Avant / après temperature scaling](outputs/figures/fiabilite_avant_apres.png)
*Effet du temperature scaling : les courbes se rapprochent de la diagonale.*

### 10.2 Coût de calcul (NVIDIA GTX 1650, 4 Go)

| Méthode | Entraînements | Durée d'entraînement | Passes à l'inférence | Inférence par image | Mémoire GPU max |
|---|---|---|---|---|---|
| CNN de référence | 1 | 20 min | 1 | 0,51 ms | 2,7 Go |
| MC Dropout | 1 | 20 min | 30 | **0,55 ms** | 2,7 Go |
| Deep Ensemble | 3 | **61 min** | 3 | **1,52 ms** | 2,7 Go |

- L'ensemble coûte **3 fois plus cher**, à l'entraînement comme à l'inférence.
- Grâce au calcul unique du corps convolutif, **MC Dropout est presque gratuit** : 30 passes pour à peine 8 % de temps en plus. Une implémentation naïve, avec 30 passes complètes, coûterait environ 30 fois plus.

![Courbes d'apprentissage](outputs/figures/courbes_apprentissage.png)
*Perte d'entraînement et NLL de validation par époque pour les 4 modèles.*

### 10.3 L'incertitude permet-elle de repérer les erreurs ?

| Méthode | Entropie moy. (bonnes réponses) | Entropie moy. (erreurs) | AUROC détection d'erreurs (entropie) | AUROC détection d'erreurs (info. mutuelle) |
|---|---|---|---|---|
| CNN | 0,242 | 0,468 | 0,786 | — |
| MC Dropout | 0,254 | 0,458 | 0,751 | 0,656 |
| Deep Ensemble | 0,248 | **0,504** | **0,819** | **0,770** |

Les modèles **doutent deux fois plus sur les images qu'ils ratent**. Leur incertitude est donc un vrai signal d'alerte, et c'est l'ensemble qui repère le mieux ses propres erreurs.

### 10.4 Décalage de distribution : le crash-test « autre hôpital »

![Décalage de distribution](outputs/figures/decalage_exactitude_ece.png)
*Exactitude (haut) et ECE (bas) selon l'intensité de la dégradation.*

| Dégradation (niveau 0 → 3) | CNN | MC Dropout | Deep Ensemble |
|---|---|---|---|
| **Flou** – exactitude | 85,8 % → 49,9 % | 84,4 % → **52,9 %** | 86,7 % → 50,9 % |
| **Bruit** – exactitude | 85,8 % → 50,1 % | 84,4 % → 50,1 % | 86,7 % → 50,1 % |
| **Coloration H&E** – exactitude | 85,8 % → 59,6 % | 84,4 % → **64,9 %** | 86,7 % → 61,7 % |
| **Coloration H&E** – ECE | 0,033 → 0,315 | 0,039 → **0,239** | 0,019 → 0,262 |

**Ce que l'on observe :**
- Toutes les dégradations font chuter l'exactitude. Au niveau maximal de flou et de bruit, on retombe vers **50 %, le niveau du hasard**.
- **L'ECE explose** : la température apprise sur des images propres **ne se transfère pas** au domaine décalé.
- **MC Dropout est le plus robuste au changement de coloration**, le décalage le plus réaliste en histopathologie.
- Point préoccupant : la part de réponses « je ne sais pas » **n'augmente pas** avec la dégradation. Les modèles se trompent davantage **sans devenir plus prudents**. C'est exactement le danger décrit en section 1.2.

### 10.5 Images totalement inconnues (OOD) : « un avion ? tissu sain, sûr à 99 % »

![Détection OOD](outputs/figures/ood_entropie.png)
*Entropie prédictive sur PCam (rempli) et sur CIFAR-10 (contour).*

| Méthode | AUROC OOD (entropie) | AUROC OOD (information mutuelle) | Entropie moy. PCam | Entropie moy. CIFAR-10 |
|---|---|---|---|---|
| CNN | 0,10 | — | 0,274 | **0,040** |
| MC Dropout | 0,29 | 0,35 | 0,287 | 0,122 |
| Deep Ensemble | 0,47 | **0,69** | 0,281 | 0,260 |

**C'est un résultat négatif, et l'un des plus instructifs du projet :**
- Une AUROC **inférieure à 0,5** veut dire que le score est **inversé** : les modèles sont **plus confiants sur des photos d'avions et de chats que sur de vraies images de tissu**. Ils les classent presque toutes « saines », avec assurance.
- Explication : un classifieur binaire doit répartir toute la probabilité entre deux classes, même pour une image absurde. Des images sans structure cellulaire ressemblent davantage à du tissu sain qu'à une tumeur (Nguyen et al., 2015).
- Les méthodes bayésiennes approchées **atténuent** le problème, et **seule l'information mutuelle de l'ensemble dépasse le hasard (0,69)**. Les trois réseaux sont chacun confiants, mais **pas d'accord entre eux** : ce désaccord trahit l'image inconnue.
- **Conséquence pratique** : un niveau de doute global ne suffit pas pour détecter l'inconnu. Il faut des signaux **épistémiques** et, en déploiement réel, un **détecteur d'anomalies dédié** en amont.

### 10.6 Prédiction conforme : une garantie… sous condition

| Méthode | Seuil q | Couverture sur données échangeables (moitié de calib) | Couverture sur le test officiel | Réponses « je ne sais pas » (test) |
|---|---|---|---|---|
| CNN | 0,542 | **90,4 %** ✅ | 86,8 % | 2,4 % |
| MC Dropout | 0,553 | **90,5 %** ✅ | 85,9 % | 3,4 % |
| Deep Ensemble | 0,521 | **90,3 %** ✅ | 87,1 % | **1,2 %** |

- **Sur des données échangeables, la garantie de 90 % est respectée**, exactement comme le prévoit la théorie : la méthode est correcte.
- **Sur le test officiel, la couverture tombe à environ 87 %.** Ce n'est pas un bug, c'est un **décalage de distribution naturel** entre les splits officiels de PCam. Le split *test* est plus difficile que le split *valid* d'où viennent val et calib : l'exactitude passe de 89 % sur calib à 85,6 % sur test. Calib et test ne sont donc pas parfaitement échangeables. C'est une **démonstration réelle, non simulée**, de la condition d'échangeabilité.
- Sous dégradation artificielle, la couverture s'effondre (environ 50 % sous bruit fort).

![Couverture conforme sous décalage](outputs/figures/conforme_couverture_decalage.png)
*Couverture conforme selon l'intensité de dégradation (cible : 90 %).*

---

## 11. Discussion : ce qu'il faut retenir

1. **Le Deep Ensemble est la méthode la plus fiable dans le domaine** : meilleures exactitude, AUC, NLL, ECE et détection de ses propres erreurs. Son prix : **3 fois le coût**.
2. **Le temperature scaling est la correction la plus rentable** : un seul paramètre, aucun coût, ECE divisée par 2.
3. **MC Dropout est presque gratuit**, grâce au calcul unique du corps, et il est **le plus robuste au changement de coloration**.
4. **Aucune méthode ne reste fiable sous fort décalage** : l'exactitude s'effondre sans que l'incertitude augmente en proportion.
5. **L'entropie ne détecte pas les images étrangères.** Seul le désaccord entre modèles indépendants apporte un signal : c'est l'argument le plus fort en faveur des méthodes qui estiment l'incertitude épistémique.
6. **La garantie conforme tient sur des données échangeables et s'érode dès que la distribution change**, y compris entre deux splits officiels d'un même jeu de données.

**Usage clinique envisageable** : ces outils servent au **triage**. Les cas sûrs sont traités automatiquement, les cas ambigus (ensembles {sain, tumeur}, fort désaccord entre modèles) sont envoyés au pathologiste. Le système doit être **recalibré** avant tout déploiement dans un nouvel hôpital.

---

## 12. Limites et perspectives

### Limites assumées

- **Incertitude par imagette** et non par pixel, faute de masques de segmentation.
- **Définition du label** : seule la zone centrale 32 × 32 compte. Une tumeur en bordure donne un label 0, ce qui crée une incertitude aléatoire irréductible.
- **Un seul entraînement par méthode** : pas de barres d'erreur. Les écarts d'environ 1 point d'exactitude sont à interpréter avec prudence ; les écarts de calibration (facteur 2) sont nets.
- **Budget de calcul** : 120 000 images sur 262 144, 6 époques, **M = 3** membres (la littérature en utilise souvent 5).
- **Données issues de deux centres** (Camelyon16) et **décalages simulés** : ils ne remplacent pas une validation externe réelle.
- **Écart entre splits officiels** : val et calib proviennent du split *valid*, plus facile que le *test* ; les réglages sont donc légèrement optimistes.
- **Robustesse et OOD évalués sur 10 000 imagettes** (environ ±1 point d'exactitude d'incertitude d'échantillonnage).
- **Garantie conforme marginale** : elle porte sur la moyenne des images, pas sur chaque classe.
- **Projet de recherche académique** : **aucune** validation clinique ; ce système n'est pas destiné à un usage médical.

### Perspectives

- **Augmentation et normalisation de coloration** (Tellez et al., 2019) pour la robustesse inter-laboratoires.
- **Plus de membres d'ensemble**, et des variantes moins coûteuses (snapshot ensembles, SWAG).
- **Prédiction conforme conditionnelle à la classe** (Mondrian), pour garantir un taux de tumeurs manquées.
- **Détecteur OOD dédié** en amont du classifieur.
- **Validation multi-centres** (par exemple Camelyon17, cinq centres).
- **Carte d'incertitude** sur lame entière, par fenêtre glissante.
- **Plusieurs graines par méthode**, pour obtenir des intervalles de confiance.

---

## 13. Installation

### Prérequis

| Élément | Version testée |
|---|---|
| Système | Windows 10 (fonctionne aussi sous Linux / macOS, sans les scripts PowerShell) |
| Python | 3.13 |
| GPU | NVIDIA avec CUDA ; testé sur GTX 1650, 4 Go. **Facultatif pour refaire l'analyse.** |
| Disque | ≈ 20 Go libres pour retélécharger PCam ; **≈ 100 Mo** si l'on se contente de l'analyse |

### Étapes

```powershell
# 1. Cloner le dépôt
git clone https://github.com/NourMontacer01/cancer-tumor-detection-bayesian-uncertainty.git
cd cancer-tumor-detection-bayesian-uncertainty

# 2. Créer un environnement virtuel (de préférence à un chemin COURT sous Windows, voir section 17)
python -m venv C:\venvs\pcam
C:\venvs\pcam\Scripts\activate

# 3. Installer les dépendances (versions figées ; PyTorch GPU via l'index pytorch.org)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` fige la version exacte de chaque bibliothèque. Sa première ligne pointe vers l'index officiel de PyTorch pour obtenir la version **CUDA 12.6**.

Bibliothèques principales :

| Bibliothèque | Rôle |
|---|---|
| **PyTorch / torchvision** | Réseaux de neurones, calcul sur GPU, transformations d'images, CIFAR-10 |
| **NumPy** | Calcul sur tableaux, sauvegarde des prédictions |
| **scikit-learn** | AUC, vérification des métriques |
| **SciPy** | Optimisation de la température |
| **scikit-image** | Déconvolution des couleurs H&E |
| **h5py** | Lecture des fichiers HDF5 de PCam |
| **matplotlib / pandas** | Figures et tableaux |
| **tqdm** | Barres de progression avec temps restant |
| **reportlab** | Génération du rapport PDF |

---

## 14. Reproduire les résultats

### Option A : refaire toute l'analyse en 1 minute, sans GPU ni téléchargement ⭐

Les **modèles entraînés** (`outputs/models/*.pt`) et **toutes leurs prédictions** (`outputs/predictions/`) sont inclus dans le dépôt :

```powershell
python src/analyse.py          # recalcule tous les tableaux et toutes les figures
```

Vous pouvez aussi ouvrir `notebooks/rapport.ipynb` et tout exécuter : le notebook relance l'analyse et affiche chaque résultat dans l'ordre du rapport.

### Option B : tout refaire depuis zéro

| # | Commande | Rôle | Durée mesurée (GTX 1650) |
|---|---|---|---|
| 1 | `python src/telecharger_pcam.py` | Télécharge PCam (Zenodo), vérifie les MD5, reprend si la connexion coupe | 15 à 30 min (≈ 7,5 Go) |
| 2 | `python src/data.py` | Construit les 4 jeux et la figure d'exemples | ≈ 5 min |
| 3 | `python src/lancer_tout.py` | **Enchaîne tout le reste** : 4 entraînements → 30 passes MC → robustesse → analyse | ≈ 1 h 35 |

Le détail de l'étape 3, si l'on préfère lancer chaque étape à la main :

```powershell
python src/train.py --nom cnn_s0 --graine 0 --epoques 6                 # CNN de référence (≈ 20 min)
python src/train.py --nom mcd --p_dropout 0.3 --graine 0 --epoques 6    # MC Dropout (≈ 20 min)
python src/train.py --nom cnn_s1 --graine 1 --epoques 6                 # ensemble, membre 2 (≈ 20 min)
python src/train.py --nom cnn_s2 --graine 2 --epoques 6                 # ensemble, membre 3 (≈ 20 min)
python src/uncertainty.py                                               # 30 passes MC Dropout (≈ 1 min)
python src/robustesse.py                                                # décalage + OOD (≈ 7 min)
python src/analyse.py                                                   # tableaux + figures (< 1 min)
python rapport/rapport_scientifique.py                                  # régénère le rapport PDF
```

> ⚠️ **Sur un ordinateur portable, branchez le chargeur.** Sur batterie, Windows bride la carte graphique (300 MHz au lieu de 2 100) et l'entraînement devient environ **7 fois plus lent**. `lancer_tout.py` empêche aussi la mise en veille pendant le calcul et **reprend là où il s'était arrêté** en cas de coupure.

### Reproductibilité

- **Graines fixées partout** (`random`, `numpy`, `torch`) : 42 pour le découpage des données, 0, 1 et 2 pour les modèles.
- **Identiques à chaque exécution** : le découpage des données, le sous-ensemble de robustesse, les dégradations, et toute l'analyse à partir des prédictions sauvegardées.
- **À de très faibles écarts près** : les poids réentraînés sur GPU (`cudnn.benchmark` privilégie la vitesse avec des algorithmes non déterministes).

---

## 15. Organisation du dépôt

```
cancer-tumor-detection-bayesian-uncertainty/
├── README.md                   ← vous êtes ici
├── GLOSSAIRE.md                ← plus de 100 termes techniques expliqués simplement
├── requirements.txt            ← versions exactes des bibliothèques
│
├── src/                        ← tout le code (chaque fichier commence par un en-tête explicatif)
│   ├── telecharger_pcam.py     ← téléchargement + vérification MD5
│   ├── data.py                 ← 4 jeux, Dataset PyTorch, dégradations, CIFAR-10
│   ├── models.py               ← le CNN (corps + tête), activer_dropout
│   ├── train.py                ← entraînement d'un modèle + sauvegarde des prédictions et du coût
│   ├── uncertainty.py          ← MC Dropout, ensemble, temperature scaling, prédiction conforme
│   ├── metrics.py              ← exactitude, AUC, Brier, NLL, ECE, entropie, information mutuelle
│   ├── robustesse.py           ← prédictions sur images dégradées et sur CIFAR-10
│   ├── plots.py                ← toutes les figures
│   ├── analyse.py              ← relit les prédictions → tableaux, figures, resultats.json
│   └── lancer_tout.py          ← orchestrateur : tout le calcul en une commande
│
├── outputs/
│   ├── models/                 ← poids des 4 réseaux (.pt) + coût de calcul (*_cout.json)
│   ├── predictions/            ← logits sauvegardés (base de toute l'analyse)
│   │   └── robustesse/         ← prédictions sous dégradation et sur CIFAR-10
│   ├── resultats/              ← tableaux CSV + resultats.json (tous les chiffres)
│   └── figures/                ← figures PNG
│
├── notebooks/
│   └── rapport.ipynb           ← synthèse exécutable de bout en bout
│
├── rapport/
│   ├── Rapport_scientifique_PCam_incertitude.pdf   ← le rapport scientifique complet
│   ├── rapport_scientifique.py                     ← le génère à partir de resultats.json
│   └── pdf_commun.py                               ← mise en page
│
└── data/                       ← créé par les scripts (non versionné, ≈ 14 Go)
```

Chaque dossier contient un **`LISEZMOI.md`** qui détaille son contenu.

---

## 16. Guide des fichiers de code

Dans quel ordre lire le code, et qui appelle qui :

```
lancer_tout.py
   ├── train.py ──────► data.py, models.py
   ├── uncertainty.py ► data.py, models.py, metrics.py
   ├── robustesse.py ─► data.py, models.py, train.py, uncertainty.py
   └── analyse.py ────► uncertainty.py, metrics.py, plots.py, data.py
```

| Ordre | Fichier | Ce qu'on y trouve |
|---|---|---|
| 1 | `telecharger_pcam.py` | Téléchargement avec reprise (`curl -C -`), vérification MD5, décompression |
| 2 | `data.py` | `construire_cache` (4 jeux), `DatasetPCam` (augmentation), `normaliser_lot` (sur GPU), `degrader` (flou, bruit, H&E), `charger_cifar10_96` |
| 3 | `models.py` | `CNNPCam(p_dropout)` avec `corps` et `tete` ; `activer_dropout` |
| 4 | `train.py` | Boucle d'entraînement, arrêt anticipé, sauvegarde des logits et du coût |
| 5 | `uncertainty.py` | `predire_mc`, `charger_passes`, `ajuster_temperature`, `seuil_conforme`, `ensembles_conformes` |
| 6 | `metrics.py` | Toutes les métriques, avec un auto-test contre scikit-learn |
| 7 | `robustesse.py` | Prédictions des 4 modèles sur 10 dégradations et sur CIFAR-10 |
| 8 | `plots.py` | Diagrammes de fiabilité, courbes de décalage, histogrammes OOD… |
| 9 | `analyse.py` | Calcule tout et écrit `resultats.json` |

Chaque fichier commence par un **en-tête de documentation** : rôle, analogie, étapes, explication de chaque terme technique, entrées, sorties, commande.

---

## 17. Choix techniques et problèmes résolus

| Situation | Ce qui s'est passé | Décision |
|---|---|---|
| **Précision mixte (float16)** | Mesurée **2,3 fois plus lente** (0,566 s contre 0,242 s par lot) et source de **NaN** à l'évaluation : la GTX 1650 n'a pas de Tensor Cores | Calcul en **float32** ; l'AMP reste disponible avec `--amp` |
| **MC Dropout lent** | 30 passes complètes = 30 fois le coût | Corps calculé une fois, tête répétée 30 fois : **identique et presque gratuit** |
| **BatchNorm et MC Dropout** | `model.train()` global fausserait les prédictions | `activer_dropout` : mode évaluation + dropout seul réactivé |
| **Chemins trop longs sous Windows** | `pip install torch` échoue au-delà de 260 caractères | Environnement virtuel à un chemin court |
| **Téléchargement interrompu** | Le lien Google Drive coupait sans reprise | Copie officielle **Zenodo** + `curl -C -` + vérification **MD5** |
| **Ordinateur sur batterie** | GPU bridé (P8, 300 MHz, 7 W) : entraînement 7× plus lent, puis mise en veille | Secteur obligatoire ; `lancer_tout.py` empêche la veille et reprend après une coupure |
| **Données en mémoire** | 120 000 images = 3,2 Go, et les sous-processus du DataLoader sont coûteux sous Windows | Tout en RAM, `num_workers = 0` (chargement 0,025 s par lot, négligeable) |
| **Budget d'entraînement** | Un entraînement de plus coûte 20 minutes | Le CNN de référence sert de membre 1 de l'ensemble |

---

## 18. FAQ

<details>
<summary><b>Pourquoi ne pas avoir utilisé un modèle plus gros pour une meilleure exactitude ?</b></summary>

L'objectif du projet est la **qualité de l'incertitude**, sous une contrainte de 4 Go de mémoire graphique. Un modèle moyen bien analysé est plus instructif qu'un gros modèle sans analyse de l'incertitude.
</details>

<details>
<summary><b>Le temperature scaling change-t-il les réponses du modèle ?</b></summary>

Pour un modèle seul, non : diviser tous les scores par la même constante garde leur ordre. Seule la confiance change. Pour MC Dropout et l'ensemble, la température est appliquée avant la moyenne, ce qui ne modifie que la quatrième décimale de l'exactitude.
</details>

<details>
<summary><b>Pourquoi la couverture conforme n'atteint-elle pas 90 % sur le test ?</b></summary>

Parce que le split *test* de PCam est un peu différent du split *valid* qui a servi au réglage (85,6 % d'exactitude contre 89 %). Sur une moitié de calib tenue à l'écart, on obtient bien 90,4 %. C'est la démonstration que la garantie suppose des données échangeables.
</details>

<details>
<summary><b>Pourquoi les modèles sont-ils plus confiants sur CIFAR-10 que sur PCam ?</b></summary>

Un classifieur binaire doit répartir 100 % de probabilité entre « sain » et « tumeur », même pour un avion. Des images sans cellules ressemblent davantage à du tissu sain. Seul le désaccord entre les membres de l'ensemble trahit ces images inconnues.
</details>

<details>
<summary><b>Peut-on refaire les résultats sans carte graphique ?</b></summary>

Oui. Les modèles et toutes les prédictions sont dans le dépôt : `python src/analyse.py` recalcule tous les tableaux et figures en environ une minute sur n'importe quel ordinateur.
</details>

<details>
<summary><b>Ce système peut-il être utilisé à l'hôpital ?</b></summary>

**Non.** C'est un projet de recherche académique, sans validation clinique. Il illustre justement pourquoi un tel système doit être recalibré et validé sur des données de chaque nouvel hôpital, et toujours rester sous contrôle médical.
</details>

---

## 19. Glossaire express

| Terme | En une phrase |
|---|---|
| **Logit** | Score brut du réseau, avant transformation en probabilité |
| **Softmax** | Transforme les scores en probabilités qui font 100 % |
| **Dropout** | Éteint au hasard une partie des neurones |
| **Époque** | Un passage complet sur toutes les images d'entraînement |
| **Graine** | Nombre de départ du hasard ; même graine = mêmes tirages = résultats reproductibles |
| **Calibration** | Quand le modèle dit 80 %, il a raison 8 fois sur 10 |
| **ECE** | Écart moyen entre la confiance annoncée et la réussite réelle |
| **Température T** | Bouton qui « baisse le volume » de la confiance |
| **Incertitude épistémique** | Doute dû au modèle, qui n'a jamais vu de cas semblable |
| **Information mutuelle** | Mesure du désaccord entre plusieurs avis = incertitude épistémique |
| **OOD** | *Out-of-distribution* : image d'un domaine totalement différent |
| **Prédiction conforme** | Ensemble de réponses garanti de contenir la vérité ≥ 90 % du temps |
| **Couverture** | Part des cas où la vraie réponse est dans l'ensemble prédit |
| **Échangeabilité** | Condition de la garantie : les nouvelles données ressemblent à celles du réglage |

👉 Plus de 100 termes sont expliqués dans **[`GLOSSAIRE.md`](GLOSSAIRE.md)**.

---

## 20. Références

- Angelopoulos, A. N., & Bates, S. (2021). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.* arXiv:2107.07511.
- Bejnordi, B. E., et al. (2017). *Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer.* JAMA.
- Gal, Y., & Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML.
- Kendall, A., & Gal, Y. (2017). *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* NeurIPS.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS.
- Naeini, M. P., Cooper, G., & Hauskrecht, M. (2015). *Obtaining Well Calibrated Probabilities Using Bayesian Binning.* AAAI.
- Nguyen, A., Yosinski, J., & Clune, J. (2015). *Deep Neural Networks are Easily Fooled.* CVPR.
- Ovadia, Y., et al. (2019). *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift.* NeurIPS.
- Ruifrok, A. C., & Johnston, D. A. (2001). *Quantification of Histochemical Staining by Color Deconvolution.* Analytical and Quantitative Cytology and Histology.
- Tellez, D., et al. (2019). *Quantifying the Effects of Data Augmentation and Stain Color Normalization in Convolutional Neural Networks for Computational Pathology.* Medical Image Analysis.
- Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). *Rotation Equivariant CNNs for Digital Pathology.* MICCAI.
- Wilson, A. G., & Izmailov, P. (2020). *Bayesian Deep Learning and a Probabilistic Perspective of Generalization.* NeurIPS.

**Données** : PatchCamelyon, © Veeling et al., dérivé de Camelyon16 (licence CC0). CIFAR-10, © Krizhevsky (2009).

---

## 21. Auteur

**Nour Montacer**
MSc2 Intelligence Artificielle, ECE Paris
Module *Probabilistic Machine Learning and Uncertainty Quantification* (2026)

Le rapport scientifique complet se trouve dans [`rapport/Rapport_scientifique_PCam_incertitude.pdf`](rapport/Rapport_scientifique_PCam_incertitude.pdf).
