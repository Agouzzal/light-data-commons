# Finalisation du modèle de screening : classificateur ou seuil ?

> ## Mise à jour du 14 décembre 2026 : labels corrigés
>
> Trois des 197 nouveaux articles de développement sont passés de non éligible à éligible (30271802, 42506614, 40382429) : il y a maintenant 101 éligibles au lieu de 98. Le script a été relancé avec ces labels. **Les chiffres de cet encadré remplacent ceux des sections suivantes**, qui datent d'avant la correction. Les fichiers et les deux figures de `results/finalisation_screening/` sont à jour.
>
> | Objectif | Configuration | Recall atteint | Éliminés | Éligibles manqués / 101 |
> |---|---|---|---|---|
> | 95 % | A | 0.911 | 31.5 % | 9 |
> | | **B** | 0.942 | 26.4 % | 5.9 |
> | | C | 0.917 | 28.2 % | 8.4 |
> | | C′ | 0.937 | 23.5 % | 6.4 |
> | 98 % | A | 0.950 | 25.4 % | 5 |
> | | **B** | 0.976 | 16.2 % | 2.4 |
> | | C | 0.955 | 19.3 % | 4.5 |
> | | C′ | 0.979 | 13.7 % | 2.1 |
>
> - **Ce qui tient** : recalculer les seuils (B) rapproche le recall de l'objectif, dans 10 seeds sur 10. À recall égal, réentraîner (C) n'élimine pas plus d'articles : −1.3 point à 95 % dans le diagnostic oracle par fold. La configuration B reste le bon choix pour le SVM.
> - **Ce qui change** : le gain de PR-AUC du réentraînement n'est plus significatif. Il passe de +0.058 à +0.037, avec un intervalle à 95 % de [−0.007 ; +0.081] (p = 0.10). Ne pas reprendre la phrase « améliore nettement la PR-AUC ».
> - **Depuis ce rapport** : le test final a été utilisé deux fois (SVM, puis LLM), et le LLM élimine plus d'articles que le SVM B. Voir [results/final_test/README.md](../../results/final_test/README.md).

**Question.** Sur les 197 nouveaux articles, le SVM original n'atteint pas ses objectifs de recall. Cette baisse vient-elle du classificateur ou du seuil de décision ? Quelle configuration retenir pour le pipeline final ?

**Réponse courte.** La baisse vient du **seuil**, pas du classificateur.
- Avec des seuils recalibrés sur de nouveaux articles (configuration B), le SVM original atteint ses objectifs de recall.
- Réentraîner sur les 397 articles de développement (configuration C) améliore la PR-AUC (+0,06). En revanche, à recall égal, la proportion d'articles éliminés n'augmente pas.
- **Recommandation : B**, avec l'objectif de recall de 95 % comme seuil principal. Ce choix attend ta validation : le modèle final n'est pas entraîné et le test final n'a pas été ouvert.

## 1. Configurations

Le modèle est le même partout : SVM linéaire sur TF-IDF (titre + abstract + affiliations + MeSH) + handcrafted features, avec les mêmes hyperparamètres. Aucune feature ni architecture n'a été ajoutée.

| | Modèle | Seuils (règle : score le plus haut qui garde recall ≥ objectif sur les données de calibration) |
|---|---|---|
| **A** | SVM original, entraîné sur les 200 articles d'origine | ceux sauvegardés (OOF interne en 3 folds sur les 200 articles d'origine) |
| **B** | le même SVM original, scores inchangés | recalculés sur les **nouveaux articles des folds d'entraînement** |
| **C** | SVM réentraîné sur les 200 articles d'origine + les nouveaux articles des folds d'entraînement | OOF interne en 3 folds sur tout cet ensemble d'entraînement |
| C′ *(variante de diagnostic)* | le même modèle que C | OOF interne restreint aux nouveaux articles du fold d'entraînement |

## 2. Protocole

- **Validation croisée appariée** sur les 197 nouveaux articles de développement (98 éligibles) : 5 folds stratifiés, répétés avec 10 seeds, soit 50 runs. Chaque fold d'entraînement contient environ 158 nouveaux articles, chaque fold de validation environ 39.
- Les 3 configurations sont évaluées sur **les mêmes folds de validation**. Ces folds ne servent jamais à choisir un seuil ni à entraîner un modèle.
- **Deux niveaux de mesure** :
  - **par fold**, avec un IC à 95 % corrigé pour le chevauchement des données d'entraînement entre runs (correction de Nadeau-Bengio, conservatrice) ;
  - **par seed**, en réunissant les 5 folds de validation : chaque nouvel article est prédit une fois, ce qui donne 98 éligibles par seed. Ce niveau est moins bruité pour le recall.
- **Diagnostic « oracle »** : pour comparer la qualité du classement seul, on mesure la proportion d'articles éliminés au seuil qui donne exactement le recall visé **sur la validation**. Ce diagnostic utilise les labels de validation : il ne sert à rien sélectionner.
- **Le test final de 100 articles n'est jamais chargé** : il est écarté dès la lecture des données.
- Reproduire : `PYTHONWARNINGS=ignore .venv/bin/python -m src.finalisation_screening` (environ 3 minutes). Les paramètres sont dans [config.json](../../results/finalisation_screening/config.json).

## 3. Résultats

### 3.1 Métriques au seuil par défaut (decision_function ≥ 0)
Moyenne ± écart-type sur les 50 runs de validation (folds).

| | PR-AUC | Precision | Recall | F2 |
|---|---|---|---|---|
| A = B (mêmes scores) | 0.806 ± 0.068 | 0.70 | 0.84 | 0.805 |
| C | **0.865 ± 0.057** | 0.71 | 0.83 | 0.803 |

### 3.2 Objectifs de recall
Valeurs par seed (les 5 folds de validation réunis), moyenne sur 10 seeds, sur 197 articles dont 98 éligibles.

| Objectif | Config | Recall atteint | Éliminés | Éligibles manqués / 98 (min–max) | Précision |
|---|---|---|---|---|---|
| 90 % | A | 0.867 | 38.1 % | 13 | 0.70 |
| | B | **0.900** ± 0.012 | 32.3 % | 9.8 (8–12) | 0.66 |
| | C | 0.877 ± 0.018 | 35.2 % | 12.1 (9–14) | 0.67 |
| | C′ | 0.907 ± 0.017 | 30.4 % | 9.1 (7–11) | 0.65 |
| 95 % | A | 0.908 | 31.5 % | 9 | 0.66 |
| | B | **0.947** ± 0.006 | 23.2 % | 5.2 (4–6) | 0.61 |
| | C | 0.938 ± 0.015 | 26.2 % | 6.1 (5–9) | 0.63 |
| | C′ | 0.949 ± 0.012 | 19.9 % | 5.0 (4–7) | 0.59 |
| 98 % | A | 0.949 | 25.4 % | 5 | 0.63 |
| | B | **0.974** ± 0.005 | 16.3 % | 2.5 (2–3) | 0.58 |
| | C | 0.961 ± 0.004 | 18.1 % | 3.8 (3–4) | 0.58 |
| | C′ | 0.972 ± 0.010 | 13.6 % | 2.7 (1–4) | 0.56 |

A n'a pas de variabilité entre seeds : son modèle et ses seuils sont fixes, et chaque seed voit les mêmes 197 articles.

![Recall atteint et proportion éliminée](../../results/finalisation_screening/fig_targets.png)

### 3.3 Différences appariées
La colonne « par seed » donne la moyenne, avec entre crochets le min et le max sur 10 seeds. La colonne « par fold » donne l'IC 95 % corrigé sur 50 runs.

| Comparaison | Métrique | Par seed | Par fold : IC 95 % corrigé | Runs gagnants |
|---|---|---|---|---|
| **B − A** | recall à 95 % | +3.9 pts [+3.1 ; +5.1] | [−0.8 ; +8.5] | B ≥ A dans 10/10 seeds |
| | éliminés à 95 % | −8.2 pts [−9.1 ; −6.6] | [−13.8 ; −2.7], p = 0.004 | A dans 94 % des folds |
| | éligibles manqués à 95 % | −3.8 [−5 ; −3] | | |
| **C − B** | PR-AUC | | +0.058 [+0.017 ; +0.100], p = 0.007 | C dans 94 % des folds |
| | recall à 95 % | −0.9 pt [−3.1 ; +1.0] | [−3.7 ; +1.9] | |
| | éliminés à 95 % | +3.0 pts [0 ; +4.1] | [−1.9 ; +7.9], p = 0.23 | |
| | éligibles manqués à 95 % | +0.9 [−1 ; +3] | | |
| **C′ − B** | recall à 95 % | +0.2 pt | | |
| | éliminés à 95 % | −3.4 pts [−8.1 ; −1.0] | | B dans 10/10 seeds |

Les mêmes tendances se retrouvent à 90 % et 98 %. Le détail est dans [paired_differences.csv](../../results/finalisation_screening/paired_differences.csv).

### 3.4 Classement seul : diagnostic oracle à recall égal
Proportion d'articles éliminés au seuil qui donne exactement le recall visé sur la validation.

| Recall visé | SVM original (A/B) | SVM réentraîné (C/C′) | C − A par fold (± écart-type) | C meilleur / pire |
|---|---|---|---|---|
| 90 % | 31.9 % | 33.1 % | +1.2 pt (± 5.2) | 46 % / 32 % des folds |
| 95 % | 23.7 % | 23.9 % | +0.2 pt (± 4.8) | 36 % / 36 % |
| 98 % | 18.3 % | 17.5 % | −0.9 pt (± 4.4) | 28 % / 32 % |

Avec les 5 folds réunis par seed, l'écart est de −0.8 / −1.5 / −2.8 pts en défaveur de C. Mais là, les scores de C mélangent 5 modèles différents, ce qui le pénalise.

![Points de fonctionnement](../../results/finalisation_screening/fig_operating_points.png)

## 4. Analyse

### Observations
1. **A rate ses objectifs de recall de 3 à 4 points** : 86.7 / 90.8 / 94.9 % au lieu de 90 / 95 / 98 %. Ses 31.5 % d'éliminés à l'objectif de 95 % viennent du fait qu'il manque 9 éligibles sur 98.
2. **Recalibrer le seuil suffit à rétablir le recall.** B atteint 90.0 / 94.7 / 97.4 %, soit environ 1 éligible en dessous de l'objectif en moyenne. Le gain va dans le même sens dans 10 seeds sur 10. La contrepartie est −6 à −9 points d'éliminés : c'est le coût réel d'un recall tenu.
3. **À recall égal, le classificateur original et le réentraîné éliminent autant d'articles.** L'écart oracle est de +0.2 point à 95 %, et chaque modèle gagne dans environ un tiers des folds. Les courbes de fonctionnement de B, C et C′ se superposent à ±1–2 points près.
4. **Le réentraînement améliore nettement la PR-AUC** (+0.058, significatif, 94 % des folds), mais pas le filtrage. Le gain porte sur le haut du classement (les articles clairement éligibles), pas sur la zone des scores bas où se joue l'élimination à recall élevé. C'est cohérent avec la learning curve précédente.
5. **Les seuils internes de C restent trop optimistes** : 93.8 % atteint pour un objectif de 95 %, et 96.1 % pour 98 %. C élimine 3 points de plus que B, mais en manquant environ 1 éligible de plus. Ce n'est pas un vrai gain.
6. **C′ tient le recall, mais élimine 3.4 points de moins que B** (10 seeds sur 10). Ses seuils viennent de modèles internes entraînés sur 2/3 des données, et sont appliqués au modèle complet : ils sont trop prudents.
7. **Point A98** : le seuil « 98 % » de A, fixe, donne 94.9 % de recall avec 25.4 % d'éliminés. C'est légèrement au-dessus de la courbe de B (environ 23 % à 94.7 %), mais c'est un seul point, sans variabilité estimable, et l'écart représente environ 4 articles. La recalibration revient en gros à **décaler le seuil d'un cran**.

### Hypothèses (non testées ici)
- **H1 : biais de conception.** Les handcrafted features ont été écrites en connaissant les 200 articles d'origine. Leurs scores OOF y seraient donc gonflés, ce qui pousse les seuils calibrés sur eux vers le haut. C'est compatible avec le fait que A et, dans une moindre mesure, C (dont la calibration inclut encore ces 200 articles) ratent l'objectif, alors que B et C′ (calibrés sur les nouveaux articles) l'atteignent.
- **H2 : dérive d'annotation** entre les deux lots, annotés à des moments différents, avec une résolution des cas « mitigé ».
- **H3 : bruit d'estimation.** Le seuil à 95 % dépend du 6ᵉ éligible le moins bien noté parmi 102 : une queue de distribution est instable.
- Ces trois effets ne sont pas séparables avec les données actuelles. Ils vont tous dans le même sens : **calibrer sur des articles que la conception des règles n'a pas vus**.

### Conclusions
- **La recalibration seule améliore la généralisation du seuil.** C'est démontré : le recall atteint passe de 90.8 % à 94.7 % pour l'objectif de 95 %, dans 10 seeds sur 10.
- **Le réentraînement n'apporte pas de bénéfice supplémentaire pour le filtrage.** Il améliore la PR-AUC, mais à recall égal la proportion d'articles éliminés ne change pas.
- **Ces résultats ne justifient pas de changer de modèle.** En revanche, ils justifient de changer de seuil.

## 5. Recommandation

**Pipeline final : configuration B.** On garde le SVM original (entraîné sur les 200 articles d'origine) et on recalcule ses seuils sur **les 197 nouveaux articles de développement**, avec la même règle.
- **Seuil principal : objectif de 95 %.** Attendu d'après la CV : recall d'environ 94–95 %, soit environ 5 éligibles manqués sur 98, avec **environ 23 % d'articles éliminés**.
- **Si un recall d'au moins 97 % est exigé** : objectif de 98 %, pour un recall d'environ 97 % et environ 16 % d'éliminés.
- L'objectif de 90 % (environ 32 % d'éliminés pour environ 10 % d'éligibles perdus) n'est pas compatible avec la priorité « recall élevé ».

**Pourquoi B plutôt que C ?**
1. B élimine autant d'articles que C à recall égal.
2. Son seuil vise juste, alors que celui de C est trop optimiste.
3. Les articles de calibration sont hors échantillon pour le modèle : ses scores sur ces articles sont honnêtes, sans validation croisée interne.
4. C'est le changement minimal.

C reste une alternative défendable si l'on valorise aussi le **classement** des articles (par exemple pour ordonner la lecture). Dans ce cas, il faudrait calibrer son seuil avec une marge (objectif nominal de 97 % pour atteindre environ 95 %).

**Prochaines étapes, à lancer après ta validation :**
1. Calculer les seuils finaux de B sur les 197 nouveaux articles (objectifs de 95 % et 98 %) et sauvegarder le bundle final (modèle + seuils + configuration).
2. Évaluer **une seule fois** sur les 100 articles du test final : B en configuration principale, et A pour référence. Rien ne sera modifié après cette évaluation.

## 6. Limites
- **Petits effectifs.** Il y a 98 éligibles parmi les nouveaux articles : 1 éligible manqué = 1 point de recall. Les écarts de 1 à 2 points ne sont pas interprétables.
- **Variabilité mesurée partiellement.** Les seeds mesurent la variabilité du découpage, pas celle de l'échantillon de 197 articles. L'IC corrigé par fold est la mesure la plus prudente.
- **Même lot pour la calibration de B et le test final.** Le seuil de B est calibré sur le même lot d'annotation que le test final : si H2 est vraie, le test final sera favorable à B.
- **Hyperparamètres fixes partout**, comme demandé. Un réglage différent pourrait changer la comparaison entre B et C.

## Fichiers
- Script : [src/finalisation_screening.py](../../src/finalisation_screening.py).
- Résultats : [results/finalisation_screening/](../../results/finalisation_screening/)
  - `fold_runs.csv` : 50 runs × 4 configurations ;
  - `pooled_per_seed.csv`, `summary_folds.csv`, `summary_pooled.csv` ;
  - `paired_differences.csv` ;
  - `oracle_diagnostic.csv`, `oracle_summary.csv` ;
  - `config.json` ;
  - `fig_targets.png`, `fig_operating_points.png`.
- Modèle utilisé, inchangé : `results/models/svm_tfidf_extra_hand_original200.joblib`.
