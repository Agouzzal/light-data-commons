# Test final : LLM et SVM sur les mêmes 100 articles

**Ce test est le test final du projet.** Il porte sur 100 articles, dont 51 éligibles, tirés au hasard parmi les 300 articles les plus récents. Aucun modèle n'a été entraîné et aucun seuil n'a été choisi sur ces articles.

**Il a été utilisé deux fois** : une fois pour le SVM (configurations A et B), puis une fois pour le LLM. Il ne peut plus servir à valider une nouvelle modification.

**Labels corrigés le 14 décembre 2026.** Après ces deux évaluations, 4 labels ont été corrigés à partir des règles écrites et des DataCards du laboratoire, dont 1 dans le test (34643959, devenu éligible). Les chiffres ci-dessous sont recalculés avec les labels corrigés, sans changer les modèles, les seuils ni les réponses du LLM.

## Résultats

Les deux seuils sont donnés pour chaque modèle. **Le choix entre 95 % et 98 % reste à faire par l'équipe.**

| Modèle | Objectif de recall | Seuil | Recall | Éligibles manqués / 51 | Éliminés | Precision | F2 | Accuracy | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| **LLM** | 98 % | 0.05 | 1.00 [0.93 ; 1.00] | 0 [0 ; 3.6] | **32 %** [23 ; 41] | 0.75 [0.64 ; 0.85] | 0.94 [0.90 ; 0.97] | 0.83 [0.75 ; 0.90] | 0.924 [0.84 ; 0.99] |
| **LLM** | 95 % | 0.20 | 0.96 [0.87 ; 1.00] | 2 [0.2 ; 6.9] | **42 %** [32 ; 51] | 0.84 [0.75 ; 0.93] | 0.94 [0.88 ; 0.98] | 0.89 [0.82 ; 0.95] | 0.924 |
| SVM B | 98 % | −1.064 | 1.00 [0.93 ; 1.00] | 0 [0 ; 3.6] | 9 % [4 ; 15] | 0.56 [0.46 ; 0.66] | 0.86 [0.81 ; 0.91] | 0.60 [0.50 ; 0.69] | 0.755 [0.63 ; 0.90] |
| SVM B | 95 % | −0.596 | 0.98 [0.90 ; 1.00] | 1 [0 ; 5.3] | 20 % [12 ; 28] | 0.63 [0.52 ; 0.73] | 0.88 [0.82 ; 0.92] | 0.69 [0.60 ; 0.78] | 0.755 |
| SVM A | 98 % | −0.504 | 0.98 [0.90 ; 1.00] | 1 [0 ; 5.3] | 22 % [14 ; 30] | 0.64 [0.54 ; 0.75] | 0.89 [0.83 ; 0.93] | 0.71 [0.62 ; 0.80] | 0.755 |
| SVM A | 95 % | −0.351 | 0.94 [0.84 ; 0.99] | 3 [0.6 ; 8.3] | 29 % [20 ; 38] | 0.68 [0.57 ; 0.78] | 0.87 [0.81 ; 0.92] | 0.74 [0.65 ; 0.82] | 0.755 |

- **Éliminés** : part des articles écartés, donc non lus.
- **Intervalles à 95 %** : bootstrap sur les articles de test (5000 tirages). Pour le recall et les éligibles manqués, ils sont exacts (Clopper-Pearson), car le bootstrap ne fonctionne plus quand le recall vaut 100 %.
- **LLM** : `claude-haiku-5-5`, sans exemple annoté. On garde un article si son `eligibility_score` est supérieur ou égal au seuil. Les seuils ont été calculés sur les 397 articles de développement et figés avant le premier appel sur le test. Les labels corrigés donnent les mêmes seuils.
- **SVM** : TF-IDF (titre, abstract, affiliations, MeSH) + handcrafted features, entraîné sur les 200 articles d'origine. A utilise les seuils d'origine, B des seuils recalculés sur les 197 nouveaux articles de développement.

### Différences appariées LLM − SVM B

| Objectif | Éliminés | Éligibles manqués | Precision |
|---|---|---|---|
| 98 % | +23 pts [+15 ; +32] | 0 | +19 pts [+12 ; +27] |
| 95 % | +22 pts [+13 ; +31] | +1 [−2 ; +4] | +22 pts [+13 ; +31] |

PR-AUC : +0.17 [+0.02 ; +0.29].

### Différences appariées SVM B − SVM A

| Objectif | Recall | Éliminés | Éligibles manqués |
|---|---|---|---|
| 98 % | +2 pts [0 ; +6.5] | −13 pts [−20 ; −7] | −1 [−3 ; 0] |
| 95 % | +4 pts [0 ; +10] | −9 pts [−15 ; −4] | −2 [−5 ; 0] |

## Lecture

- **Le LLM élimine plus d'articles que le SVM aux deux objectifs**, sans différence mesurable sur les éligibles manqués.
- **Choix du seuil pour le LLM** : passer de 98 % à 95 % élimine 10 articles de plus sur 100, et fait manquer 2 éligibles sur 51 au lieu de 0. Il vaut mieux choisir selon le nombre d'éligibles que l'on accepte de perdre, et non parce qu'un seuil donne de meilleurs chiffres sur ce test.

## Limites

- **51 éligibles seulement** : un recall observé de 100 % reste compatible avec un recall réel de 93 %.
- **La comparaison est favorable au LLM.** Le SVM évalué ici n'a été entraîné que sur 200 articles. La validation croisée sur les 397 articles de développement est plus équitable : le LLM y élimine 15 points de plus à l'objectif de 95 % et 14 points de plus à 98 % ([rapport](../../analysis/llm_screening/rapport.md)).
- **Les seuils du SVM B sont restés figés.** Recalculés avec les labels corrigés, ils seraient un peu plus hauts (−0.427 et −0.919), et le SVM éliminerait un peu plus d'articles. Ils se placent entre des seuils déjà dans le tableau : le SVM resterait à 29 % d'éliminés au plus, contre 32 % et 42 % pour le LLM.

## Fichiers

- SVM, dans ce dossier : `final_test_results.csv`, `final_test_paired_B_minus_A.csv`, `final_test_recall_exact_ci.csv`, `final_test_scores.csv`, `config.json`.
- Modèle SVM : [svm_final_B.joblib](../models/svm_final_B.joblib), seuils dans [svm_final_B.json](../models/svm_final_B.json).
- LLM : [results/llm_screening/final_test/](../llm_screening/final_test/), seuils dans [frozen_thresholds.json](../llm_screening/frozen_thresholds.json).
