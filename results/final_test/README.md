# Test final indépendant : configurations A et B

**Évaluation unique**, sur 100 articles du test final dont 50 éligibles. Le modèle et les seuils ont été figés avant la lecture du test (`src/final_test.py`, étape `freeze`). Ils ne doivent plus être modifiés.

## Modèle final (configuration B)
- **Modèle** : le SVM original (TF-IDF titre + abstract + affiliations + MeSH, + handcrafted features), entraîné sur les 200 articles d'origine et inchangé.
- **Seuils** : recalculés sur les 197 nouveaux articles de développement. Le seuil principal correspond à l'objectif de 98 % de recall, l'alternative à l'objectif de 95 %.
- **Bundle** : [results/models/svm_final_B.joblib](../models/svm_final_B.joblib), avec les seuils dans [svm_final_B.json](../models/svm_final_B.json).

| Configuration | Objectif | Seuil (decision_function) |
|---|---|---|
| **B (principal)** | 98 % | −1.064 |
| B (alternative) | 95 % | −0.596 |
| A (référence) | 98 % | −0.504 |
| A (référence) | 95 % | −0.351 |

## Résultats
Les intervalles à 95 % sont des bootstraps percentiles sur les articles de test (5000 tirages). Pour le recall et les faux négatifs, les intervalles sont exacts (Clopper-Pearson), parce que le bootstrap dégénère quand le recall vaut 100 %. La PR-AUC ne dépend pas du seuil : elle est identique pour A et B.

| Configuration | PR-AUC | Accuracy | Precision | Recall | F2 | Éliminés | Faux négatifs / 50 |
|---|---|---|---|---|---|---|---|
| **B, 98 % (principal)** | 0.745 [0.62 ; 0.89] | 0.59 [0.49 ; 0.69] | 0.55 [0.45 ; 0.65] | **1.00** [0.93 ; 1.00] | 0.86 [0.80 ; 0.90] | 9 % [4 ; 15] | **0** [0 ; 3.6] |
| B, 95 % (alternative) | 0.745 | 0.68 [0.59 ; 0.77] | 0.61 [0.51 ; 0.72] | 0.98 [0.89 ; 1.00] | 0.88 [0.82 ; 0.92] | 20 % [12 ; 28] | 1 [0 ; 5.3] |
| A, 98 % | 0.745 | 0.70 [0.61 ; 0.79] | 0.63 [0.52 ; 0.73] | 0.98 [0.89 ; 1.00] | 0.88 [0.83 ; 0.93] | 22 % [14 ; 30] | 1 [0 ; 5.3] |
| A, 95 % | 0.745 | 0.73 [0.64 ; 0.81] | 0.66 [0.55 ; 0.77] | 0.94 [0.84 ; 0.99] | 0.87 [0.80 ; 0.92] | 29 % [20 ; 38] | 3 [0.6 ; 8.3] |

### Différences appariées B − A (bootstrap apparié)
| Objectif | Recall | Éliminés | Faux négatifs |
|---|---|---|---|
| 98 % | +2 pts [0 ; +6.7] | −13 pts [−20 ; −7] | −1 [−3 ; 0] |
| 95 % | +4 pts [0 ; +10] | −9 pts [−15 ; −4] | −2 [−5 ; 0] |

## Lecture
- **Observation : B tient ses objectifs de recall sur le test** (100 % pour l'objectif de 98 %, 98 % pour l'objectif de 95 %), alors que A, à 95 %, n'atteint que 94 %. Cela confirme le diagnostic du développement : sur des articles nouveaux, les seuils d'origine sont trop hauts.
- **Observation : au seuil principal, B n'élimine que 9 % des articles**, contre environ 16 % attendus en développement. Le seuil à 98 % dépend du 2ᵉ éligible le moins bien noté parmi 98 : il est sensible à un seul article mal noté.
- **Observation : la PR-AUC du test (0.745) est inférieure à celle du développement** (0.79–0.81 sur les nouveaux articles). Avec 100 articles, l'intervalle est large ([0.62 ; 0.89]).
- **Conséquence** : sur ce test, l'alternative à 95 % élimine 2 fois plus d'articles (20 %) pour 1 faux négatif. Ce constat ne doit pas servir à changer de seuil après coup : le choix a été fait avant le test, et le changer maintenant annulerait l'indépendance de cette évaluation.

Fichiers : `final_test_results.csv`, `final_test_paired_B_minus_A.csv`, `final_test_recall_exact_ci.csv`, `final_test_scores.csv`, `config.json`.
