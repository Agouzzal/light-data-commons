# Screening zero-shot par LLM (Claude Haiku 5.5) comparé au SVM

> ## Mise à jour du 14 décembre 2026 : labels corrigés
>
> Quatre labels sont passés de non éligible à éligible : 3 en développement (30271802, 42506614, 40382429) et 1 dans le test (34643959). Ils ont été corrigés à partir des règles écrites et des DataCards du laboratoire, pas à partir des réponses du LLM. Tout a été recalculé avec les réponses déjà enregistrées, sans nouvel appel.
>
> **Les chiffres de cet encadré remplacent ceux des sections suivantes**, qui datent d'avant la correction. Les fichiers de `results/llm_screening/` contiennent les nouveaux chiffres. Les conclusions ne changent pas, et les seuils du LLM restent les mêmes (0.20 pour 95 %, 0.05 pour 98 %).
>
> **Validation croisée** (397 articles, dont 203 éligibles, moyenne sur 10 seeds) :
>
> | Objectif | Modèle | Recall atteint | Precision | Éliminés | Éligibles manqués / 203 |
> |---|---|---|---|---|---|
> | 95 % | **LLM** | 0.960 | 0.87 | **43.4 %** | 8.2 |
> | | SVM | 0.948 | 0.68 | 28.2 % | 10.5 |
> | 98 % | **LLM** | 0.980 | 0.75 | **33.2 %** | 4.1 |
> | | SVM | 0.975 | 0.62 | 19.3 % | 5.1 |
>
> PR-AUC : 0.923 pour le LLM, 0.870 pour le SVM. Le LLM élimine plus d'articles dans 10 seeds sur 10 : +15 points à 95 % et +14 points à 98 %. Avec sa décision binaire (champ `eligible`), il manque 53 éligibles sur 203 : il faut utiliser le score.
>
> **Second passage du LLM** : 44.1 % d'éliminés et 10.3 éligibles manqués à 95 % ; 30.9 % et 3.4 à 98 %.
>
> **Test final** (100 articles, dont 51 éligibles) :
>
> | Objectif | Modèle | Éligibles manqués / 51 | Éliminés | Precision |
> |---|---|---|---|---|
> | 95 % | **LLM** | 2 | **42 %** | 0.84 |
> | | SVM B | 1 | 20 % | 0.63 |
> | 98 % | **LLM** | 0 | **32 %** | 0.75 |
> | | SVM B | 0 | 9 % | 0.56 |
>
> Tableau complet avec les intervalles : [results/final_test/README.md](../../results/final_test/README.md). Le test a été utilisé deux fois (SVM, puis LLM).
>
> **Le choix entre les deux seuils reste à faire par l'équipe.** La section 9 recommandait 98 % avant cette mise à jour.

**Question.** Un LLM en zero-shot améliore-t-il le screening par rapport au SVM actuel, une fois pris en compte le coût d'inférence et la charge de travail économisée ?

**Réponse courte.** Oui, nettement, à condition d'utiliser son **score d'éligibilité avec un seuil calibré**, et non sa décision binaire.
- Aux objectifs de recall de 90 à 98 %, le LLM élimine **13 à 16 points d'articles en plus** que le SVM, avec autant ou moins d'éligibles manqués, dans 10 seeds sur 10.
- Le gain se retrouve sur le lot d'origine comme sur le nouveau lot.
- Le coût mesuré est de **0,00036 $ par article**, soit environ 56 $ pour les 311 000 articles du Filter B en Batch API.

**Mise à jour : test final et variabilité (sections 7 et 8).**
- **Test final.** Sur les 100 articles, évalués une seule fois avec des seuils figés au préalable, le LLM au seuil principal (objectif 98 %) **ne manque aucun éligible et élimine 32 % des articles**. Le SVM B, dans les mêmes conditions, n'en élimine que 9 % (+23 points pour le LLM, IC 95 % [+15 ; +32]).
- **Variabilité.** D'un passage à l'autre, la décision du LLM change pour 6 % des articles. La conclusion de la comparaison avec le SVM, elle, reste la même.

## 1. Mise en place

- **Modèle** : `claude-haiku-5-5`, avec une profondeur de réflexion minimale (`effort: low`). C'est le modèle le moins cher de la gamme actuelle (0,10 $ par million de tokens en entrée, 0,50 $ en sortie). La tâche est une classification courte à critères explicites, qui ne justifie pas un modèle plus lourd.
- **Entrée** : la même que celle du SVM (titre, abstract, affiliations, MeSH).
- **Prompt** : il reprend les critères de `data/ANNOTATION_RULES.md` (santé humaine, collecte dans un pays LMIC, nouveau dataset), **sans aucun exemple annoté**, et sans le critère de disponibilité des données.
- **Réponse imposée par un schéma JSON** : pour chaque critère, une décision (« yes », « no » ou « uncertain ») et une justification courte ; les pays de collecte ; une décision globale `eligible` ; et un `eligibility_score` entre 0 et 1.
- **Données** : les 397 articles de développement seulement. **Les 100 articles du test final ne sont jamais chargés.**
- **Le prompt n'a pas été ajusté** après avoir vu les résultats. L'analyse principale repose sur un premier passage ; un second passage identique sert à mesurer la variabilité (§ 8).
- **Réponses brutes** : enregistrées dans `results/llm_screening/raw/<pmid>.json`, jamais redemandées. Il y a eu 397 appels réussis, aucun échec de lecture du JSON, aucune troncature.

**Protocole de comparaison** : CV stratifiée 5 folds × 10 seeds sur les 397 articles.
- **SVM** (TF-IDF + affiliations + MeSH + handcrafted, hyperparamètres fixes) : entraîné sur les folds d'entraînement. Ses seuils sont choisis sur une OOF interne en 3 folds.
- **LLM** : rien n'est entraîné. Ses seuils sont choisis sur ses scores des folds d'entraînement, qui servent de folds de calibration.
- **Évaluation** : les deux modèles sont évalués sur le même fold d'évaluation. Les valeurs sont réunies par seed, puis moyennées sur les 10 seeds.
- **Décisions par défaut** : `decision_function ≥ 0` pour le SVM, le champ `eligible` pour le LLM.
- **Définition du WSS** (travail économisé par rapport à une lecture exhaustive) : WSS = proportion d'articles éliminés − (1 − recall).

## 2. Résultats

### 2.1 Décisions par défaut (397 articles, dont 200 éligibles)
| | Accuracy | Precision | Recall | F1 | F2 | PR-AUC | Faux négatifs |
|---|---|---|---|---|---|---|---|
| LLM (champ `eligible`) | **0.831** | **0.908** | 0.740 | **0.815** | 0.768 | **0.907** | 52 |
| SVM (OOF) | 0.781 | 0.752 | **0.843** | 0.795 | **0.823** | 0.879 | 31 |

La décision binaire du LLM est trop stricte pour du screening (recall de 0.74). La cause est l'application stricte du critère LMIC (voir § 3.2).

### 2.2 Objectifs de recall (seuils choisis sur les folds de calibration)
| Objectif | Modèle | Recall atteint | Precision | Éliminés | WSS | Éligibles manqués / 200 |
|---|---|---|---|---|---|---|
| 90 % | **LLM** | 0.930 | **0.88** | **46.6 %** | **0.40** | 14.0 |
| | SVM | 0.901 | 0.71 | 36.1 % | 0.26 | 19.8 |
| 95 % | **LLM** | 0.959 | **0.85** | **43.4 %** | **0.39** | 8.1 |
| | SVM | 0.949 | 0.66 | 27.8 % | 0.23 | 10.1 |
| 98 % | **LLM** | 0.979 | **0.73** | **32.7 %** | **0.31** | 4.2 |
| | SVM | 0.980 | 0.61 | 18.5 % | 0.17 | 4.0 |

**Différences appariées LLM − SVM** (10 seeds) :
- **Éliminés** : +10.5, +15.6 et +14.2 points aux objectifs de 90, 95 et 98 %. Le LLM fait mieux dans 10 seeds sur 10, avec au minimum +7 points.
- **WSS** : +0.13 à +0.17, mieux dans 10 seeds sur 10.
- **Éligibles manqués** : −5.8, −2.0 et +0.2. À 98 %, la différence n'est pas significative.

**Variabilité** : l'écart-type entre seeds est d'environ 1 à 2 points pour le SVM et quasi nul pour le LLM. Ses scores n'ont que 24 valeurs distinctes : les seuils tombent toujours sur les mêmes valeurs. Cet écart-type ne capture pas la variabilité propre du LLM (deux appels peuvent répondre différemment) : elle est mesurée à part, sur un second passage (§ 8).

### 2.3 Par lot d'annotation (le seuil est toujours choisi sur les folds de calibration)
| Lot | Objectif | LLM : éliminés / manqués | SVM : éliminés / manqués |
|---|---|---|---|
| Original (200 articles) | 95 % | 46.0 % / 2.1 | 28.3 % / 2.9 |
| | 98 % | 34.2 % / 1.0 | 18.0 % / 0.0 |
| Nouveau (197 articles) | 95 % | 40.7 % / 6.0 | 27.2 % / 7.2 |
| | 98 % | 31.1 % / 3.2 | 18.9 % / 4.0 |

En PR-AUC, le LLM est meilleur sur le lot d'origine (0.948 contre 0.902), mais à égalité sur le nouveau lot (0.867 contre 0.877). **Sur le filtrage en revanche, son avantage tient sur les deux lots** : +12 à +18 points d'éliminés, sans plus d'éligibles manqués.

### 2.4 Le score est-il calibré ? Non.
| Score déclaré | Articles | Taux d'éligibles observé |
|---|---|---|
| [0 ; 0.1) | 151 | 3 % |
| [0.1 ; 0.3) | 34 | 26 % |
| [0.3 ; 0.5) | 33 | **70 %** |
| [0.5 ; 0.7) | 21 | **95 %** |
| [0.7 ; 0.9) | 77 | 90 % |
| [0.9 ; 1] | 81 | 91 % |

Le score de Brier est de 0.101. Le classement est bon, mais **les valeurs ne sont pas des probabilités** : le LLM sous-estime fortement les articles à score moyen (de 0.3 à 0.7). Il ne faut donc jamais utiliser 0.5 comme seuil, mais un seuil calibré sur des données annotées, comme ici.

### 2.5 Coût et temps (mesurés)
| | Valeur |
|---|---|
| Tokens d'entrée par article (moyenne) | 2 352 (le schéma JSON et les consignes en représentent environ 1 000) |
| Tokens de sortie par article (moyenne / 95ᵉ percentile) | 252 / 319 |
| **Coût réel** | **0,143 $ pour 397 articles, soit 0,00036 $ par article** (plus 0,007 $ pour le pilote, inclus dans les 397) |
| Latence par appel (moyenne / 95ᵉ percentile) | 2,1 s / 2,6 s |
| Débit mesuré (8 appels en parallèle) | 3,8 articles/s |
| **Filter B (311 195 articles)**, appels en direct | ~112 $, ~23 h à ce débit |
| **Filter B en Batch API (−50 %)** | **~56 $**, résultats en général en moins de 24 h |

À ajouter : la récupération des métadonnées PubMed, déjà prévue pour le SVM. Le SVM, lui, coûte pratiquement zéro à l'inférence.

## 3. Analyse

### 3.1 Faux positifs et faux négatifs (seed 0)
| Point de fonctionnement | FN SVM | FN LLM | FN communs | FP SVM | FP LLM | FP communs |
|---|---|---|---|---|---|---|
| Par défaut | 30 | 52 | 15 | 54 | 15 | 11 |
| Objectif 90 % | 17 | 14 | 5 | 70 | 26 | 24 |
| Objectif 95 % | 10 | 8 | **2** | 92 | 33 | 29 |
| Objectif 98 % | 4 | 4 | 1 | 132 | 67 | 61 |

- **Observation : les faux positifs du LLM sont presque un sous-ensemble de ceux du SVM.** À 95 %, 29 des 33 FP du LLM sont aussi des FP du SVM. Le SVM garde en plus environ 60 articles non éligibles que le LLM écarte correctement.
- **Observation : les faux négatifs sont surtout distincts.** À 95 %, seuls 2 éligibles sont manqués par les deux modèles, sur 8 pour le LLM et 10 pour le SVM.

### 3.2 Critère par critère
Les éligibles remplissent les 3 critères. Pour les non-éligibles, le commentaire d'annotation nomme le critère en échec (c'est le cas pour 191 des 197).

| Critère | Éligibles où le LLM ne répond pas « yes » | Non-éligibles en échec sur ce critère, détectés par le LLM |
|---|---|---|
| Santé humaine | 7 / 200 (3.5 %) | 39 / 48 (81 %) |
| LMIC | **51 / 200 (25.5 %)**, dont 47 « uncertain » | 51 / 57 (89 %) |
| Nouveau dataset | 12 / 200 (6 %) | 107 / 118 (91 %) |

- **Ce que le LLM comprend bien** : le critère « nouveau dataset ». Il repère 91 % des réutilisations de bases publiques (GEO, TCGA, registres…) et se trompe rarement sur les éligibles. Il comprend aussi bien le critère « santé humaine ».
- **Ce qu'il comprend moins bien : le critère LMIC, mais c'est surtout un désaccord de règle.** Pour 47 éligibles, il répond « uncertain » parce que le pays de collecte ne se déduit que des affiliations, typiquement une étude monocentrique dans l'hôpital des auteurs en Chine ou en Turquie. Il applique alors à la lettre « affiliations ne comptent pas » et « pays non confirmé → non ». **Les annotateurs, eux, ont accepté ces articles.**
- **Hypothèse** : la règle écrite ne décrit pas la pratique d'annotation réelle (le lieu de collecte est implicite quand l'étude se fait dans l'hôpital des auteurs).
- **Conséquence** : sa décision binaire perd 25 % des éligibles. Mais son score reste intermédiaire pour ces articles (médiane 0.45, contre 0.85 pour les autres éligibles), si bien qu'un seuil calibré les récupère.
- **Le LLM détecte moins bien les échecs « santé humaine »** (81 %), par exemple des études sur des équipements ou des systèmes.

### 3.3 Complémentarité et pipeline hybride (non implémenté)
| Objectif 95 % (seed 0) | Éligibles manqués | Éliminés |
|---|---|---|
| LLM seul | 8 | 43 % |
| SVM seul | 10 | 28 % |
| On garde si l'un des deux garde (OU) | 2 | 26 % |
| On garde seulement si les deux gardent (ET) | 16 | 46 % |

- **Les règles simples n'apportent rien.** « OU » récupère des éligibles mais élimine moins que le SVM seul. « ET » élimine à peine plus que le LLM seul, en manquant 2 fois plus d'éligibles.
- **Hypothèse** : comme les faux négatifs sont surtout distincts, une **combinaison des scores** (par exemple la moyenne des rangs ou une régression logistique sur les deux scores, apprise et calibrée en CV) pourrait réduire les éligibles manqués sans perdre en élimination. Ce n'est pas testé.
- **Le SVM comme pré-filtre devant le LLM n'est pas intéressant économiquement.** Le LLM ne coûte qu'environ 56 $ pour tout le Filter B, et un pré-filtre ajouterait ses propres faux négatifs.

### 3.4 Le gain justifie-t-il le coût ?
- **Oui, largement.** À l'objectif de 95 %, le LLM élimine environ 43 % des articles contre 28 % pour le SVM. Sur 311 000 articles, cela fait **environ 48 000 articles de moins à lire**, pour environ 56 $ d'inférence et sans éligibles manqués en plus.
- À l'objectif de 98 %, l'écart est d'environ +14 points, soit environ 44 000 articles.

## 4. Observations, hypothèses, conclusions

**Observations**
- Le LLM zero-shot classe mieux que le SVM (PR-AUC 0.907 contre 0.879) et élimine 13 à 16 points de plus aux objectifs de recall, dans 10 seeds sur 10 et sur les deux lots.
- Sa décision binaire est trop stricte (recall 0.74), à cause du critère LMIC.
- Son score n'est pas calibré, mais il ordonne bien les articles.

**Hypothèses**
- Le désaccord sur le critère LMIC vient d'une règle écrite plus stricte que la pratique d'annotation.
- Une combinaison calibrée des scores du SVM et du LLM pourrait réduire les faux négatifs.

**Conclusions**
- Pour le screening, le LLM utilisé avec un seuil calibré **surpasse le SVM** sur l'objectif prioritaire : éliminer plus d'articles à recall élevé.
- Le coût (environ 56 $ pour le Filter B) est négligeable face à la charge de travail économisée.

## 5. Limites
- **Variabilité propre du LLM** : environ 6 % des décisions changent d'un passage à l'autre (§ 8). Elle ne change pas la conclusion, mais elle rend non interprétables les écarts de 1 à 2 éligibles manqués.
- **Effectifs** : 397 articles, et des écarts de 1 à 2 éligibles manqués ne sont pas interprétables.
- **Seuils discrets** : les scores n'ont que 24 valeurs distinctes. Un seuil peut changer brutalement le nombre d'articles éliminés.
- **Mise en œuvre** : les seuils ne sont valables que pour ce prompt, ce modèle et cette configuration. Tout changement oblige à recalibrer.
- **Mémoire du modèle** : le LLM a pu voir certains de ces articles pendant son entraînement, mais pas nos labels. Le risque est faible.
- **Test final utilisé deux fois.** Les 100 articles du test ont servi une fois pour le SVM B, puis une fois pour le LLM (§ 7). Ils ne peuvent plus servir à valider une nouvelle modification. Avec 50 éligibles, les intervalles restent larges.
- **Prompt non optimisé** : c'est voulu, pour éviter de l'ajuster sur les données de développement. Clarifier la règle LMIC modifierait les résultats, et devrait être validé sur des données que le prompt n'a jamais vues.

## 6. Recommandations (avant le test final, conservées pour mémoire ; les étapes 2 et 3 sont faites, voir § 7 à 9)
1. **Retenir le LLM avec un seuil calibré comme candidat principal du screening**, à la place du SVM. On utilise le score, pas la décision binaire, avec un seuil fixé à 95 % ou 98 % sur les 397 articles de développement.
2. **Avant toute décision définitive, l'évaluer une seule fois sur les 100 articles du test final**, à côté du SVM B, avec un seuil figé au préalable. Coût : environ 0,04 $.
3. **Mesurer la variabilité propre du LLM**, en relançant un sous-ensemble d'articles (environ 0,15 $ pour tout refaire).
4. **Clarifier avec ton binôme et les annotateurs la règle LMIC pour les études monocentriques** (pays déduit de l'hôpital des auteurs), puis l'écrire dans `ANNOTATION_RULES.md` avant toute modification du prompt.
5. **Pour le Filter B, utiliser le Batch API** (~56 $) et garder le cache des réponses brutes.
6. **Pipeline hybride** : à tester plus tard (combinaison des scores en CV), seulement si le gain sur les éligibles manqués est le but.

## Fichiers
- Scripts :
  - [src/llm_screening.py](../../src/llm_screening.py) : estimation, appels, cache ;
  - [src/llm_screening_eval.py](../../src/llm_screening_eval.py) : évaluation, sans appel ;
  - [src/llm_screening_by_batch.py](../../src/llm_screening_by_batch.py) : analyse par lot.
- Résultats ([results/llm_screening/](../../results/llm_screening/)) :
  - `raw/` : 397 réponses brutes ;
  - `summary.csv`, `cv_per_seed.csv`, `paired_llm_minus_svm.csv` ;
  - `calibration.csv`, `criteria.csv`, `error_overlap_seed0.csv`, `by_batch.csv` ;
  - `per_paper.csv` : décisions et justifications du LLM, score SVM ;
  - `cost.csv`, `budget_estimate.csv`, `run_log_*.json`.
- Reproduire sans aucun coût (réponses en cache) : `python -m src.llm_screening_eval`.

## 7. Test final indépendant (100 articles, dont 50 éligibles, une seule évaluation)

**Les seuils du LLM ont été figés avant d'appeler le LLM sur le test.** Ils sont calculés sur ses scores des 397 articles de développement (premier passage), avec la règle habituelle. Ils sont enregistrés dans `results/llm_screening/frozen_thresholds.json` :
- objectif de 98 %, principal comme pour le SVM : score ≥ **0.05** ;
- objectif de 95 % : score ≥ 0.20 ;
- objectif de 90 % : score ≥ 0.30.

Le SVM B est repris tel quel : même modèle, mêmes seuils et mêmes scores que dans `results/final_test/`. Les intervalles à 95 % sont des bootstraps percentiles (5000 tirages). Pour le recall et les faux négatifs, ce sont des intervalles exacts (Clopper-Pearson).

| Configuration | PR-AUC | Accuracy | Precision | Recall | F1 | F2 | Éliminés | WSS | FN / 50 | FP |
|---|---|---|---|---|---|---|---|---|---|---|
| **LLM, 98 % (principal)** | **0.896** [0.80 ; 0.98] | 0.82 [0.74 ; 0.89] | 0.74 [0.63 ; 0.84] | **1.00** [0.93 ; 1.00] | 0.85 | **0.93** [0.90 ; 0.96] | **32 %** [23 ; 41] | 0.32 | **0** [0 ; 3.6] | 18 |
| LLM, 95 % | 0.896 | 0.88 [0.81 ; 0.94] | 0.83 [0.73 ; 0.92] | 0.96 [0.86 ; 1.00] | 0.89 | 0.93 | 42 % [32 ; 51] | 0.38 | 2 [0.2 ; 6.9] | 10 |
| SVM B, 98 % | 0.745 [0.62 ; 0.89] | 0.59 | 0.55 | 1.00 [0.93 ; 1.00] | 0.71 | 0.86 | 9 % [4 ; 15] | 0.09 | 0 [0 ; 3.6] | 41 |
| SVM B, 95 % | 0.745 | 0.68 | 0.61 | 0.98 [0.89 ; 1.00] | 0.75 | 0.88 | 20 % [12 ; 28] | 0.18 | 1 [0 ; 5.3] | 31 |
| LLM, champ `eligible` (référence) | – | 0.83 | 0.88 | 0.76 | 0.82 | 0.78 | 57 % | 0.33 | 12 | 5 |

**Différences appariées LLM − SVM B** (bootstrap apparié) :
- **Objectif 98 %** : +23 points d'éliminés [+15 ; +32], 0 éligible manqué de différence, +19 points de précision [+12 ; +26].
- **Objectif 95 %** : +22 points d'éliminés [+13 ; +31], +1 éligible manqué [−2 ; +4].
- **PR-AUC** : +0.15 [+0.005 ; +0.28].

**Observations**
- Sur ce test, le LLM au seuil principal tient le recall visé (aucun éligible manqué) et élimine environ 3,5 fois plus d'articles que le SVM B.
- Le gain est du même ordre que celui mesuré en développement (+14 points à 98 %), et même plus grand sur ce test.
- La décision binaire du LLM manque 12 éligibles sur 50 : cela confirme qu'il faut passer par le score.
- Coût de l'inférence sur le test : 0,036 $.
- **Rien n'a été modifié après cette évaluation.**

## 8. Variabilité propre du LLM (deux passages identiques sur les 397 articles)

| Élément | Accord | Kappa de Cohen | Articles qui changent |
|---|---|---|---|
| Décision globale `eligible` | 94.2 % | 0.88 | 23 |
| Santé humaine | 97.5 % | 0.92 | 10 |
| LMIC | 92.4 % | 0.88 | 30 |
| Nouveau dataset | 94.7 % | 0.89 | 21 |
| Article retenu au seuil de 98 % (≥ 0.05) | 96.2 % | 0.91 | 15, dont **1 éligible** |
| Article retenu au seuil de 95 % (≥ 0.20) | 96.5 % | 0.93 | 14, dont 8 éligibles |

**Stabilité des scores** :
- corrélation de Spearman entre les deux passages : 0.957 ;
- 51 % des scores sont strictement identiques ;
- l'écart moyen est de 0.046, et 7 % des articles varient de 0.2 ou plus.

**Comparaison avec le SVM refaite avec les scores du 2ᵉ passage** (même protocole de CV) :

| | Passage 1 | Passage 2 | SVM |
|---|---|---|---|
| PR-AUC | 0.907 | 0.920 | 0.879 |
| Éliminés / éligibles manqués à l'objectif 90 % | 46.6 % / 14.0 | 48.5 % / 19.2 | 36.1 % / 19.8 |
| Éliminés / éligibles manqués à l'objectif 95 % | 43.4 % / 8.1 | 44.1 % / 10.4 | 27.8 % / 10.1 |
| Éliminés / éligibles manqués à l'objectif 98 % | 32.7 % / 4.2 | 31.1 % / 3.5 | 18.5 % / 4.0 |

**Observations**
- La variabilité d'un passage à l'autre n'est pas nulle : environ 6 % des décisions changent, surtout sur le critère LMIC.
- Mais l'avantage sur le SVM se maintient : +13 à +16 points d'éliminés à recall comparable.
- Au seuil principal (98 %), un seul éligible change de côté entre les deux passages.
- À l'objectif de 90 %, le 2ᵉ passage manque plus d'éligibles (19 contre 14). C'est la preuve que la marge de 1 à 2 éligibles d'un passage à l'autre n'est pas interprétable.

**Hypothèse non testée** : faire la moyenne des scores de plusieurs passages stabiliserait le classement, mais doublerait le coût (environ 112 $ en Batch API pour le Filter B).

## 9. Recommandation finale (mise à jour)
1. **Adopter le LLM (Claude Haiku 5.5, zero-shot) avec le seuil figé de 0.05 (objectif 98 %) comme filtre de screening**, à la place du SVM B. Garder 0.20 (objectif 95 %) comme alternative, si l'on accepte de manquer quelques éligibles pour réduire davantage la lecture.
   - Sur le test indépendant, ce seuil donne un recall de 100 % [93 ; 100] et 32 % d'articles éliminés, contre 9 % pour le SVM B.
2. **Garder le prompt, le modèle et le seuil inchangés.** Toute modification oblige à recalibrer le seuil sur les articles de développement, puis à le revalider sur des données neuves : le test final a maintenant été utilisé.
3. **Pour le Filter B**, utiliser le Batch API (environ 56 $) et prévoir un contrôle par échantillonnage : annoter quelques articles écartés, pour vérifier que le recall tient sur la population réelle.
4. **Toujours à faire, de votre côté** : clarifier la règle LMIC pour les études monocentriques (pays déduit de l'hôpital des auteurs), avec ton binôme et les annotateurs.

**Le test final a maintenant servi deux fois** (SVM B, puis LLM). Toute modification du prompt, du modèle ou du seuil devra être validée sur de nouvelles données annotées.

**Coût total des appels API de cette étude : 0,32 $**
- 0,143 $ pour les 397 articles de développement (pilote de 20 articles inclus) ;
- 0,036 $ pour les 100 articles du test final ;
- 0,143 $ pour le second passage sur les 397 articles de développement.

Fichiers ajoutés :
- scripts : [src/llm_final_test.py](../../src/llm_final_test.py) (gel des seuils puis évaluation) et [src/llm_variability.py](../../src/llm_variability.py) ;
- seuils figés : `results/llm_screening/frozen_thresholds.json` ;
- test final : `results/llm_screening/final_test/` et les réponses brutes dans `raw_test/` ;
- variabilité : `results/llm_screening/raw_rep2/` et `variability_*.csv`.
