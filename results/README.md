# Quels résultats utilisent quels articles ?

Les labels définitifs (500 articles) ont été intégrés le 14 décembre 2026. Tous les résultats n'ont pas pu être recalculés : **ne pas comparer un chiffre du premier groupe avec un chiffre du second.**

| Groupe | Articles | Fichiers |
|---|---|---|
| **À jour** | 397 articles de développement, labels définitifs | `nb_tfidf*`, `logreg_tfidf*`, `svm_tfidf*`, `rf_tfidf*` (sauf les `*_recall_targets.csv`), `ablation_svm_features*`, `lc500_*`, `finalisation_screening/` (les 197 nouveaux articles), `llm_screening/` |
| **Test final** | 100 articles, labels définitifs, utilisés deux fois | `final_test/`, `llm_screening/final_test/` |
| **Anciens, non recalculés** | 200 articles d'origine | `*_specter2*`, `results_setfit_minilm/`, `comparison_*`, `oof_scores_title_abstract.csv`, `<modèle>_recall_targets.csv` |

- Pour comparer tous les modèles sur les mêmes 200 articles, SPECTER2 et SetFit compris, les anciens tableaux TF-IDF sont dans le commit `cab90ec`.
- SPECTER2 et SetFit demandent des bibliothèques et des calculs absents de l'environnement actuel.
- Trois articles ajoutés en dernier (41806444, 25194897, 38781369) ne sont ni dans le développement ni dans le test : rôle `extra` dans `data/split_500.csv`.
