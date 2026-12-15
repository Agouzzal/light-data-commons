# Rapport consolidé : du screening à la disponibilité des données

État au 15 décembre 2026. Tous les chiffres utilisent les labels corrigés le 14 décembre (4 labels de screening, et l'annotation vérifiée de la partie 2). Chaque chiffre donne son dénominateur et son fichier source. Les fichiers `data/filter_b/…` ne sont pas versionnés (ils sont dans le zip du Drive).

Pour rédiger ce rapport, aucune expérience ML ni aucun appel API n'a été relancé, et aucune annotation n'a été modifiée.

## 0. Vue d'ensemble

| Étape | Entrée | Sortie | Source |
|---|---|---|---|
| Corpus Filter B | requête PubMed figée | **311 196** PMIDs | `data/filter_b/collect.json` |
| Screening LLM (seuil 0.05, objectif recall 98 %) | 311 196 | **211 497 gardés**, 99 636 exclus, 63 non screenés (gardés) | `data/filter_b/export/summary.json` |
| Corpus conservé | 211 497 + 63 | **211 560** | `availability/availability_final_filter_b.csv` |
| Texte intégral | 211 560 | **132 288** avec texte | `availability/availability_summary.json` |
| Déclaration de disponibilité trouvée | 132 288 | **91 314** | `availability/availability_classified_filter_b.csv` |
| Décision opérationnelle | 211 560 | public 32 255 · non-public 52 595 · unknown 126 710 | `availability/availability_summary.json` |

## 1. Annotations

| Jeu | Taille | Composition | Source |
|---|---|---|---|
| Screening (labels définitifs) | 500 | développement 397 (203 éligibles / 194 non) ; test final 100 (51 / 49) ; extra 3 (non éligibles, hors analyses) | `data/split_500.csv` |
| Raisons de rejet par critère | 500 | 10 / 500 marqués incertains | `data/labels_reasons.csv` |
| Corrections du 14/12 | 4 / 500 | passés à éligible : 3 en développement (30271802, 42506614, 40382429), 1 en test (34643959) | `analysis/llm_screening/rapport.md` |
| Disponibilité, 1ʳᵉ annotation | 110 | 40 pour construire les règles, 70 pour les tester | `data/availability_annotation.csv` |
| Disponibilité, échantillon vérifié | 100 | tirage stratifié par catégorie prédite parmi les 132 288 articles avec texte : 15 par grande catégorie, 10 par petite | `data/annotation_partie2_verifiee.xlsx`, poids dans `availability/audit_partage100/predictions.csv` |
| Audit des suppléments | 100 | tirage stratifié par priorité ; **pas encore annoté** (colonne `dataset` vide 100 / 100) | `availability/audit100/annotation.csv` |

**À savoir sur l'échantillon vérifié** : les 100 annotations sont marquées « ChatGPT + vérif. ». Elles ont été pré-remplies par ChatGPT puis vérifiées par un humain. Sur 100 :
- 73 ont été confirmées telles quelles (58 avec un passage, 15 sans déclaration) ;
- 22 ont été complétées ou corrigées (21 passages complétés, 1 passage ajouté) ;
- 2 ont vu leur catégorie corrigée ;
- 3 restent marquées « À TRANCHER ».

Ce n'est donc pas une annotation humaine indépendante.

## 2. Performances des modèles de screening

### 2.1 Modèles classiques (validation croisée sur les 397 articles de développement)

| Modèle (titre + abstract + affiliations + MeSH) | Recall | Precision | PR-AUC | Source |
|---|---|---|---|---|
| Naive Bayes TF-IDF | 0.86 | 0.71 | 0.84 | `results/nb_tfidf_tuned.csv` |
| Régression logistique TF-IDF | 0.81 | 0.75 | 0.86 | `results/logreg_tfidf_tuned.csv` |
| Random Forest TF-IDF | 0.83 | 0.71 | 0.82 | `results/rf_tfidf_tuned.csv` |
| **SVM TF-IDF + handcrafted** | 0.83 | 0.77 | **0.87** | `results/svm_tfidf_hand_tuned.csv` |

Les métriques sont au seuil par défaut. SPECTER2 et SetFit n'ont été évalués que sur les 200 premiers articles et ne sont pas comparables (`results/README.md`).

### 2.2 LLM zero-shot (Claude Haiku 5.5) contre SVM, sur le développement

Validation croisée 5 folds × 10 seeds sur 397 articles, dont 203 éligibles. Source : `results/llm_screening/summary.csv`.

| Objectif | Modèle | Recall | Éliminés | Éligibles manqués / 203 |
|---|---|---|---|---|
| 95 % | LLM | 0.960 | **43.4 %** | 8.2 |
| | SVM | 0.948 | 28.2 % | 10.5 |
| 98 % | LLM | 0.980 | **33.2 %** | 4.1 |
| | SVM | 0.975 | 19.3 % | 5.1 |

La PR-AUC est de 0.923 pour le LLM et de 0.870 pour le SVM. La décision binaire du LLM manque 53 éligibles sur 203 : on utilise donc son score avec un seuil calibré.

### 2.3 Test final (100 articles, dont 51 éligibles, utilisé deux fois)

Source : `results/final_test/README.md`.

| Modèle | Seuil | Éligibles manqués / 51 | Éliminés / 100 | PR-AUC |
|---|---|---|---|---|
| **LLM, objectif 98 % (retenu)** | 0.05 | **0** [0 ; 3.6] | **32** [23 ; 41] | 0.924 |
| LLM, objectif 95 % | 0.20 | 2 | 42 | 0.924 |
| SVM B, objectif 98 % | −1.064 | 0 | 9 | 0.755 |
| SVM B, objectif 95 % | −0.596 | 1 | 20 | 0.755 |

Un recall observé de 100 % sur 51 éligibles reste compatible avec un recall réel de 93 %.

### 2.4 Variabilité et critères

- **Variabilité** : sur deux passages identiques sur 397 articles, 15 articles (3.8 %) changent de côté au seuil 0.05, dont 1 éligible (`results/llm_screening/variability_agreement.csv`).
- **Échecs de critère détectés par le LLM** (réponse « no » ou « uncertain ») : 86 % pour « santé humaine » (38 / 44), 90 % pour LMIC (55 / 61) et 90 % pour « nouveau dataset » (111 / 123). Le dénominateur est le nombre d'articles annotés en échec sur ce critère (`results/llm_screening/criteria.csv`).
- **Faiblesse connue** : le critère LMIC est appliqué plus strictement que par les annotateurs. Le LLM ne répond pas « yes » sur LMIC pour 51 éligibles sur 203.

## 3. Screening du Filter B (311 196 articles)

Source : `data/filter_b/export/summary.json` et `screening_filter_b.csv`.

| | Nombre | Dénominateur |
|---|---|---|
| Réponses valides | 311 133 | 311 196 |
| Refus du modèle (`stop_reason: refusal`), abandonnés à ta demande | 47 | 311 196 |
| Sans abstract / sans métadonnées | 10 / 6 | 311 196 |
| **Gardés au seuil 0.05** | **211 497** (68.0 %) | 311 196 |
| Exclus | 99 636 (32.0 %) | 311 196 |
| Non screenés (63), **gardés par défaut** | 63 | 311 196 |
| Variante au seuil 0.20 : gardés / exclus | 173 736 / 137 397 | 311 196 |

Le taux d'exclusion (32.0 %) est conforme au test final (32 %) et au développement (33.2 %). **Le recall sur la population réelle n'a pas été vérifié** : aucun des 99 636 exclus n'a été relu.

## 4. Récupération des textes intégraux

Sources : `availability/run.log`, `progress.jsonl` et `availability_summary.json`.

| Statut | Nombre | Dénominateur |
|---|---|---|
| Sans PMCID (pas dans PubMed Central) | 71 331 (33.7 %) | 211 560 |
| PMCID mais pas de corps de texte chez NCBI | 7 941 (3.8 %) | 211 560 |
| **Texte intégral obtenu** | **132 288 (62.5 %)** | 211 560 |
| Erreurs réseau non résolues | 0 | 6 990 requêtes |

L'extraction réutilise sans modification la fonction `extract_statement` de ton binôme. Sur 9 articles comparés avec ses XML Europe PMC, la déclaration est identique (9 / 9). Le second passage de `extract_availability_details.py` retrouve la même déclaration pour 132 288 / 132 288 articles. Le complément Europe PMC pour les 7 941 sans corps de texte n'a pas été lancé.

## 5. Extraction (déclarations, repositories, identifiants)

Source : `availability/availability_details_filter_b.csv`. Le dénominateur est de 132 288 articles avec texte intégral.

| | Nombre |
|---|---|
| Déclaration trouvée : section dédiée / en-tête dans le texte / phrase isolée | 85 032 / 3 730 / 2 552, soit **91 314 (69.0 %)** |
| Aucune déclaration | 40 974 (31.0 %) |
| Repository nommé dans la déclaration / seulement ailleurs dans le texte | 6 603 / 5 176 |
| Identifiant de dataset (GEO, SRA, dbGaP…) dans la déclaration / ailleurs | 3 280 / 5 495 |
| DOI de données (Zenodo, Dryad, figshare…) dans la déclaration / ailleurs | 2 043 / 752 |
| Au moins un fichier supplémentaire | 56 813 |

## 6. Classification de la disponibilité

### 6.1 Couverture (point 1)

Le classificateur à règles (`src/availability_rules.py`, inchangé) **a été appliqué aux 211 560 articles conservés**. Une reclassification à partir des déclarations actuelles donne 0 différence sur 211 560 (`availability_classified_filter_b.csv`). Il n'y avait rien à compléter.

### 6.2 Distribution exacte (point 2)

Le dénominateur est de 211 560 articles conservés. Source : `availability/availability_summary.json`.

| Catégorie | Signification | Nombre | % |
|---|---|---|---|
| on_request | sur demande aux auteurs | 47 845 | 22.6 |
| in_paper | dans l'article ou ses suppléments | 17 948 | 8.5 |
| open | repository ou lien public cité dans la déclaration | 14 307 | 6.8 |
| restricted | accès soumis à approbation ou accord | 4 233 | 2.0 |
| other | déclaration trouvée, aucune règle ne s'applique | 4 312 | 2.0 |
| not_applicable | « aucun dataset généré » | 2 152 | 1.0 |
| not_available | ne peut pas être partagé | 517 | 0.2 |
| **not_mentioned** | **texte intégral, mais pas de déclaration** | **40 974** | **19.4** |
| **no_fulltext : sans PMCID** | **pas de texte intégral ouvert** | **71 331** | **33.7** |
| **no_fulltext : PMCID sans corps** | idem | **7 941** | **3.8** |

### 6.3 Qualité mesurée sur l'échantillon vérifié (100 articles, stratifié)

Source : `availability_summary.json`, champ `audit_verified_sample`, calculé à partir de `data/annotation_partie2_verifiee.xlsx`.

| Catégorie prédite | Échantillon | Catégorie juste | Décision opérationnelle juste |
|---|---|---|---|
| on_request | 15 | 12 (80 %) | 15 (100 %) |
| not_mentioned | 15 | 15 (100 %) | 15 |
| in_paper | 15 | 15 (100 %) | 15 |
| open | 15 | 14 (93 %) | 14 |
| restricted | 10 | 7 (70 %) | 9 |
| not_available | 10 | 7 (70 %) | 9 |
| not_applicable | 10 | 10 (100 %) | 10 |
| other | 10 | 0 (0 %) | 2 |

- **Exactitude pondérée de la décision opérationnelle** : **96.3 %** sur les 132 288 articles avec texte (pondération par la taille des strates).
- **Test de bout en bout du 15/12** (script de ton binôme, mêmes 100 articles) : passage retrouvé 97 / 100, catégorie juste 80 / 100 (`data/annotation_partie2_resultats_ncbi.xlsx`).
- **Estimation corrigée, avec IC à 95 %**, sur les 132 288 articles avec texte :
  - public 25.3 % [23.5 ; 27.2] ;
  - non-public 41.4 % [39.6 ; 43.3] ;
  - unknown 33.3 % [32.4 ; 34.1].
  - Les comptes bruts sont 24.4 %, 39.8 % et 35.9 %. L'écart vient surtout des 4 312 « other », qui ont presque tous une vraie catégorie.

### 6.4 Décision opérationnelle (point 3)

La nouvelle colonne `access_decision` s'ajoute à la catégorie détaillée, qui est conservée (`availability_category`) :

| Décision | Catégories | Nombre / 211 560 |
|---|---|---|
| **public** | open (14 307, `public_type = repository_or_link`) ; in_paper (17 948, `in_article_or_supplement`) | **32 255 (15.2 %)** |
| **non_public** | on_request, restricted, not_available | **52 595 (24.9 %)** |
| **unknown** | sans PMCID 71 331 ; not_mentioned 40 974 ; PMCID sans corps 7 941 ; other 4 312 ; not_applicable 2 152 | **126 710 (59.9 %)** |

- **not_applicable → unknown.** « Aucun dataset généré » contredit le screening (critère « nouveau dataset »). Ces cas sont à revoir, pas à classer.
- **Repositories cités hors de la déclaration.** Ils sont en colonne séparée (`repositories_fulltext_only`) et **ne rendent jamais un article public**.
- **Sources** : `availability/availability_final_filter_b.csv`, produit par `src/availability_decision.py`.

### 6.5 Candidats potentiellement récupérables (point 4)

Source : `availability/recoverable_candidates_filter_b.csv`. Il y a **73 651 candidats sur 211 560**.

| Voie (`recoverable_route`) | Nombre | Contenu |
|---|---|---|
| `request_to_authors` | **47 845** | sur demande. 2 860 déclarations contiennent un email de contact |
| `formal_application` | **4 233** | sous conditions. L'organisme qui contrôle l'accès est repéré par règles : comité d'éthique 1 892, institution 632, accord seul 555, non précisé 546, gouvernement 279, tiers propriétaire 244, comité d'accès 82, DHS 3 |
| `public_repository_to_verify` | 14 307 | repository cité dans la déclaration, à vérifier |
| `supplement_data_files` | 1 392 | in_paper avec des suppléments au format données (csv, sav, dta…) |
| `statement_to_review` | 4 312 | « other » : déclaration à lire |
| `fulltext_lead_to_verify` | 1 562 | pas de déclaration, mais un identifiant, un DOI, un repository ou des fichiers de données dans le texte |

- **Précision des voies sur demande et sous conditions** (échantillon vérifié) :
  - on_request : 12 / 15 vraiment sur demande, et 2 / 15 en réalité restreints. Les 15 restent non publics et récupérables par une démarche.
  - restricted : 7 / 10 vraiment restreints et 2 / 10 sur demande.

## 7. Coûts et temps d'exécution

| Étape | Coût | Temps | Source |
|---|---|---|---|
| Étude LLM (397 développement + 100 test + 2ᵉ passage) | 0,32 $ | quelques minutes par passage | `analysis/llm_screening/rapport.md` |
| Pilote Batch API (200 articles) | 0,036 $ | non mesuré | `data/filter_b_pilot/` |
| Collecte des métadonnées PubMed (311 196, 1 556 requêtes EFetch) | 0 $ | 71,8 min | `data/filter_b/prepare.log` |
| **Screening Batch API (311 180 requêtes, 33 batches)** | **55,81 $** (729 M de tokens en entrée, 77 M en sortie) | 58 min entre la 1ʳᵉ soumission et la dernière récupération | `export/summary.json`, `ledger.jsonl` |
| Récupération des textes NCBI (6 990 requêtes de 20) | 0 $ | 57,0 min | `availability/run.log` |
| Extraction des détails (132 288 XML, local, 7 processus) | 0 $ | non horodaté (fin le 14/12 à 20:08) | `availability/details.log` |
| Décision et candidats | 0 $ | 7 s | `src/availability_decision.py` |
| **Total API** | **≈ 56,17 $** | | |

Du corpus aux décisions de screening, il a fallu environ 2 h 15, de la collecte à 11:36 UTC à l'export à 13:50 UTC le 14/12.

## 8. Limitations

1. **Un repository cité ne prouve pas que les données produites sont publiques.**
   - « open » veut dire que la déclaration renvoie à un repository ou un lien. Personne n'a vérifié que ce lien contient le dataset collecté : ce peut être du code (GitHub), des données réutilisées, ou un lien mort.
   - Dans l'audit, 1 « open » sur 15 était en réalité « restricted ».
2. **Une absence d'information ne veut pas dire que le dataset est indisponible.**
   - Les 126 710 « unknown » (59.9 %) sont surtout des articles sans texte ouvert (79 272) ou sans déclaration (40 974).
   - Rien ne permet de les dire non disponibles.
3. **« in_paper » est classé public, mais c'est souvent un tableau agrégé, pas les données individuelles.**
   - Seuls 1 392 in_paper ont des fichiers au format données.
4. **Recall du screening non vérifié sur la population.** Les 99 636 exclus n'ont pas été échantillonnés. Le recall de 98 % vient du développement et du test, avec 51 éligibles et un IC jusqu'à 93 %.
5. **Les annotations de disponibilité sont pré-remplies par ChatGPT puis vérifiées**, et 3 sur 100 restent « À TRANCHER ».
   - Les strates sont petites (10 à 15), donc les IC par catégorie sont larges (par exemple restricted : 70 % [40 ; 89]).
   - L'audit ne couvre que les articles avec texte intégral.
6. **« other » (4 312) est mal géré** : 0 / 10 correct, alors que 8 / 10 ont une vraie catégorie. C'est l'amélioration la plus rentable des règles, mais elle n'a pas été faite ici, puisque tu as demandé de ne pas optimiser.
7. **Confusions on_request / restricted / not_available** : 7 erreurs sur 35 dans ces strates. Elles ne changent pas la décision opérationnelle (toutes non publiques), mais elles changent la voie de récupération.
8. **Couverture du texte intégral** : 37.5 % des articles conservés n'ont pas de texte ouvert. Le complément Europe PMC (7 941 articles, environ 20 h) n'a pas été tenté, et les articles payants restent inaccessibles.
9. **Données vivantes** : le corpus est figé au 14/12 (`all_pmids.txt`). Une nouvelle requête donne 866 PMIDs nouveaux et 49 disparus.
10. **Repérage de l'organisme et des emails par règles simples** : ce sont des indices non audités.

## 9. Fichiers produits pour cette étape

- `src/availability_decision.py` : décision, candidats, résumé et audit pondéré. Local, environ 7 s.
- `data/filter_b/availability/availability_final_filter_b.csv` : 211 560 lignes avec toutes les colonnes utiles aux DataCards (titre, DOI, année, pays LMIC, statut du texte intégral, catégorie, décision, repositories, identifiants, DOI de données, suppléments, déclaration).
- `data/filter_b/availability/recoverable_candidates_filter_b.csv` : 73 651 lignes.
- `data/filter_b/availability/availability_summary.json` : tous les comptes de ce rapport.
