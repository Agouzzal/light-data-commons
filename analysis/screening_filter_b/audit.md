# Audit du screening LLM à grande échelle (Filter B), avant lancement payant

Date : 14 décembre 2026. Script : `src/screen_filter_b.py`. Aucun appel payant n'a été fait pendant cet audit.

## Commandes

| Étape | Commande |
|---|---|
| Collecte des PMID | `python -m src.screen_filter_b collect` (ESearch) ou `collect --from-file ../../all_pmids.txt` |
| Préparation | `prepare` : EFetch par parts de 200 avec reprise, puis chunks de 10 000 requêtes |
| Conformité | `verify-prompt` |
| Budget | `estimate` |
| Soumission | `submit --yes --max-chunks N --budget-usd X` |
| Suivi | `status` |
| Récupération | `fetch` |
| Reprise après crash | `reconcile` |
| Relance des échecs | `retry` puis `submit --yes` |
| Export | `export` → `data/filter_b/export/screening_filter_b.csv` + `summary.json` |

Toutes les données sont sous `data/filter_b/` (gitignoré). Le dry-run utilise `--fake --root data/filter_b_dryrun*`.

## Résultats par point

1. **Exhaustivité ESearch.** La limite de 10 000 IDs par requête est contournée par un découpage récursif par date (`[dp]`), avec un repli sur `[crdt]` pour les jours au-delà de 10 000 (le 1er janvier). Les leaves se chevauchent, parce que `[dp]` matche la date papier et la date électronique (437 970 IDs bruts). Le contrôle porte donc sur les IDs uniques = Count global, et il est vérifié avant et après la collecte : **312 013 = 312 013 = 312 013** sur 80 requêtes. La requête Filter B ne contient aucun terme introuvable.
2. **Dérive par rapport à `all_pmids.txt`.** Le fichier contient 311 196 PMID (et non 311 195 : la dernière ligne n'a pas de retour à la ligne). Aujourd'hui, la même requête donne 312 013 PMID : 311 147 communs, 866 nouveaux et 49 disparus (sortis du filtre après réindexation MeSH ou corrections). Les 500 articles annotés sont présents dans les deux listes. **Il faut choisir la population.**
3. **Conformité prompt, modèle et paramètres.** `request_params` est importé de `src/llm_screening.py` sans copie : `claude-haiku-5-5`, effort `low`, `max_tokens` 4000, schéma JSON, pas de température. Les 397 articles dev donnent des hashes de requête **identiques à 397/397** avec l'expérience validée, que ce soit via `labeled_500.csv` ou via un nouvel EFetch par ce pipeline. Les seuils sont lus dans `frozen_thresholds.json` (0.05 pour la cible 98 %, 0.20 pour 95 %). Les scores sont clippés dans [0, 1], comme dans l'évaluation.
4. **Limites Batch API (docs actuelles).** Un batch accepte au plus 100 000 requêtes et 256 Mo ; nos chunks font 10 000 requêtes, soit environ 53 Mo. Le tier Start limite la file d'attente à 200 000 requêtes : la soumission se fera donc en deux vagues, avec une garde `--queue-limit`. Un batch se termine en 24 h maximum et ses résultats restent disponibles 29 jours. Le plafond de dépense mensuel du tier Start est de 500 $. **Le tier réel et le solde de crédits du compte ne sont pas lisibles via l'API** : à vérifier sur platform.claude.com/spending/rate-limits.
5. **Persistance et reprise.** Le journal `ledger.jsonl` est en ajout seul, avec fsync. L'événement `submitting` est écrit avant `create`, `submitted` avec le batch_id après. Les batch IDs survivent à un redémarrage, et chaque commande est un nouveau processus qui relit l'état sur disque.
6. **Doublons.** Un verrou empêche deux processus de tourner en parallèle. Un chunk déjà soumis n'est jamais resoumis. Un crash entre `create` et l'écriture du journal bloque toute soumission jusqu'à `reconcile`, qui retrouve le batch côté API à la même heure et avec le même nombre de requêtes. Les sha256 des chunks sont vérifiés, et les retries ne contiennent que des échecs déjà récupérés.
7. **Erreurs.** Les cas `errored` (avec leur type), `expired`, `canceled`, résultat manquant, `stop_reason` différent de `end_turn` et JSON invalide sont tous comptés comme échecs. `invalid_request_error` n'est pas relancé. Les autres échecs sont relancés jusqu'à 3 tentatives. Les articles sans métadonnées ou sans abstract ne sont pas envoyés.
8. **Association par PMID.** Le `custom_id` vaut `pmid-<PMID>`. Les résultats arrivent dans le désordre : ils sont associés par custom_id, puis on vérifie qu'il n'y a ni doublon ni ID étranger au chunk.
9. **Conservation.** Le JSONL brut complet de chaque batch est gardé (`results/<batch_id>.jsonl`), avec les manifestes des requêtes (hashes).
10. **Compatibilité full text.** Le CSV exporté contient `pmid`, `pmcid` et `label` (1 = keep ou not_screened). Il a été testé avec la lecture de `fetch_availability.py --data` (DictReader, `label == "1"`).
11. **Budget et couverture.** Le budget est estimé avant chaque soumission : ratio tokens/caractère mesuré sur le run dev, plus 20 % de marge. Il est plafonné par `--budget-usd` (coût réel des batches récupérés + estimation des batches en cours). L'export vérifie que chaque PMID collecté apparaît exactement une fois.
12. **Un échec n'est jamais exclu.** Le statut différent de `ok` donne la décision `not_screened` avec `label = 1`. C'est vérifié par une assertion dans l'export.

## Dry-run (API simulée, 1 500 articles tirés de la liste)

- Le `submit` sans `--yes` est refusé.
- Crash simulé juste après `create` : la soumission suivante est bloquée, et `reconcile` retrouve le batch sans le resoumettre.
- Les gardes de file d'attente (900) et de budget (0,15 $) arrêtent la soumission avant le dépassement.
- Les échecs simulés (7 %) sont relancés en deux tours. Il reste 12 articles (11 non relançables, 1 au maximum de tentatives), exportés en `not_screened` avec `label = 1`.
- Résultat : aucun échec exclu, 1 500/1 500 PMID présents.
- `kill -9` pendant l'EFetch : la reprise refait seulement la part manquante, sans fichier partiel.

## Estimation de coût

L'estimation est d'environ 0,18 $ par 1 000 articles au tarif batch (0,21 $ avec la marge). Pour ~312 000 articles, cela fait **environ 55 $, plafonné à ~66 $ avec la marge**. La durée attendue est de quelques heures, 24 h au maximum par batch.

## Restant avant le lancement complet

- Le pilote Batch API réel. C'est le seul moyen de confirmer que `output_config` (effort + schéma JSON) est accepté en batch et que le format réel des résultats est bien parsé.
- Le choix de la population (liste figée ou snapshot du jour).
- La vérification du tier et des crédits du compte.
