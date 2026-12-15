# Catalogue local des DataCards

Interface web locale pour consulter les 52 078 DataCards enrichies (screening Filter B, catégories `on_request` et `restricted`).

> **Usage interne uniquement.** Le catalogue contient les adresses e-mail publiées par les auteurs. Le serveur n'écoute que sur `127.0.0.1` et refuse les requêtes dont l'en-tête `Host` n'est pas local. Ne le publie pas, ne l'expose pas sur le réseau et ne partage pas les exports CSV hors de l'équipe.

## Lancer le catalogue

Il suffit de Python 3.9 ou plus récent, sans dépendance externe (bibliothèque standard et SQLite/FTS5).

```bash
# 1. Construire l'index (une seule fois, environ 1 min ; à refaire si cards.jsonl change)
python src/catalogue/build_index.py

# 2. Démarrer le serveur local, puis ouvrir http://127.0.0.1:8765/
python src/catalogue/server.py --open
```

Options :

- `build_index.py --cards PATH --out PATH` : choisir le fichier source et l'emplacement de l'index.
  - Source par défaut : `data/filter_b/datacards/v1_llm/cards.jsonl`.
  - Index par défaut : `data/filter_b/datacards/catalogue/catalogue.sqlite` (environ 400 Mo, non versionné).
- `server.py --port 8765 --db PATH --open` : choisir le port et l'index, et ouvrir le navigateur au démarrage.

Le serveur avertit au démarrage si `cards.jsonl` a changé depuis la construction de l'index.

## Fonctionnalités

- **Recherche par mots-clés** (SQLite FTS5) sur ces champs : titre, description, titre de l'article, population, variables, localisation, déclaration de disponibilité, organisations et pays.
  - Syntaxe : `"expression exacte"`, `préfixe*`, `OR`.
- **Filtres combinables**, présentés sous forme de facettes avec compteurs :
  - champs dérivés à l'indexation : pays, domaine médical ;
  - champs de la fiche : type de données, design, catégorie déclarée, route d'accès, exigences d'accès, motifs de restriction, type de détenteur, sensibilité ;
  - organisation (recherche partielle avec suggestions) ;
  - plage d'années.
  - Plusieurs valeurs cochées dans une même facette sont combinées par OU, et les facettes entre elles par ET.
- **Filtres de contact et d'accès** : e-mail de contact, détenteur identifié, procédure d'accès documentée, route déclarée, ORCID, pays déclaré (non déduit), plusieurs datasets possibles.
- **Statistiques** :
  - globales (nombre de fiches, part avec e-mail, détenteur identifié, procédure documentée, route déclarée, taille d'échantillon et période extraites) ;
  - recalculées pour la sélection courante.
- **Fiche détaillée** (panneau latéral), chargée à la demande. Elle contient :
  - toutes les métadonnées, avec leur statut (`déclaré par les auteurs`, `extrait du XML`, `déduit, sans citation`, `inconnu`) et la citation justificative ;
  - la déclaration de disponibilité, les contacts, les doublons possibles et la provenance ;
  - les liens PubMed, PMC et DOI.
- **Export CSV** des résultats filtrés (bouton « Export … (CSV) », 43 colonnes, liens inclus). L'export est en UTF-8 avec BOM, et les cellules qui commencent par `=`, `+`, `-` ou `@` sont neutralisées.
- **Chargement progressif** : 24 fiches par page, avec défilement infini (et bouton « Load more » en secours). Le navigateur ne reçoit jamais tout le JSON : chaque fiche complète n'est chargée qu'à l'ouverture.
- **Liens partageables dans l'équipe** : l'état des filtres et la fiche ouverte sont dans l'URL (`#country=Malawi&card=GDC-S-…`).

## Définitions des indicateurs

| Indicateur | Définition |
|---|---|
| E-mail de contact | Au moins un auteur avec une adresse e-mail dans l'article. Délivrabilité non testée, et l'auteur n'est pas un détenteur confirmé des données. |
| Détenteur identifié | La déclaration de disponibilité nomme un détenteur (personne ou organisme). C'est ce que déclarent les auteurs, sans vérification. |
| Procédure d'accès documentée | La route est un comité d'accès aux données, un détenteur institutionnel ou un organisme public, **ou** une exigence explicite au-delà de la « demande raisonnable » est déclarée (accord d'utilisation, proposition de recherche, approbation éthique, autorisation, co-autorat, données dé-identifiées, usage non commercial, frais). |
| Route déclarée | La déclaration indique à qui s'adresser (`declared_route` différent de `none_stated`). |

## Champs dérivés pour le catalogue

Ces champs sont calculés uniquement à l'indexation. Ils ne sont **pas** écrits dans les DataCards et servent d'aides à la navigation, pas de métadonnées vérifiées.

- **Pays** : normalisés à partir du texte libre du screening LLM.
  - Correctif d'un défaut d'export : chaque caractère avait été séparé par `; `, par exemple « T; h; a; i… ».
  - Les mentions « likely », « inferred », « not explicitly stated » sont signalées comme pays déduit.
- **Domaine médical** : règles par mots-clés sur le titre, la description, la population et les variables (`vocab.py`). Une fiche peut avoir plusieurs domaines ; ce classement n'est pas validé.
- **Organisation** : segment le plus « institutionnel » de chaque affiliation (université, hôpital, ministère…), plus le nom du détenteur.

## Fichiers

- `build_index.py` : construit l'index SQLite en lecture seule. Il contient les tables `cards`, `facet`, `fts` et `meta`, et la fiche JSON complète compressée.
- `server.py` : serveur HTTP local et API.
  - `/api/meta` : statistiques globales et facettes.
  - `/api/search` : résultats paginés, statistiques et facettes.
  - `/api/card/<id>` : fiche complète.
  - `/api/orgs` : suggestions d'organisations.
  - `/api/export.csv` : export CSV des résultats filtrés.
- `vocab.py` : vocabulaires (pays, domaines, organisations).
- `static/` : `index.html`, `app.js`, `style.css` (design repris de `DataCards.html`).

Les DataCards elles-mêmes sont générées par `src/datacards_v1.py` (sans LLM) puis `src/datacards_llm.py` (enrichissement LLM). Le catalogue n'appelle aucune API et ne modifie aucune fiche.
