# DataCards : schéma proposé et méthodes d'extraction (v0.1, à valider)

**Périmètre** : les 52 078 articles classés `on_request` (47 845) ou `restricted` (4 233), source `data/filter_b/availability/availability_final_filter_b.csv`. Tous ont un texte intégral JATS local (`data/raw/fulltext_bulk/`).

**Ce qui n'a pas été fait** : aucun appel API, aucune génération de cartes. Les taux de couverture ci-dessous ont été mesurés localement sur un échantillon aléatoire de **1 000** de ces 52 078 articles (graine 0).

Schéma JSON : [schemas/datacard.schema.json](../../schemas/datacard.schema.json).

## 1. Schéma du catalogue HTML (`DataCards.html`)

Chaque carte est un objet de la liste JSON `#dataset-records`. Il compte 49 champs. Le tableau dit ce que l'interface en fait :

| Champ HTML | Type | Usage dans la page |
|---|---|---|
| `id` | texte | affiché (« GDC-055 · origine ») |
| `title`, `description` | texte | titre et résumé de la carte |
| `types` | liste | étiquettes cliquables, filtre « Data type » (valeurs : Tabular, Text, Time series, Geospatial, Image, Omics, Speech/audio, Video, Ultrasound) |
| `country` | texte (pays séparés par « ; ») | étiquette et filtre « Country » |
| `organization` | texte | filtre « Organization », métadonnées |
| `access` | `open` / `conditional` / `paid` / `inaccessible` / `unclear` | couleur de la carte et filtres d'accès |
| `verifiedOpen` | booléen | le badge « Open » et « Verified public dataset » n'apparaissent **que** si ce champ est vrai |
| `origin`, `originKey` | texte ; `review` / `seed` / `language` | filtre « Record source » |
| `evidence`, `eligibilityStatus` | texte | statut de preuve et d'éligibilité |
| `count`, `countExplanation`, `population` | texte | case « Sample or entries » et métadonnées |
| `size`, `format`, `period`, `language`, `variables`, `version`, `family` | texte | cases et métadonnées |
| `licence`, `fee`, `dua` | texte | conditions ; masqués s'ils commencent par Unknown, Not specified ou Not documented |
| `claim`, `publicEvidence`, `route` | texte | ce que l'article affirme, ce qui a été vérifié, la voie d'accès |
| `repository`, `repositoryLabel`, `files[]` (`name`, `bytes`, `url`, `sha256`) | texte et liste | lien et liste de fichiers |
| `author`, `email` | texte ; emails séparés par « ; » | bouton « Contact » (mailto) ; désactivé s'il n'y a pas d'email |
| `paper`, `paperUrl`, `doi`, `pmid`, `published` | texte | bloc publication |
| `statement`, `statementExtracted`, `statementLocation`, `statementUrl` | texte et booléen | citation de la déclaration et lien vers la source |
| `custodian`, `contactStatus`, `contactHistory[]` (`kind` : contacted, reply, outcome, dua_established ; `date` ; `label`) | | frise de suivi « Contact → Reply → Outcome » |
| `availabilityPlan` (`timingType`, `date`, `dateLabel`, `conditions`, `quote`, `sourceType`, `sourceUrl`, `recordedOn`, `verifiedReleased`) | objet ou null | « Expected availability » et alerte « date passée, non vérifiée » |
| `checked`, `gaps`, `related` | texte | date de vérification, lacunes, publications liées |

**Ce que le HTML fait déjà bien.** Il sépare la déclaration des auteurs (`claim`, `statement`) de la vérification (`publicEvidence`, `verifiedOpen`). Il marque aussi les inconnues (« Not extracted », « Unknown »).

**Ses limites pour notre usage :**

1. **Champs plats.** Ils ne disent ni d'où vient chaque information ni si elle est vérifiée.
2. **Une carte = un dataset, mais un seul article.** Les autres articles sont listés en texte libre (`related`).
3. **Valeurs manquantes en texte libre.** « Not extracted », « Not specified », « Unknown » sont mélangés et non normalisés.
4. **Toutes les cartes sont intégrées dans la page.** 52 000 cartes d'environ 3 Ko feraient une page d'environ 150 Mo : il faudra charger les cartes par lots, en fichiers JSON séparés.
5. **Pas de valeur pour nos cartes dans le filtre « Record source ».** Il faut une valeur `screening` et l'option correspondante dans le `<select>`.

## 2. Principe du schéma proposé

**Assertion.** Toute information est un objet `{value, status, method, evidence, confidence, checked_on}`. Le champ `status` prend une de ces valeurs :

| `status` | Signification | Exemple |
|---|---|---|
| `author_stated` | écrit par les auteurs, avec citation exacte | « available from the corresponding author on reasonable request » |
| `extracted` | métadonnée structurelle, sans interprétation | email de l'auteur correspondant dans le JATS |
| `inferred` | déduit par règle ou LLM | type d'étude « cross_sectional » |
| `verified` | contrôlé sur une source externe | page du repository consultée, réponse du gardien des données |
| `unknown` | non trouvé : `value = null` | taille de fichier |

**Règles :**
- **Valeur manquante.** Elle reste `null` + `unknown`, jamais devinée. Les booléens de conditions sont à trois états : `true`, `false`, `null`. `null` veut dire « non déclaré », ce qui n'est pas « non requis ».
- **Preuve.** Toute valeur `author_stated` ou `inferred` doit avoir une **citation exacte**. On vérifie automatiquement que la chaîne existe dans le XML : si elle est absente, la valeur est rejetée et repasse à `unknown`.
- **Pas d'ouverture sans vérification.** `verified_open` reste faux sans contrôle du repository. Un repository cité **ne rend pas** une carte « open ».

**Articles et datasets, plusieurs à plusieurs :**
- **Entités.** Une carte = **un dataset** (`card_id = GDC-S-<PMID principal>-<n>`), liée à une **liste de publications**. Chaque publication a un rôle : `primary` (article qui décrit la collecte), `secondary_analysis`, `protocol` ou `related`.
- **Plusieurs datasets dans un article.** Il produit `-1`, `-2`, etc. Exemple : un essai et une enquête qualitative avec des conditions différentes. Le découpage se fait par LLM, avec citation pour chaque dataset. Par défaut, on garde un seul dataset.
- **Un dataset dans plusieurs articles.** On repère les **candidats doublons** sans fusionner automatiquement :
  - même numéro d'essai (NCT, PACTR, CTRI…) ;
  - même identifiant d'accession ou même DOI de données ;
  - même nom de cohorte ;
  - même email de contact avec le même pays et une période qui se chevauche.

  La fusion se fait après relecture (`dedup_status`, `merged_ids`).

## 3. Tableau des champs : source, méthode, preuve

**Légende :**
- **E** = essentiel (doit exister pour publier la carte, éventuellement avec `unknown`) ; **F** = facultatif.
- **Statut** = statut par défaut quand la valeur est trouvée.
- **Cov.** = couverture mesurée sur les 1 000 articles, quand elle a été mesurée.

### 3.1 Déjà disponible dans nos CSV ou les métadonnées PubMed (aucun traitement nouveau)

| Champ (chemin du schéma → champ HTML) | E/F | Source | Méthode | Preuve | Statut |
|---|---|---|---|---|---|
| `publications[].pmid`, `pmcid`, `doi` → `pmid`, `doi` | E | `screening_filter_b.csv` | copie | non | extracted |
| `publications[].title` → `paper` ; `paperUrl` | E | `screening_filter_b.csv` ; URL construite à partir du PMCID | copie | non | extracted |
| `publications[].year`, `journal` | E / F | `screening_filter_b.csv`, `meta/*.csv` | copie | non | extracted |
| `publications[].statement.text` → `statement` | E | `availability_final_filter_b.csv` | copie verbatim | c'est la preuve | author_stated |
| `statement.category` | E | `availability_final_filter_b.csv` | règles v1 (exactitude mesurée : on_request 12 / 15, restricted 7 / 10) | la déclaration | inferred |
| `statement.location` → `statementLocation` | E | colonne `statement_source` | copie | non | extracted |
| `access.html_access` → `access` | E | catégorie | correspondance fixe : on_request et restricted → `conditional` | non | inferred |
| `publications[].screening.*` → `eligibilityStatus` | E | `screening_filter_b.csv` (score, `lmic_countries`, `nd_why`) | copie, et indication « llm_screened_not_human_verified » | non | inferred |
| `dataset.countries` → `country` | E | `lmic_countries` du screening | copie, à confirmer en 3.3 | justification LLM existante | inferred |
| `access.repository.url`, `dataset.identifiers` | F | `availability_final` (repositories, IDs, DOI de données, avec « where ») | copie. Seuls ceux trouvés dans la déclaration (`das`) comptent comme déclarés | position | author_stated si trouvé dans la déclaration, sinon inferred |
| `access.repository.files` | F | non (seulement les noms des fichiers supplémentaires) | — | — | unknown |
| `provenance.*` | E | pipeline | automatique | non | — |

**Manque dans nos métadonnées PubMed** : les noms d'auteurs et leur ordre (`fetch_pubmed.parse_article` ne garde que les affiliations, sans lien avec les auteurs), et la date complète. Le JATS fournit les deux (section suivante), sans nouvel appel.

### 3.2 Lecture du XML JATS (déterministe, local)

| Champ | E/F | Élément JATS | Cov. | Preuve | Statut |
|---|---|---|---|---|---|
| `contacts[]` auteur correspondant : nom, email → `author`, `email` | **E** | `contrib[@corresp='yes']` ou `xref[@ref-type='corresp']`, `author-notes/corresp`, `email` | indication « corresp » 97 %, email 95 % | élément XML | extracted |
| `contacts[].orcid` | F | `contrib-id[@contrib-id-type='orcid']` | 50 % | — | extracted |
| `contacts[].affiliation` → `organization` | E | `aff` relié par `xref[@ref-type='aff']` | ≈ 100 % | — | extracted |
| `contacts[]` premier et dernier auteur (contacts de secours) | F | ordre des `contrib` | 100 % | — | extracted |
| `contacts[].email_domain_type` | F | règle sur le domaine (gmail, yahoo… → personnel) | — | — | inferred |
| `publications[].published_date` → `published` | E | `pub-date` (epub, sinon ppub) | 99.9 % | — | extracted |
| `publications[].article_licence` | F | `permissions/license` | 100 % | — | extracted, **jamais affiché comme licence du dataset** |
| `publications[].funding` | F | `funding-group`, section de financement | 78 % | citation | author_stated |
| `publications[].ethics_approval` (comité, numéro) | F | règles sur la section méthodes ou déclarations | ≈ 68 % mentionnent l'éthique | citation | author_stated |
| `trial_registration` → `identifiers` | F | règles (NCT, PACTR, CTRI, ISRCTN, ChiCTR, IRCT…) | 6.7 % | citation | author_stated |
| Fichiers supplémentaires (noms, légendes) | F | `supplementary-material` (déjà extrait) | — | légende | extracted |

### 3.3 Extraction par règles depuis la déclaration (local, avec citation)

| Champ | E/F | Méthode | Preuve | Statut |
|---|---|---|---|---|
| `contacts[]` personne ou email nommé dans la déclaration (`role = named_in_statement`) | **E** | regex email (présente dans 9.9 % des déclarations), puis noms et initiales (« author MS ») rapprochés des `contrib` | citation | author_stated |
| `access.custodian` (type et nom) | **E** | dictionnaire (ministère, comité d'éthique, comité d'accès, institut, fondation, tiers). Un organisme est nommé dans 7.3 % des déclarations. Version actuelle : `restricted_gatekeeper` | citation | author_stated |
| `access.requirements.*` (demande raisonnable, proposition, accord d'utilisation, permission, non commercial, désidentifié, éthique, frais) | **E** | une règle par exigence. Un mot de condition apparaît dans 10 % des déclarations. Absence de mot → `null`, pas `false` | citation pour chaque `true` | author_stated |
| `access.availability_plan` | F | règles de date et d'échéance (« after », « months after publication », « end of follow-up ») | citation | author_stated, `verifiedReleased = false` |
| `access.restriction_reasons` | F | dictionnaire (privacy, ethical, confidential, third-party, government…) | citation | author_stated |
| `dataset.sample_size` (indice) | F | regex « n = », « 1 234 participants » dans l'abstract (54 %) | citation | inferred, à valider ou remplacer par le LLM |
| `dataset.collection_period` (indice) | F | regex « from 2015 to 2017 » (52 %, faux positifs probables) | citation | inferred |

### 3.4 Analyse LLM (plus tard, après accord sur le budget)

**Entrée** : déclaration + abstract + extraits ciblés (méthodes : participants, cadre, période). Il y a **une citation obligatoire par champ**, vérifiée par recherche exacte.

| Champ → HTML | E/F | Pourquoi un LLM | Statut |
|---|---|---|---|
| `dataset.title` → `title` | **E** | titre du dataset, pas de l'article (par exemple « Abuja HIV mental-health survey ») | inferred |
| `dataset.description` → `description` | **E** | résumé factuel en une phrase | inferred |
| `dataset.data_types` → `types` | **E** | vocabulaire contrôlé à partir des méthodes | inferred |
| `dataset.study_design` | F | type d'étude | inferred |
| `dataset.population`, `sample_size` (valeur et unité), `countExplanation` | **E** | plusieurs effectifs coexistent (inclus, analysés, ménages…). Le LLM doit choisir et expliquer | inferred |
| `dataset.collection_period` → `period` | E | dates dispersées dans les méthodes | inferred |
| `dataset.variables` → `variables` | E | liste des mesures | inferred |
| `dataset.subnational_location`, `data_language` | F | — | inferred |
| `dataset.sensitivity_flags` | F | mineurs, VIH, santé mentale, voix identifiables… Permet d'anticiper les conditions | inferred |
| `dataset.cohort_family` | F | nom d'étude ou de cohorte, pour les doublons | inferred |
| `access.scope_offered` → partie de `route` | E | « données désidentifiées », « transcriptions », « sous-ensemble » | author_stated |
| Découpage en plusieurs datasets | F | quand l'article décrit plusieurs collectes avec des conditions différentes | inferred |
| Phrase de synthèse `route` | E | phrase lisible générée **à partir des champs structurés**, pas du texte libre | inferred |

**Ordre de grandeur du coût, non engagé.** Hypothèse de 52 078 articles × environ 4 000 tokens en entrée et 600 en sortie, avec Haiku 5.5 en Batch API aux tarifs observés sur le screening. Cela fait **environ 18 $**. Il faudra d'abord un pilote sur 100 articles, comparé à une annotation manuelle.

### 3.5 Ne peut être que vérifié en dehors de l'article (reste `unknown` jusque-là)

| Champ → HTML | Source de vérification |
|---|---|
| `file_format`, `file_size_bytes` → `format`, `size` | page du repository ou réponse du gardien |
| licence du dataset → `licence` | idem (la licence de l'article ne compte pas) |
| `requirements.fee` → `fee` | conditions du gardien |
| `contacts[].deliverability` | réponse ou rejet d'un email |
| `verified_open`, `repository.verified`, `files[]` | API du repository |
| `contact_history[]` → `contactHistory`, `contactStatus` | journal des demandes |
| `availability_plan.verifiedReleased` | contrôle après la date annoncée |

## 4. Informations utiles pour maximiser les chances d'obtenir les données

| Information | Pourquoi | Source |
|---|---|---|
| **Plusieurs contacts classés** (personne nommée dans la déclaration, puis gardien, puis auteur correspondant, puis dernier auteur, puis premier auteur) | 95 % ont un email, mais les emails anciens ou personnels échouent souvent | JATS + déclaration |
| **ORCID** | retrouver l'adresse actuelle d'un auteur qui a changé d'institution | JATS (50 %) |
| **Année de publication de l'email** | estimer le risque de rejet, prioriser les articles récents | JATS |
| **Comité d'éthique et numéro d'approbation** | souvent demandés pour une réutilisation ; montre qu'on sait de quelle étude il s'agit | méthodes (règles) |
| **Financeur** (Wellcome, Gates, NIH, UKRI…) | ces financeurs ont des politiques de partage des données, qu'on peut invoquer | `funding-group` |
| **Enregistrement d'essai** | ClinicalTrials.gov contient parfois une déclaration de partage des données individuelles et un contact | règles (6.7 %) |
| **Ce qui est offert précisément** (désidentifié, sous-ensemble, transcriptions, dictionnaire de données) | formuler une demande réaliste | déclaration |
| **Exigences déclarées** (proposition, accord d'utilisation, approbation éthique du demandeur, non commercial) | préparer le dossier avant le premier contact | déclaration (règles + LLM) |
| **Sensibilité** (mineurs, VIH, voix, géolocalisation) | anticiper les refus et proposer des données agrégées ou désidentifiées | LLM |
| **Autres articles de la même cohorte** | un seul contact pour plusieurs articles ; parfois une version déjà publique | dédoublonnage |
| **Dépôts existants du même groupe** (repository dans un autre article) | indique une équipe habituée à partager | jointure sur les contacts et les cohortes |
| **Score de priorité** (règle documentée : récence, email institutionnel, exigences claires, taille d'échantillon, pays prioritaire) | ordonner les demandes | calculé, marqué comme tel |
| **Journal des contacts** (envoyé, relance, rejet, réponse, résultat) | suivi, et mesure du taux de réussite par voie d'accès | manuel |

## 5. Passage de notre schéma au catalogue HTML (adaptateur)

| HTML | Schéma |
|---|---|
| `id` | `card_id` |
| `title`, `description`, `types`, `variables`, `period` | `.value` (ou « Not extracted » si `unknown`) |
| `country` | `dataset.countries.value` joints par « ; » |
| `organization` | affiliation du premier contact |
| `access` | `access.html_access` |
| `verifiedOpen` | `access.verified_open` |
| `origin` / `originKey` | « Systematic screening » / `screening` (nouvelle option à ajouter au filtre) |
| `evidence` | « Automatic extraction; human verification pending » |
| `count`, `countExplanation`, `population` | `sample_size.label`, `.explanation`, `population.value` |
| `size`, `format`, `licence`, `fee` | « Not reported » ou « Unknown » tant que la valeur n'est pas `verified` |
| `dua` | `requirements.data_use_agreement` : true → « Required in statement » ; null → « Not specified » |
| `claim` | catégorie déclarée (« Request-based statement », « Restricted access statement ») |
| `publicEvidence` | « No public release verified » tant que rien n'est vérifié |
| `route` | phrase générée à partir de `declared_route`, `custodian`, `requirements` et `scope_offered` |
| `author`, `email` | contacts classés (noms joints par « ; ») |
| `paper`, `paperUrl`, `doi`, `pmid`, `published` | publication principale |
| `statement`, `statementExtracted`, `statementLocation`, `statementUrl` | `publications[primary].statement` |
| `related` | PMID des autres publications liées |
| `custodian`, `contactStatus` | « Not contacted yet » par défaut |
| `contactHistory`, `availabilityPlan` | copie directe (mêmes noms de champs) |
| `checked`, `gaps`, `eligibilityStatus` | `provenance.generated_at`, `review.gaps` joints par « / », `review.eligibility_status` |

## 6. Points à valider avant de générer

1. **Contacts.** Les 95 % d'emails viennent du JATS, alors que la déclaration ne contient un email que dans 10 % des cas. Peut-on proposer l'email de l'auteur correspondant comme contact, en l'étiquetant comme tel ? Ou faut-il une personne nommée dans la déclaration ?
2. **Un dataset par article par défaut.** On ne découpe que si le LLM trouve des conditions différentes, et on ne fusionne qu'après relecture. Ce choix vous convient-il ?
3. **Correspondance `access`.** On propose on_request et restricted → `conditional`, not_available → `inaccessible`, open non vérifié → `unclear`.
4. **Ordre des étapes.**
   1. Cartes « niveau 1 » (sections 3.1 à 3.3, local et gratuit) pour les 52 078 articles.
   2. Pilote LLM sur 100 articles, avec annotation manuelle.
   3. Décision sur le budget LLM (environ 18 $).
5. **Format de livraison du catalogue.** On propose des JSON par lots (par exemple 1 000 cartes chacun) chargés par la page, au lieu d'un JSON intégré à la page.
6. **Données personnelles.** Les noms et emails publiés des auteurs seront dans les cartes. Il faut convenir de qui peut voir le catalogue avant de le partager.
