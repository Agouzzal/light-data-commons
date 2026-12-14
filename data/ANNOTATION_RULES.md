# Annotation rules (step 1)

A paper is **Eligible (1)** if all 3 criteria are met, otherwise **Not eligible (0)**.

1. **Human health**: disease, mental health, nutrition, maternal health, etc.
   - ✅ Participants' own health status counts.
   - ✅ Participants' own health behaviour counts (hygiene, care-seeking, prevention, medication or antibiotic use).
   - ✅ Health-related knowledge, attitudes and practices (KAP) of the public or of patients count (e.g. vaccine hesitancy, antibiotic use, self-care).
   - ❌ Surveys of professionals about their work (nurses' job satisfaction, training, professional knowledge) do not count.
   - ❌ Surveys about services, satisfaction, social benefits or finances do not count.
   - ❌ Evaluations of a system, of training, or of medical equipment do not count.
   - ❌ Animals, plants, vectors, soil or water samples without human health data do not count.
2. **LMIC**: data collected in a low- or middle-income country.
   - Income group: **current** World Bank classification (FY2026), not the one at data collection.
   - Only the **country of data collection** counts, not the authors' affiliations.
   - Multi-country studies: if most countries are high-income → Not eligible.
   - Country cannot be confirmed → Not eligible.
3. **New dataset**: data collected or assembled by the authors (recruitment, survey, records from their own hospitals).
   - ❌ Existing public databases (TCGA, GEO, UK Biobank, DHS, DrugBank…) → Not eligible.
   - ❌ Sub-analysis of a large, named, previously published study (DISCOVER, HEAD…) → Not eligible.
   - ❌ Re-analysis of routine surveillance data or existing registries → Not eligible.
   - The **main** dataset decides: a study built on a public database with a small
     local validation (e.g. TCGA + qPCR on 20 samples) → Not eligible; a study built
     on its own new data with a small public validation set → Eligible.
   - Secondary analysis of the authors' **own** unnamed study ("we recruited...") → Eligible.

Data **availability** (open / on request) is **not** an inclusion criterion:
it is labelled in step 2.

## Rejection reasons

For every Not eligible paper, the reason names the criterion (or criteria) that fail,
in this format, joined with "+" when several fail:
`Santé humaine : Non (...)`, `Pays LMIC : Non (...)`, `Nouveau dataset : Non (...)`
("Incertain" instead of "Non" when the criterion cannot be confirmed).
Criteria not named in the reason were not checked.

Dataset: 500 papers = 200 pilot + 300 drawn at random later. Fixed split (`data/split_500.csv`):

- **dev**: 397 papers (200 pilot + 197 of the 300), used to compare models and choose thresholds;
- **test**: 100 of the 300, the final test set (used twice: once for the SVM, once for the LLM);
- **extra**: 3 of the 300, undecided when the split was drawn and labelled Not eligible since; in neither set.