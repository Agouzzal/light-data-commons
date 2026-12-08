# Annotation rules (step 1)

A paper is **Eligible (1)** if all 3 criteria are met, otherwise **Not eligible (0)**.

1. **Human health**: disease, mental health, nutrition, maternal health, etc.
   - ✅ Participants' own health behaviour counts (hygiene, care-seeking, prevention).
   - ❌ Evaluations of a system, of training, or of medical equipment do not count.
2. **LMIC**: data collected in a low- or middle-income country (World Bank classification at the time of collection).
   - Only the **country of data collection** counts, not the authors' affiliations.
   - Multi-country studies: if most countries are high-income → Not eligible.
   - Country cannot be confirmed → Not eligible.
3. **New dataset**: data collected or assembled by the authors (recruitment, survey, records from their own hospitals).
   - ❌ Existing public databases (TCGA, GEO, UK Biobank, DHS, DrugBank…) → Not eligible.
   - ❌ Sub-analysis of a large, named, previously published study (DISCOVER, HEAD…) → Not eligible.
   - ❌ Re-analysis of routine surveillance data → Not eligible.
   - The **main** dataset decides: a study built on a public database with a small
     local validation (e.g. TCGA + qPCR on 20 samples) → Not eligible; a study built
     on its own new data with a small public validation set → Eligible.
   - Secondary analysis of the authors' **own** unnamed study ("we recruited...") → Eligible.
   - Animals, plants, vectors, soil → Not eligible (not human health).

Data **availability** (open / on request) is **not** an inclusion criterion:
it will be labelled in the next step.

Pilot result: 200 papers, 102 Eligible / 98 Not eligible
(after a second review of 22 doubtful labels: 4 corrected).