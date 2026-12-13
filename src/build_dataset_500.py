"""
Builds the 500-article dataset and the development / final-test split.

Input
  - the annotation sheet exported from Google Sheets (no header; columns
    pmid, url, _, label "Adapté"/"Non adapté"/"mitigé", comment, ...)
  - data/labeled.csv        : metadata of the 200 original papers
  - data/new_sample_300.csv : metadata of the 300 new papers (src/sample_new_pmids.py)

Output (existing files are never modified)
  - data/annotations_500_raw.csv : copy of the sheet, with column names
  - data/labeled_500.csv         : pmid, label, batch (original / new) + metadata;
                                   "mitigé" papers are EXCLUDED
  - data/split_500.csv           : pmid, label, batch, role (dev / test)

Split: 100 of the new papers (stratified on the label, seed 2028) are held out
as the independent final test set. Dev = the 200 original papers + the other
new papers. The test set must not be scored before the final model is chosen.

Usage:
    python src/build_dataset_500.py --sheet "path/to/Ml papers - Feuille 1-3.csv"
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TEST_SIZE = 100
TEST_SEED = 2028
LABELS = {"Adapté": 1, "Non adapté": 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", required=True)
    args = p.parse_args()

    for path in ["data/labeled_500.csv", "data/split_500.csv"]:
        if Path(path).exists():
            raise SystemExit(f"{path} already exists: not overwritten.")

    raw = pd.read_csv(args.sheet, header=None, dtype=str)
    raw = raw.iloc[:, :5]
    raw.columns = ["pmid", "url", "empty", "annotation", "comment"]
    raw["pmid"] = raw["pmid"].str.strip().astype(int)
    raw["annotation"] = raw["annotation"].str.strip()
    raw.to_csv("data/annotations_500_raw.csv", index=False)

    unknown = set(raw["annotation"]) - set(LABELS) - {"mitigé"}
    assert not unknown, f"unexpected annotations: {unknown}"
    assert raw["pmid"].is_unique
    mixed = raw[raw["annotation"] == "mitigé"]
    print(f"{len(raw)} annotated papers, {len(mixed)} 'mitigé' excluded: "
          f"{mixed['pmid'].tolist()}")
    ann = raw[raw["annotation"] != "mitigé"].copy()
    ann["label"] = ann["annotation"].map(LABELS)

    old = pd.read_csv("data/labeled.csv")
    new = pd.read_csv("data/new_sample_300.csv").drop(columns="label")
    # The 200 original labels must be unchanged
    check = old[["pmid", "label"]].merge(ann[["pmid", "label"]], on="pmid",
                                         suffixes=("_old", "_sheet"))
    assert len(check) == len(old), "original papers missing from the sheet"
    assert (check["label_old"] == check["label_sheet"]).all(), \
        "labels of the 200 original papers differ from data/labeled.csv"

    old = old.assign(batch="original")
    new = new.merge(ann[["pmid", "label"]], on="pmid").assign(batch="new")
    assert set(ann["pmid"]) == set(old["pmid"]) | set(new["pmid"])
    cols = ["pmid", "label", "batch"] + [c for c in old.columns
                                         if c not in ("pmid", "label", "batch")]
    data = pd.concat([old[cols], new[cols]], ignore_index=True)
    data.to_csv("data/labeled_500.csv", index=False)

    _, test = train_test_split(new, test_size=TEST_SIZE, stratify=new["label"],
                               random_state=TEST_SEED)
    split = data[["pmid", "label", "batch"]].copy()
    split["role"] = "dev"
    split.loc[split["pmid"].isin(test["pmid"]), "role"] = "test"
    split.to_csv("data/split_500.csv", index=False)

    print(split.groupby(["role", "batch"])["label"].agg(["size", "sum"])
          .rename(columns={"size": "papers", "sum": "eligible"}))


if __name__ == "__main__":
    main()
