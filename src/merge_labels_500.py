"""
Brings the final labels into the 500-paper dataset, without changing the split.

data/labels.csv is the only source of labels. This script copies them into the
two files read by the evaluation scripts:
  - data/labeled_500.csv : label column updated (text columns unchanged)
  - data/split_500.csv   : label column updated, "role" of each paper unchanged

Papers that are in labels.csv but not yet in the split (the ones that were
"mitigé" when the split was drawn) are added with role "extra": they belong to
neither dev nor test, so the 397 dev / 100 test papers stay exactly the same.

Run it again after any label change (second run = no change):
    python src/merge_labels_500.py
"""
import pandas as pd

LABELS, LABELED = "data/labels.csv", "data/labeled.csv"
DATA, SPLIT = "data/labeled_500.csv", "data/split_500.csv"


def read(path):
    # Everything as text: the files are written back exactly as they were read
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def main():
    labels = read(LABELS).set_index("pmid")["label"]
    data, split = read(DATA), read(SPLIT)
    assert labels.index.is_unique and set(labels) == {"0", "1"}
    assert list(data["pmid"]) == list(split["pmid"])
    assert set(data["pmid"]) <= set(labels.index), "papers without a final label"
    roles_before = split.set_index("pmid")["role"]

    new_label = data["pmid"].map(labels)
    for i in data.index[new_label != data["label"]]:
        print(f"{data.at[i, 'pmid']} ({split.at[i, 'role']}): "
              f"{data.at[i, 'label']} -> {new_label[i]}")
    data["label"] = split["label"] = new_label

    full = read(LABELED)
    extra = full[~full["pmid"].isin(data["pmid"])].assign(batch="new", role="extra")
    if len(extra):
        print("added as 'extra':", ", ".join(extra["pmid"]))
        extra = extra.assign(label=extra["pmid"].map(labels))
        data = pd.concat([data, extra[data.columns]], ignore_index=True)
        split = pd.concat([split, extra[split.columns]], ignore_index=True)

    roles = split.set_index("pmid")["role"]
    assert (roles[roles_before.index] == roles_before).all()
    assert (roles == "dev").sum() == 397 and (roles == "test").sum() == 100
    data.to_csv(DATA, index=False)
    split.to_csv(SPLIT, index=False)
    print(split.assign(label=split["label"].astype(int)).groupby("role")["label"]
          .agg(papers="size", eligible="sum"))


if __name__ == "__main__":
    main()
