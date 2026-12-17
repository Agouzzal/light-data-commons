"""
Draws a new random sample of PMIDs to annotate, with the same method as the
independent validation sample of the p2 project (numpy default_rng.choice
without replacement on the Filter B population).

Excluded from the pool: the 200 training PMIDs (data/labels.csv) and the
100 independent validation PMIDs (p2/data/validation_sample_pmids.txt).
Never overwrites an existing sample.

Usage:
    python src/sample_new_pmids.py --size 300 --seed 2027 \
        --population data/filter_b/pmids.txt \
        --exclude-file <validation_sample_pmids.txt of the other team project> \
        --out data/new_sample_300_pmids.txt
Then fetch the metadata (label column left empty, to annotate):
    python src/fetch_pubmed.py --labels data/new_sample_300_labels.csv \
        --out data/new_sample_300.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=300)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--population", required=True, help="one PMID per line (Filter B)")
    p.add_argument("--labels", default="data/labels.csv", help="training PMIDs to exclude")
    p.add_argument("--exclude-file", action="append", default=[],
                   help="other PMID lists to exclude (one PMID per line)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    if out.exists():  # a sample may already be under annotation
        raise SystemExit(f"{out} already exists: not overwritten.")

    population = np.array([int(x) for x in Path(args.population).read_text().split()])
    excluded = set()
    with open(args.labels, newline="", encoding="utf-8") as f:
        excluded |= {int(r["pmid"]) for r in csv.DictReader(f)}
    for path in args.exclude_file:
        excluded |= {int(x) for x in Path(path).read_text().split()}

    pool = np.setdiff1d(population, np.array(sorted(excluded)))
    sample = np.random.default_rng(args.seed).choice(pool, size=args.size, replace=False)

    out.write_text("\n".join(map(str, sample)) + "\n")
    labels_out = out.with_name(out.name.replace("_pmids.txt", "_labels.csv"))
    with open(labels_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pmid", "label"])
        w.writerows([[int(p), ""] for p in sample])

    print(f"Population {len(population)}, excluded {len(excluded)}, pool {len(pool)}")
    print(f"{args.size} PMIDs (seed {args.seed}) -> {out} and {labels_out}")


if __name__ == "__main__":
    main()
