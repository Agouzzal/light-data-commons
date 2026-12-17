"""Classify the supplementary files of each kept paper (stage 2, full corpus).

Regular expressions on the file captions and extensions give each file a category
(raw data, questionnaire, dataset, table, figure, code, ...) and a review priority
(high / possible / unclear). Metadata only, no download.

Input : data/filter_b/availability/availability_details_filter_b.csv
        (written by src.extract_availability_details; the cached JATS XML is read
        again when the file list in that CSV is truncated)
Output: data/filter_b/availability/supplementary_files_classified.csv    one row per file
        data/filter_b/availability/supplementary_articles_classified.csv one row per paper
        (read by src.availability_decision)

Run from the repository root: python -m src.classify_supplements
"""
import csv
import gzip
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from src.extract_availability_details import RAW, supplements

BASE = Path("data/filter_b/availability")
EXT = re.compile(r"\.(7z|[a-z][a-z0-9]{0,6})(?=[ )?#]|$)", re.I)
RULES = {
    "raw_or_individual": r"\b(?:raw|individual(?: participant| patient)?|patient level|participant level|subject level|unprocessed) data(?:sets?)?\b|\bipd\b",
    "questionnaire": r"\b(?:questionnaires?|survey instruments?|interview guides?|case (?:report|record) forms?|data collection forms?)\b",
    "methods": r"\b(?:methods?|methodology|protocols?|search strateg(?:y|ies)|checklists?|statistical analysis plan)\b",
    "dataset": r"\b(?:data ?sets?|source data|underlying data|data files?|supporting data|data used (?:for|in))\b",
    "aggregate": r"\b(?:summary statistics|aggregate[d]? data|descriptive statistics|pooled estimates|frequency distribution)\b",
    "table": r"\b(?:tables?|tab\.? ?s?\d+)\b",
    "figure": r"\b(?:figures?|figs?|graphs?|plots?|charts?|images?|maps?)\b",
    "code": r"\b(?:source code|analysis code|scripts?|statistical code)\b",
}
PATTERNS = {k: re.compile(v) for k, v in RULES.items()}
FORMATS = {
    "data_format": "csv tsv sav dta sas7bdat rds rdata xpt spss fastq fasta vcf",
    "spreadsheet": "xls xlsx xlsm ods",
    "media": "png jpg jpeg tif tiff gif svg eps mp4 mov avi wmv mpg",
    "archive": "zip rar gz tar 7z",
    "code": "r py do sas ipynb",
}


def classify(description):
    name = description.partition(" (")[0]
    extensions = EXT.findall(name.lower())
    ext = extensions[-1] if extensions else ""
    fmt = next((k for k, values in FORMATS.items() if ext in values.split()), "")
    text = re.sub(r"[^a-z0-9]+", " ", description.lower())
    text = re.sub(r"(?<=\d)(?=[a-z])", " ", text)
    hits = {key: m.group() for key, rx in PATTERNS.items() if (m := rx.search(text))}
    category = next(iter(hits), fmt or "unknown")
    # The flag prioritizes manual review, not verified availability.
    if fmt == "data_format" or (fmt == "spreadsheet" and "raw_or_individual" in hits):
        priority = "high"
    elif "dataset" in hits or "raw_or_individual" in hits or fmt == "spreadsheet":
        priority = "possible"
    else:
        priority = "unclear"
    return ext, category, priority, " | ".join(hits.values())


def entries(row):
    n = int(row["n_supplementary"] or 0)
    if not n:
        return []
    s = row["supplementary_files"]
    items = s.split(" | ")
    if len(items) != n or len(s) >= 3000:
        with gzip.open(Path(RAW) / (row["pmcid"] + ".xml.gz")) as f:
            items = supplements(ElementTree.parse(f).getroot())
    if len(items) != n:
        raise ValueError(row["pmcid"])
    return items


def main():
    levels = ["high", "possible", "unclear"]
    categories = [*dict.fromkeys([*RULES, *FORMATS]), "unknown"]
    files = Counter()
    papers = Counter()
    with (BASE / "availability_details_filter_b.csv").open(newline="", encoding="utf-8") as source, \
         (BASE / "supplementary_files_classified.csv").open("w", newline="", encoding="utf-8") as detail, \
         (BASE / "supplementary_articles_classified.csv").open("w", newline="", encoding="utf-8") as summary:
        fw, aw = csv.writer(detail), csv.writer(summary)
        fw.writerow(["pmid", "pmcid", "index", "extension", "category", "review_priority", "cues", "metadata"])
        aw.writerow(["pmid", "pmcid", "fulltext", "n_supplementary", "review_priority",
                     "n_high", "n_possible", "n_unclear", *categories])
        for row in csv.DictReader(source):
            ids = [row["pmid"], row["pmcid"]]
            items = entries(row)
            counts = Counter()
            for i, item in enumerate(items, 1):
                ext, cat, priority, cues = classify(item)
                fw.writerow([*ids, i, ext, cat, priority, cues, item])
                counts.update([cat, priority])
                files[cat] += 1
            default = "none_detected" if row["fulltext"] == "yes" else "no_fulltext"
            level = next((k for k in levels if counts[k]), default)
            papers[level] += 1
            aw.writerow([*ids, row["fulltext"], len(items), level,
                         *[counts[k] for k in [*levels, *categories]]])
    print(files, papers)


if __name__ == "__main__":
    main()
