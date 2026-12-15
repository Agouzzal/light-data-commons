"""Build a local preview of the catalogue from the team's DataCards.html template.

Replaces the embedded records by a sample of our cards (flat HTML format) and adds a
"Systematic screening" option to the record-source filter. Internal use only: the
cards contain published author names and e-mails.

    python -m src.datacards_preview --template ~/Downloads/DataCards.html \
        --cards data/filter_b/datacards/v1_llm/cards.jsonl --pmids-from data/filter_b/datacards/llm/pilot_sample.csv \
        --out data/filter_b/datacards/preview_pilot.html
"""
import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.datacards_v1 import to_html  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--cards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pmids-from", help="CSV with a pmid column (e.g. the pilot sample)")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    keep = None
    if a.pmids_from:
        keep = {r["pmid"] for r in csv.DictReader(open(a.pmids_from))}
    records = []
    for line in open(a.cards):
        c = json.loads(line)
        if keep is None or c["publications"][0]["pmid"] in keep:
            records.append(to_html(c))
            if keep is None and len(records) >= a.n:
                break
    html = open(os.path.expanduser(a.template), encoding="utf-8").read()
    data = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")
    html, n = re.subn(r'(<script type="application/json" id="dataset-records">).*?(</script>)',
                      lambda m: m.group(1) + data + m.group(2), html, count=1, flags=re.S)
    assert n == 1, "records block not found in template"
    html = html.replace('<option value="language">Language seeds</option>',
                        '<option value="language">Language seeds</option>'
                        '<option value="screening">Systematic screening</option>', 1)
    html = re.sub(r"\d+ dataset candidate records, populated from DataCards\.csv\.",
                  f"{len(records)} dataset candidate records from the systematic screening "
                  "(automatic extraction, internal preview).", html, count=1)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"{len(records)} cards -> {a.out}")


if __name__ == "__main__":
    main()
