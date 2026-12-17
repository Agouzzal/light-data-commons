"""
Bulk version of src/fetch_availability.py for the Filter B screening output
(~140k papers with a PMCID; input --data, default the screening export in
data/filter_b/export/, outputs in data/filter_b/availability/). The extraction is the unchanged
extract_statement() of src/fetch_availability.py; only the downloading differs:

  * NCBI PMC efetch with BATCH PMCIDs per request (instead of one Europe PMC
    request per paper), global rate limit (< 3 requests/s, no API key, no e-mail);
  * each returned <article> is matched to its PMCID by its article-id
    (NCBI does not keep the request order), never by position;
  * a failed batch is retried, then split in halves; what still fails is
    recorded as "error" (retried on the next run), never as "no-fulltext";
  * progress is appended (fsync) to progress.jsonl after every batch, so the
    run can be killed and restarted at any time;
  * papers whose NCBI XML has no <body> can then be tried on Europe PMC
    (--europepmc, slow: one request per paper), as the original script does.

Usage:
  python -m src.fetch_availability_bulk run     [--data CSV] [--limit N]
  python -m src.fetch_availability_bulk europepmc
  python -m src.fetch_availability_bulk export  -> CSV in the format of
        data/availability_statements.csv (pmid, pmcid, label, fulltext, source, statement)
"""
import argparse
import csv
import gzip
import json
import os
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import requests

from src.fetch_availability import EUROPEPMC, extract_statement

NCBI_PMC = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TOOL = "lmic_screening"
BATCH = 20
WORKERS = 3
MAX_RPS = 2.5
DATA = "data/filter_b/export/screening_filter_b.csv"
OUT = "data/filter_b/availability"
RAW = "data/raw/fulltext_bulk"


class RateLimiter:
    def __init__(self, rps):
        self.gap, self.next, self.lock = 1.0 / rps, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            t = time.monotonic()
            if t < self.next:
                time.sleep(self.next - t)
            self.next = max(t, self.next) + self.gap


LIMIT = RateLimiter(MAX_RPS)
WRITE = threading.Lock()


def norm(pmcid):
    return "PMC" + str(pmcid).upper().replace("PMC", "").strip()


def load_rows(path, all_rows):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not all_rows:
        rows = [r for r in rows if str(r["label"]).strip() == "1"]
    return rows


def load_progress():
    done = {}
    p = f"{OUT}/progress.jsonl"
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue                       # torn last line after a crash
            done[d["pmcid"]] = d               # later lines win
    return done


def record(items):
    with WRITE, open(f"{OUT}/progress.jsonl", "a", encoding="utf-8") as f:
        for d in items:
            f.write(json.dumps(d) + "\n")
        f.flush()
        os.fsync(f.fileno())


def analyse(pmcid, article, source_api):
    """Same logic as fetch_availability: no <body> = no full text."""
    xml = ET.tostring(article)
    if article.find(".//body") is None:
        return {"pmcid": pmcid, "status": "no_body", "api": source_api}
    with gzip.open(f"{RAW}/{pmcid}.xml.gz", "wb") as f:
        f.write(xml)
    source, statement = extract_statement(article)
    return {"pmcid": pmcid, "status": "fulltext", "api": source_api,
            "source": source, "statement": statement}


def fetch_batch(pmcids, depth=0):
    """-> list of result dicts, one per requested PMCID."""
    err = None
    for attempt in range(3):
        LIMIT.wait()
        try:
            r = requests.post(NCBI_PMC, data={"db": "pmc", "retmode": "xml", "tool": TOOL,
                                              "id": ",".join(p[3:] for p in pmcids)},
                              timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            root = ET.fromstring(r.content)
            got = {}
            for art in root.iter("article"):
                ids = {x.get("pub-id-type"): (x.text or "").strip()
                       for x in art.findall("front/article-meta/article-id")}
                pid = ids.get("pmcid") or ids.get("pmc") or ids.get("pmcaid")
                if pid:
                    got[norm(pid)] = art
            out = []
            for p in pmcids:
                if p in got:
                    out.append(analyse(p, got[p], "ncbi"))
                else:
                    out.append({"pmcid": p, "status": "not_returned", "api": "ncbi"})
            return out
        except (requests.RequestException, ET.ParseError) as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(5 * 2 ** attempt)
    if len(pmcids) > 1 and depth < 5:
        h = len(pmcids) // 2
        return fetch_batch(pmcids[:h], depth + 1) + fetch_batch(pmcids[h:], depth + 1)
    return [{"pmcid": p, "status": "error", "api": "ncbi", "error": err} for p in pmcids]


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RAW, exist_ok=True)
    rows = load_rows(a.data, a.all)
    want = sorted({norm(r["pmcid"]) for r in rows if (r.get("pmcid") or "").strip()})
    done = load_progress()
    # final: fulltext / no_body; not_returned and error are retried on every run
    todo = [p for p in want if done.get(p, {}).get("status") not in ("fulltext", "no_body")]
    n_done = len(want) - len(todo)
    if a.limit:
        todo = todo[:a.limit]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    print(f"{len(rows)} papers, {len(want)} with PMCID, {n_done} already done, "
          f"{len(todo)} to fetch in {len(batches)} requests", flush=True)
    t0, n = time.time(), 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for res in ex.map(fetch_batch, batches):
            record(res)
            n += 1
            if n % 50 == 0 or n == len(batches):
                el = time.time() - t0
                print(f"  {n}/{len(batches)} requests ({el / 60:.1f} min, "
                      f"ETA {el / n * (len(batches) - n) / 60:.0f} min)", flush=True)
    summary()


def europepmc_one(pmcid):
    LIMIT.wait()
    try:
        r = requests.get(EUROPEPMC.format(pmcid), timeout=90)
        if r.status_code != 200 or not r.content.strip():
            return {"pmcid": pmcid, "status": "no_body", "api": "europepmc"}
        root = ET.fromstring(r.content)
        return analyse(pmcid, root, "europepmc")
    except (requests.RequestException, ET.ParseError) as e:
        return {"pmcid": pmcid, "status": "error", "api": "europepmc",
                "error": f"{type(e).__name__}: {e}"}


def cmd_europepmc(a):
    done = load_progress()
    todo = [p for p, d in done.items()
            if d["status"] in ("no_body", "not_returned") and d["api"] == "ncbi"]
    if a.limit:
        todo = todo[:a.limit]
    print(f"Europe PMC fallback for {len(todo)} papers", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        for k, res in enumerate(ex.map(europepmc_one, todo), 1):
            record([res])
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
    summary()


def summary():
    from collections import Counter
    done = load_progress()
    print("Status:", dict(Counter(d["status"] for d in done.values())))
    print("Source:", dict(Counter(d.get("source") for d in done.values()
                                  if d["status"] == "fulltext")))


def cmd_export(a):
    rows = load_rows(a.data, a.all)
    done = load_progress()
    out = f"{OUT}/availability_statements_filter_b.csv"
    n = {}
    with open(out + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pmid", "pmcid", "label", "fulltext",
                                          "source", "statement"])
        w.writeheader()
        for r in rows:
            pmcid = (r.get("pmcid") or "").strip()
            d = done.get(norm(pmcid)) if pmcid else None
            if not pmcid or (d and d["status"] in ("no_body", "not_returned")):
                fulltext, source, st = "no", "no-fulltext", ""
            elif d is None or d["status"] == "error":
                fulltext, source, st = "unknown", "error", ""   # not "no full text"
            else:
                fulltext, source, st = "yes", d["source"], d["statement"]
            n[source] = n.get(source, 0) + 1
            w.writerow({"pmid": r["pmid"], "pmcid": pmcid, "label": r["label"],
                        "fulltext": fulltext, "source": source, "statement": st})
    os.replace(out + ".tmp", out)
    print(n, "->", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "europepmc", "export", "summary"])
    p.add_argument("--data", default=DATA)
    p.add_argument("--all", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    {"run": cmd_run, "europepmc": cmd_europepmc, "export": cmd_export,
     "summary": lambda a: summary()}[a.command](a)


if __name__ == "__main__":
    main()
