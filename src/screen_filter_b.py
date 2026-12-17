"""
Large-scale LLM screening of the Filter B population with the Message Batches API.

The prompt, model and parameters are imported from src/llm_screening.py
(request_params), i.e. exactly the validated zero-shot experiment.
Thresholds are read from results/llm_screening/frozen_thresholds.json.

Separate, resumable commands (all state lives on disk under --root):

  collect        PMIDs from PubMed ESearch (date splitting, count checks)
                 or --from-file a frozen list (e.g. data/filter_b/pmids.txt)
  prepare        PubMed EFetch metadata (resumable parts of 200) and
                 batch request chunks (exact validated params)
  verify-prompt  re-fetch the 397 dev papers through this pipeline and compare
                 the request hashes with the cached validated requests
  estimate       budget estimate of what is left to submit
  submit         submit chunks (needs --yes; budget and queue guards)
  status         poll the submitted batches
  fetch          download the results of ended batches (raw JSONL, kept whole)
  reconcile      resolve submissions interrupted between create and ledger write
  retry          build retry chunks for failed papers (max attempts)
  export         final CSV (compatible with src/fetch_availability.py --data)
                 + coverage check that no PMID is lost

A paper whose processing failed is never excluded: its decision is
"not_screened" and it is kept (label = 1) for manual review.

  python -m src.screen_filter_b <command> [--root data/filter_b] [--fake]

--fake replaces the Anthropic API by a local simulator (dry-run, no cost).
"""
import argparse
import contextlib
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import random
import sys
import time
import uuid
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from src import llm_screening as L
from src.fetch_pubmed import parse_article

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "lmic_screening"          # NCBI tool name; no e-mail is sent
NCBI_PAUSE = 0.4                 # < 3 requests/s without an API key
EFETCH_BATCH = 200
DATE_START, DATE_END = dt.date(2010, 1, 1), dt.date(2026, 10, 17)   # as in the original collection script
QUERY_FILE = "report/data/filter_b_query.txt"   # exact Filter B query (SHA-256 7a67c4cb...)

CHUNK_SIZE = 10_000              # requests per batch (API max 100,000)
MAX_BATCH_BYTES = 200 * 2**20    # API max 256 MB per batch
QUEUE_LIMIT = 200_000            # Start tier: batch requests in processing queue
MAX_ATTEMPTS = 3
NON_RETRYABLE = {"invalid_request_error"}
META_COLS = ["pmid", "title", "abstract", "affiliations", "mesh", "keywords",
             "pub_types", "journal", "year", "doi", "pmcid"]
ROOT = "data/filter_b"


# ------------------------------------------------------------------ helpers
def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, text):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    atomic_write(path, json.dumps(obj, indent=1, default=str))


class Paths:
    def __init__(self, root):
        self.root = root
        self.pmids = f"{root}/pmids.txt"
        self.collect = f"{root}/collect.json"
        self.meta = f"{root}/meta"
        self.chunks = f"{root}/chunks"
        self.results = f"{root}/results"
        self.ledger = f"{root}/ledger.jsonl"
        self.export = f"{root}/export"
        self.lock = f"{root}/.lock"
        for d in (root, self.meta, self.chunks, self.results, self.export):
            os.makedirs(d, exist_ok=True)


try:                      # file lock: fcntl on Linux/macOS, msvcrt on Windows
    import fcntl
except ImportError:
    fcntl = None
    import msvcrt


@contextlib.contextmanager
def locked(P):
    """One process at a time per root (prevents parallel submits)."""
    f = open(P.lock, "w", encoding="utf-8")
    try:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except (BlockingIOError, OSError):
        sys.exit("Another screen_filter_b process holds the lock on this root.")
    try:
        yield
    finally:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_UN)
        else:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        f.close()


def read_pmids(P):
    if not os.path.exists(P.pmids):
        sys.exit("No pmids.txt: run collect first.")
    return [int(x) for x in open(P.pmids, encoding="utf-8").read().split()]


# ------------------------------------------------------------------ ledger
def ledger_append(P, event):
    event = {"ts": now(), **event}
    with open(P.ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()
        os.fsync(f.fileno())


def ledger_read(P):
    if not os.path.exists(P.ledger):
        return []
    out = []
    for line in open(P.ledger, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))   # a torn last line would raise: fsync per event
    return out


def chunk_states(P):
    """chunk -> {'state': submitting|submitted|abandoned, 'batch_id', 'attempt_id'}.
    A chunk is 'submitting' if create() may have been called but no batch id was
    recorded (crash): it must be reconciled before anything else is submitted."""
    st = {}
    for e in ledger_read(P):
        c = e.get("chunk")
        if e["event"] == "submitting":
            st[c] = {"state": "submitting", "attempt_id": e["attempt_id"], "ts": e["ts"]}
        elif e["event"] in ("submitted", "reconciled"):
            st[c] = {"state": "submitted", "batch_id": e["batch_id"], "ts": e["ts"]}
        elif e["event"] == "abandoned":
            st[c] = {"state": "abandoned", "ts": e["ts"]}
        elif e["event"] == "create_failed":
            st[c] = {"state": "create_failed", "ts": e["ts"], "error": e.get("error")}
    return st


def batch_status_file(P):
    return f"{P.root}/batch_status.json"


def load_batch_status(P):
    p = batch_status_file(P)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


# ------------------------------------------------------------------ NCBI
def ncbi_post(endpoint, data, tries=6):
    data = {**data, "tool": TOOL}
    for k in range(tries):
        try:
            r = requests.post(f"{EUTILS}/{endpoint}", data=data, timeout=120)
            r.raise_for_status()
            time.sleep(NCBI_PAUSE)
            return r
        except requests.RequestException as e:
            wait = 2 ** k
            print(f"  NCBI error ({e}); retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"NCBI {endpoint} failed after {tries} tries")


def esearch(term, retmax):
    r = ncbi_post("esearch.fcgi", {"db": "pubmed", "term": term, "retmax": retmax,
                                   "retmode": "json"}).json()["esearchresult"]
    if "ERROR" in r or r.get("errorlist", {}).get("phrasesnotfound") or \
            r.get("errorlist", {}).get("fieldsnotfound"):
        raise RuntimeError(f"ESearch error: {r.get('ERROR') or r.get('errorlist')}")
    return int(r["count"]), r.get("idlist", []), r.get("warninglist")


def get_pmids(query, start, end, field="dp", extra="", log=None):
    """Port of the team's original collection script: recursive date splitting (ESearch returns at
    most 10,000 ids), crdt fallback for one [dp] day above 10,000."""
    term = f'({query}){extra} AND ("{start:%Y/%m/%d}"[{field}] : "{end:%Y/%m/%d}"[{field}])'
    count, _, _ = esearch(term, 0)
    if count > 10_000:
        if start == end:
            if field != "dp":
                raise RuntimeError("More than 10,000 records on one creation day")
            return get_pmids(query, dt.date(1940, 1, 1), dt.date.today(), "crdt",
                             f' AND "{start:%Y/%m/%d}"[dp]', log)
        mid = start + (end - start) // 2
        return (get_pmids(query, start, mid, field, extra, log)
                + get_pmids(query, mid + dt.timedelta(days=1), end, field, extra, log))
    if count == 0:
        return []
    count2, ids, _ = esearch(term, count)
    if len(ids) != count or count2 != count:
        raise RuntimeError(f"Incomplete retrieval {start}..{end} {field}: {len(ids)}/{count}")
    if log is not None:
        log.append({"start": str(start), "end": str(end), "field": field,
                    "extra": extra, "count": count})
    print(f"  {start} .. {end} [{field}]{extra}: {count}", flush=True)
    return ids


def cmd_collect(P, a):
    if os.path.exists(P.pmids) and not a.force:
        sys.exit(f"{P.pmids} exists (use --force only before any submission).")
    if a.force and ledger_read(P):
        sys.exit("Refused: batches were already submitted from this PMID list.")
    query = open(QUERY_FILE, encoding="utf-8").read().strip()
    info = {"collected_at": now(), "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "query_chars": len(query)}
    if a.from_file:
        raw = open(a.from_file, encoding="utf-8").read().split()
        bad = [x for x in raw if not x.isdigit()]
        if bad:
            sys.exit(f"Non-numeric PMIDs in {a.from_file}: {bad[:5]}")
        pmids = sorted({int(x) for x in raw})
        info.update({"source": "file", "file": a.from_file, "file_sha256": sha256_file(a.from_file),
                     "lines": len(raw), "duplicates": len(raw) - len(pmids)})
    else:
        term = f'({query}) AND ("{DATE_START:%Y/%m/%d}"[dp] : "{DATE_END:%Y/%m/%d}"[dp])'
        total, _, warn = esearch(term, 0)
        log = []
        ids = get_pmids(query, DATE_START, DATE_END, log=log)
        total_after, _, _ = esearch(term, 0)
        pmids = sorted({int(x) for x in ids})
        info.update({"source": "esearch", "dp_range": [str(DATE_START), str(DATE_END)],
                     "count_before": total, "count_after": total_after,
                     "ids_returned": len(ids), "unique": len(pmids),
                     "leaf_queries": len(log), "warnings": warn, "leaves": log})
        # [dp] matches print AND electronic dates: a record can fall in two date
        # slices, so raw ids overlap; completeness = unique ids == overall count.
        if not (len(pmids) == total == total_after):
            write_json(P.collect + ".failed", info)
            sys.exit(f"Count mismatch (PubMed changed during collection?): "
                     f"before {total}, after {total_after}, ids {len(ids)}, unique {len(pmids)}")
    info["n_pmids"] = len(pmids)
    info["pmids_sha256"] = hashlib.sha256("\n".join(map(str, pmids)).encode()).hexdigest()
    if a.compare:
        ref = {int(x) for x in open(a.compare, encoding="utf-8").read().split()}
        s = set(pmids)
        info["compare"] = {"file": a.compare, "n_ref": len(ref), "common": len(s & ref),
                           "only_new": len(s - ref), "only_ref": len(ref - s)}
        atomic_write(f"{P.root}/only_new.txt", "\n".join(map(str, sorted(s - ref))))
        atomic_write(f"{P.root}/only_ref.txt", "\n".join(map(str, sorted(ref - s))))
    atomic_write(P.pmids, "\n".join(map(str, pmids)) + "\n")
    write_json(P.collect, info)
    print(json.dumps({k: v for k, v in info.items() if k != "leaves"}, indent=1))


# ------------------------------------------------------------------ prepare
def part_path(P, i):
    return f"{P.meta}/part_{i:05d}.csv"


def fetch_meta(P, pmids, limit_parts=None):
    """EFetch in parts of 200; a part is done when its CSV exists (atomic).
    PMIDs that PubMed does not return are listed in the part's .missing file."""
    parts = [pmids[i:i + EFETCH_BATCH] for i in range(0, len(pmids), EFETCH_BATCH)]
    manifest = f"{P.meta}/manifest.json"
    sig = hashlib.sha256("\n".join(map(str, pmids)).encode()).hexdigest()
    if os.path.exists(manifest):
        if json.load(open(manifest, encoding="utf-8"))["pmids_sha256"] != sig:
            sys.exit("meta/ was built from another PMID list; refusing to mix.")
    else:
        write_json(manifest, {"pmids_sha256": sig, "n": len(pmids), "part_size": EFETCH_BATCH})
    todo = [i for i in range(len(parts)) if not os.path.exists(part_path(P, i))]
    if limit_parts is not None:
        todo = todo[:limit_parts]
    print(f"EFetch: {len(parts)} parts, {len(parts) - len(todo)} already done, {len(todo)} to do",
          flush=True)
    t0 = time.time()
    for k, i in enumerate(todo):
        chunk = parts[i]
        wanted = set(chunk)
        r = ncbi_post("efetch.fcgi", {"db": "pubmed", "id": ",".join(map(str, chunk)),
                                      "retmode": "xml"})
        root = ET.fromstring(r.content)
        rows = {}
        for art in root.findall("PubmedArticle"):
            d = parse_article(art)
            if d["pmid"].isdigit() and int(d["pmid"]) in wanted:
                rows[int(d["pmid"])] = d
        missing = [p for p in chunk if p not in rows]
        atomic_write(part_path(P, i).replace(".csv", ".missing"),
                     "\n".join(map(str, missing)))
        tmp = part_path(P, i) + f".{os.getpid()}.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=META_COLS)
            w.writeheader()
            for p in chunk:
                if p in rows:
                    w.writerow(rows[p])
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, part_path(P, i))
        if (k + 1) % 25 == 0 or k + 1 == len(todo):
            el = time.time() - t0
            print(f"  {k + 1}/{len(todo)} parts ({el / 60:.1f} min, "
                  f"ETA {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min)", flush=True)
    return len(parts)


def load_meta(P):
    """Read the parts the same way the validated experiment read labeled_500.csv
    (pandas.read_csv defaults), so request_params(row) gives the same text."""
    files = sorted(glob.glob(f"{P.meta}/part_*.csv"))
    meta = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else \
        pd.DataFrame(columns=META_COLS)
    missing = []
    for f in sorted(glob.glob(f"{P.meta}/part_*.missing")):
        missing += [int(x) for x in open(f, encoding="utf-8").read().split()]
    return meta, missing


def has_text(v):
    return not (pd.isna(v) or str(v).strip() == "")


def write_chunk(P, name, rows, kind):
    path = f"{P.chunks}/{name}.jsonl"
    if os.path.exists(path):
        sys.exit(f"{path} already exists")
    tmp = path + f".{os.getpid()}.tmp"
    pmids, hashes = [], []
    with open(tmp, "w", encoding="utf-8") as f:
        for _, row in rows.iterrows():
            params = L.request_params(row)
            pmid = int(row["pmid"])
            f.write(json.dumps({"custom_id": f"pmid-{pmid}", "params": params}) + "\n")
            pmids.append(pmid)
            hashes.append(L.params_hash(params))
        f.flush()
        os.fsync(f.fileno())
    size = os.path.getsize(tmp)
    if size > MAX_BATCH_BYTES:
        os.remove(tmp)
        sys.exit(f"Chunk {name} is {size / 2**20:.0f} MB > limit; lower CHUNK_SIZE")
    os.replace(tmp, path)
    write_json(f"{P.chunks}/{name}.json",
               {"chunk": name, "kind": kind, "n": len(pmids), "bytes": size,
                "sha256": sha256_file(path), "pmids": pmids, "params_hashes": hashes,
                "model": L.MODEL, "effort": L.EFFORT, "max_tokens": L.MAX_TOKENS,
                "created": now()})
    return size


def chunk_manifests(P):
    return {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf-8"))
            for f in sorted(glob.glob(f"{P.chunks}/*.json"))}


def cmd_prepare(P, a):
    pmids = read_pmids(P)
    if a.sample:
        pmids = sorted(random.Random(a.seed).sample(pmids, a.sample))
        atomic_write(P.pmids, "\n".join(map(str, pmids)) + "\n")   # dry-run root only
        print(f"Sampled {len(pmids)} PMIDs (dry-run root)")
    with locked(P):
        n_parts = fetch_meta(P, pmids, a.limit_parts)
        if len(glob.glob(f"{P.meta}/part_*.csv")) < n_parts:
            print("Metadata incomplete; rerun prepare to resume. No chunk built.")
            return
        meta, missing = load_meta(P)
        if chunk_manifests(P):
            print("Chunks already exist; not rebuilt (append-only).")
            return
        ok = meta[meta["abstract"].map(has_text)].sort_values("pmid").reset_index(drop=True)
        no_abs = meta[~meta["abstract"].map(has_text)]["pmid"].astype(int).tolist()
        atomic_write(f"{P.root}/not_screened_no_abstract.txt", "\n".join(map(str, no_abs)))
        atomic_write(f"{P.root}/not_screened_no_metadata.txt", "\n".join(map(str, missing)))
        total = 0
        for k, i in enumerate(range(0, len(ok), CHUNK_SIZE)):
            total += write_chunk(P, f"c{k:05d}", ok.iloc[i:i + CHUNK_SIZE], "initial")
        n_chunks = len(chunk_manifests(P))
        assert len(ok) + len(no_abs) + len(missing) == len(pmids)
        print(f"{len(pmids)} PMIDs: {len(ok)} to screen in {n_chunks} chunks "
              f"({total / 2**20:.0f} MB), {len(no_abs)} without abstract, "
              f"{len(missing)} without metadata (both kept as not_screened)")


# ------------------------------------------------------------------ verify
def cmd_verify_prompt(P, a):
    """Same text and parameters as the validated experiment?
    (1) code: request_params(labeled_500 row) vs cached validated hash;
    (2) data: request_params(fresh EFetch row through this pipeline) vs cached hash.
    Only the 397 dev papers are used (the final test is not touched)."""
    dev = L.load_dev()
    cached = {}
    for f in glob.glob(f"{L.RAW}/*.json"):
        r = json.load(open(f, encoding="utf-8"))
        cached[int(r["pmid"])] = (r["params_hash"], r["model"], r["effort"])
    code_ok = sum(L.params_hash(L.request_params(r)) == cached[int(r["pmid"])][0]
                  for _, r in dev.iterrows())
    pm = sorted(dev["pmid"].astype(int))
    if not os.path.exists(P.pmids):
        atomic_write(P.pmids, "\n".join(map(str, pm)) + "\n")
    fetch_meta(P, read_pmids(P))
    meta, missing = load_meta(P)
    meta = meta.set_index("pmid")
    rows, diffs = [], []
    for _, r in dev.iterrows():
        p = int(r["pmid"])
        if p not in meta.index:
            rows.append({"pmid": p, "same": False, "why": "missing"})
            continue
        new = meta.loc[p].copy()
        new["pmid"] = p
        same = L.params_hash(L.request_params(new)) == cached[p][0]
        why = ""
        if not same:
            fields = [c for c in ("title", "abstract", "affiliations", "mesh")
                      if (str(r[c]) if has_text(r[c]) else "") != (str(new[c]) if has_text(new[c]) else "")]
            why = ",".join(fields)
            diffs.append(p)
        rows.append({"pmid": p, "same": same, "why": why})
    out = pd.DataFrame(rows)
    out.to_csv(f"{P.root}/verify_prompt.csv", index=False)
    models = {v[1:] for v in cached.values()}
    rep = {"dev_papers": len(dev), "code_path_identical": int(code_ok),
           "fresh_fetch_identical": int(out["same"].sum()),
           "fresh_fetch_differs_by_field": out.loc[~out["same"], "why"].value_counts().to_dict(),
           "cached_model_effort": sorted(models),
           "script_model_effort": [L.MODEL, L.EFFORT], "max_tokens": L.MAX_TOKENS}
    write_json(f"{P.root}/verify_prompt.json", rep)
    print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------ costs
def token_model():
    """Tokens per character and mean output tokens measured on the dev run."""
    dev = L.load_dev().set_index("pmid")
    tin = tout = chars = 0
    for f in glob.glob(f"{L.RAW}/*.json"):
        r = json.load(open(f, encoding="utf-8"))
        u = r["response"]["usage"]
        tin += u["input_tokens"]
        tout += u["output_tokens"]
        row = dev.loc[int(r["pmid"])].copy()
        row["pmid"] = int(r["pmid"])
        chars += len(L.SYSTEM) + len(L.user_message(row))
    n = len(glob.glob(f"{L.RAW}/*.json"))
    return tin / chars, tout / n


def chunk_cost(manifest, P, ratio, out_mean, margin=1.2):
    # input tokens from the stored request text, output from the dev mean, +20 %
    chars = 0
    with open(f"{P.chunks}/{manifest['chunk']}.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)["params"]
            chars += len(p["system"]) + len(p["messages"][0]["content"])
    tin = chars * ratio
    tout = manifest["n"] * out_mean
    return margin * (tin * L.PRICE_IN + tout * L.PRICE_OUT) / 1e6 * L.BATCH_DISCOUNT


def spent_usd(P):
    tin = tout = 0
    for f in glob.glob(f"{P.results}/*.jsonl"):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["result"]["type"] == "succeeded":
                u = r["result"]["message"]["usage"]
                tin += u.get("input_tokens", 0) + (u.get("cache_creation_input_tokens") or 0)
                tout += u.get("output_tokens", 0)
    return (tin * L.PRICE_IN + tout * L.PRICE_OUT) / 1e6 * L.BATCH_DISCOUNT, tin, tout


def cmd_estimate(P, a):
    ratio, out_mean = token_model()
    st = chunk_states(P)
    man = chunk_manifests(P)
    todo = [m for c, m in man.items() if st.get(c, {}).get("state") in (None, "abandoned", "create_failed")]
    cost = sum(chunk_cost(m, P, ratio, out_mean) for m in todo)
    spent, _, _ = spent_usd(P)
    print(f"tokens/char {ratio:.4f}, mean output {out_mean:.0f} tokens (dev run)")
    print(f"{len(todo)} chunks / {sum(m['n'] for m in todo)} requests still to submit: "
          f"~${cost:.2f} (batch price, +20 % margin); already spent ${spent:.2f}")


# ------------------------------------------------------------------ API client
def as_dict(x):
    return x if isinstance(x, dict) else json.loads(x.to_json())


def get_client(a, P):
    if a.fake:
        return FakeClient(f"{P.root}/fake_api")
    import anthropic
    return anthropic.Anthropic(max_retries=5)


def in_flight(P, client):
    """Requests still in the processing queue for our own batches."""
    status = load_batch_status(P)
    n = 0
    for c, s in chunk_states(P).items():
        if s["state"] == "submitted":
            b = status.get(s["batch_id"])
            if b is None or b["processing_status"] != "ended":
                b = as_dict(client.messages.batches.retrieve(s["batch_id"]))
                status[s["batch_id"]] = b
                n += b["request_counts"]["processing"]
    write_json(batch_status_file(P), status)
    return n


def cmd_submit(P, a):
    if not a.yes:
        sys.exit("Paid action: rerun with --yes (and --max-chunks / --budget-usd).")
    client = get_client(a, P)
    with locked(P):
        st = chunk_states(P)
        pending = [c for c, s in st.items() if s["state"] == "submitting"]
        if pending:
            sys.exit(f"Interrupted submission(s) {pending}: run reconcile first "
                     "(a batch may already exist; resubmitting could duplicate it).")
        man = chunk_manifests(P)
        if not man:
            sys.exit("No chunk: run prepare first.")
        submitted_pmids = set()
        for c, s in st.items():
            if s["state"] == "submitted" and man[c]["kind"] == "initial":
                submitted_pmids |= set(man[c]["pmids"])
        todo = [c for c in man if st.get(c, {}).get("state") in (None, "abandoned", "create_failed")]
        todo = todo[:a.max_chunks]
        if not todo:
            print("Nothing to submit.")
        ratio, out_mean = token_model()
        spent, _, _ = spent_usd(P)
        # actual cost of fetched batches + estimate for batches still running
        committed = spent + sum(
            chunk_cost(man[c], P, ratio, out_mean) for c, s in st.items()
            if s["state"] == "submitted"
            and not os.path.exists(f"{P.results}/{s['batch_id']}.jsonl"))
        queue = in_flight(P, client)
        for c in todo:
            m = man[c]
            if m["kind"] == "initial" and submitted_pmids & set(m["pmids"]):
                sys.exit(f"{c}: PMIDs already submitted in another initial chunk")
            if sha256_file(f"{P.chunks}/{c}.jsonl") != m["sha256"]:
                sys.exit(f"{c}: file changed since prepare (sha256 mismatch)")
            cost = chunk_cost(m, P, ratio, out_mean)
            if a.budget_usd is not None and committed + cost > a.budget_usd:
                print(f"Stop before {c}: estimated total ${committed + cost:.2f} would exceed "
                      f"budget ${a.budget_usd:.2f} (spent so far ${spent:.2f}).")
                break
            if queue + m["n"] > a.queue_limit:
                print(f"Stop before {c}: queue {queue} + {m['n']} > {a.queue_limit}. "
                      "Submit again when batches have ended.")
                break
            reqs = [json.loads(line) for line in open(f"{P.chunks}/{c}.jsonl", encoding="utf-8")]
            assert [int(r["custom_id"][5:]) for r in reqs] == m["pmids"]
            attempt = uuid.uuid4().hex
            ledger_append(P, {"event": "submitting", "chunk": c, "attempt_id": attempt,
                              "n": m["n"], "est_usd": round(cost, 4)})
            try:
                b = as_dict(client.messages.batches.create(requests=reqs))
            except Exception as e:          # noqa: BLE001 — recorded, then stop
                # create may have reached the server: keep the chunk blocked
                # until reconcile decides (no blind resubmission).
                print(f"{c}: create raised {type(e).__name__}: {e}. Run reconcile.")
                ledger_append(P, {"event": "create_raised", "chunk": c, "attempt_id": attempt,
                                  "error": f"{type(e).__name__}: {e}"})
                sys.exit(1)
            if os.environ.get("SCREEN_CRASH_AFTER_CREATE"):        # dry-run crash test
                os._exit(17)
            ledger_append(P, {"event": "submitted", "chunk": c, "attempt_id": attempt,
                              "batch_id": b["id"], "created_at": str(b.get("created_at"))})
            committed += cost
            queue += m["n"]
            print(f"{c}: {m['n']} requests -> {b['id']} (est. ${cost:.2f})", flush=True)


def cmd_reconcile(P, a):
    """For each chunk stuck in 'submitting', look for a batch of ours created around
    that time with the same request count that is not in the ledger yet."""
    client = get_client(a, P)
    with locked(P):
        st = chunk_states(P)
        man = chunk_manifests(P)
        known = {s["batch_id"] for s in st.values() if s["state"] == "submitted"}
        stuck = {c: s for c, s in st.items() if s["state"] == "submitting"}
        if not stuck:
            print("Nothing to reconcile.")
        api = [as_dict(b) for b in client.messages.batches.list(limit=100)]
        for c, s in stuck.items():
            t = dt.datetime.fromisoformat(s["ts"])
            cands = []
            for b in api:
                if b["id"] in known:
                    continue
                created = dt.datetime.fromisoformat(str(b["created_at"]).replace("Z", "+00:00"))
                total = sum(b["request_counts"].values())
                if -120 <= (created - t).total_seconds() <= 1800 and total == man[c]["n"]:
                    cands.append(b)
            if len(cands) == 1:
                ledger_append(P, {"event": "reconciled", "chunk": c, "batch_id": cands[0]["id"],
                                  "attempt_id": s["attempt_id"]})
                known.add(cands[0]["id"])
                print(f"{c}: found existing batch {cands[0]['id']} (no resubmission needed)")
            elif not cands:
                age = (dt.datetime.now(dt.timezone.utc) - t).total_seconds()
                if age < 1800 and not a.force:
                    print(f"{c}: no batch found yet ({age:.0f}s ago); retry reconcile later.")
                else:
                    ledger_append(P, {"event": "abandoned", "chunk": c,
                                      "attempt_id": s["attempt_id"]})
                    print(f"{c}: no batch was created; chunk can be submitted again.")
            else:
                print(f"{c}: {len(cands)} candidate batches {[b['id'] for b in cands]}: "
                      "resolve by hand (do not resubmit).")
        # Batches of ours that are unknown to the ledger (should never happen)
        orphans = [b["id"] for b in api if b["id"] not in known and
                   not any(b["id"] == e.get("batch_id") for e in ledger_read(P))]
        if orphans:
            print(f"Note: API batches not in this ledger (other projects/roots?): {orphans}")


def cmd_status(P, a):
    client = get_client(a, P)
    status = load_batch_status(P)
    rows = []
    for c, s in chunk_states(P).items():
        if s["state"] != "submitted":
            rows.append({"chunk": c, "state": s["state"]})
            continue
        b = status.get(s["batch_id"])
        if b is None or b["processing_status"] != "ended":
            b = as_dict(client.messages.batches.retrieve(s["batch_id"]))
            status[s["batch_id"]] = b
        fetched = os.path.exists(f"{P.results}/{s['batch_id']}.jsonl")
        rows.append({"chunk": c, "batch_id": s["batch_id"], "state": b["processing_status"],
                     **b["request_counts"], "fetched": fetched})
    write_json(batch_status_file(P), status)
    man = chunk_manifests(P)
    unsub = [c for c in man if c not in {r["chunk"] for r in rows}]
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False) if rows else "No submission yet.")
    print(f"{len(unsub)} chunk(s) never submitted.")
    spent, tin, tout = spent_usd(P)
    print(f"Spent (fetched results, batch price): ${spent:.2f} ({tin} in / {tout} out tokens)")


def cmd_fetch(P, a):
    client = get_client(a, P)
    man = chunk_manifests(P)
    with locked(P):
        for c, s in chunk_states(P).items():
            if s["state"] != "submitted":
                continue
            bid = s["batch_id"]
            path = f"{P.results}/{bid}.jsonl"
            if os.path.exists(path):
                continue
            b = as_dict(client.messages.batches.retrieve(bid))
            if b["processing_status"] != "ended":
                print(f"{c} {bid}: {b['processing_status']} {b['request_counts']}")
                continue
            tmp = path + f".{os.getpid()}.tmp"
            ids = []
            with open(tmp, "w", encoding="utf-8") as f:
                for r in client.messages.batches.results(bid):
                    d = as_dict(r)
                    d["_batch_id"], d["_chunk"] = bid, c
                    ids.append(d["custom_id"])
                    f.write(json.dumps(d) + "\n")
                f.flush()
                os.fsync(f.fileno())
            expected = {f"pmid-{p}" for p in man[c]["pmids"]}
            got = set(ids)
            if len(ids) != len(got) or got - expected:
                os.remove(tmp)
                sys.exit(f"{bid}: duplicate or foreign custom_ids in results; not saved")
            os.replace(tmp, path)
            ledger_append(P, {"event": "fetched", "chunk": c, "batch_id": bid,
                              "n_results": len(ids), "n_missing": len(expected - got)})
            print(f"{c} {bid}: {len(ids)} results saved, {len(expected - got)} missing")


# ------------------------------------------------------------------ results
def parse_result(d):
    """-> (status, fields). status 'ok' only for a complete, schema-valid answer."""
    res = d["result"]
    if res["type"] == "errored":
        err = (res.get("error") or {}).get("error") or res.get("error") or {}
        return f"errored:{err.get('type', 'unknown')}", {}
    if res["type"] != "succeeded":
        return res["type"], {}                     # expired / canceled
    msg = res["message"]
    if msg.get("stop_reason") != "end_turn":
        return f"stop:{msg.get('stop_reason')}", {}
    text = next((b["text"] for b in msg.get("content", []) if b.get("type") == "text"), None)
    try:
        out = json.loads(text)
        raw = float(out["eligibility_score"])
        score = min(max(raw, 0.0), 1.0)          # clipped as in the validated evaluation
        f = {"score": score, "score_clipped": raw != score, "llm_eligible": bool(out["eligible"]),
             "human_health": out["human_health"]["decision"], "lmic": out["lmic"]["decision"],
             "new_dataset": out["new_dataset"]["decision"],
             "lmic_countries": "; ".join(out["lmic"]["countries_of_data_collection"]),
             "hh_why": out["human_health"]["justification"],
             "lmic_why": out["lmic"]["justification"],
             "nd_why": out["new_dataset"]["justification"]}
    except (TypeError, KeyError, ValueError, json.JSONDecodeError):
        return "invalid_output", {}
    return "ok", {**f, "input_tokens": msg["usage"]["input_tokens"],
                  "output_tokens": msg["usage"]["output_tokens"], "model": msg.get("model")}


def paper_state(P):
    """pmid -> state over all attempts, in submission order."""
    man = chunk_manifests(P)
    st = chunk_states(P)
    order = [e["chunk"] for e in ledger_read(P) if e["event"] in ("submitted", "reconciled")]
    state, attempts, dup_ok = {}, {}, []
    for c in order:
        bid = st[c]["batch_id"]
        path = f"{P.results}/{bid}.jsonl"
        if not os.path.exists(path):
            for p in man[c]["pmids"]:
                if state.get(p, {}).get("status") != "ok":
                    state[p] = {"status": "in_flight", "batch_id": bid}
            continue
        seen = set()
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            p = int(d["custom_id"][5:])
            seen.add(p)
            s, f = parse_result(d)
            attempts[p] = attempts.get(p, 0) + 1
            if state.get(p, {}).get("status") == "ok":
                if s == "ok":
                    dup_ok.append(p)                  # keep the first answer
                continue
            state[p] = {"status": s, "batch_id": bid, "chunk": c, **f}
        for p in set(man[c]["pmids"]) - seen:
            attempts[p] = attempts.get(p, 0) + 1
            if state.get(p, {}).get("status") != "ok":
                state[p] = {"status": "missing_result", "batch_id": bid, "chunk": c}
    for c, m in man.items():
        if st.get(c, {}).get("state") != "submitted":
            for p in m["pmids"]:
                state.setdefault(p, {"status": "not_submitted", "chunk": c})
    for p, n in attempts.items():
        state[p]["attempts"] = n
    return state, dup_ok


def cmd_retry(P, a):
    with locked(P):
        state, _ = paper_state(P)
        queued = set()
        st = chunk_states(P)
        for c, m in chunk_manifests(P).items():
            if m["kind"] == "retry" and st.get(c, {}).get("state") != "submitted":
                queued |= set(m["pmids"])
        bad = {p: s for p, s in state.items()
               if s["status"] not in ("ok", "in_flight", "not_submitted")}
        retry = [p for p, s in bad.items()
                 if s.get("attempts", 0) < a.max_attempts and p not in queued
                 and s["status"].split(":")[-1] not in NON_RETRYABLE]
        final = {p: s["status"] for p, s in bad.items() if p not in retry and p not in queued}
        print(f"Failed papers: {len(bad)}; to retry: {len(retry)}; "
              f"given up (max attempts / non-retryable): {len(final)}; already queued: {len(queued)}")
        print(pd.Series([s["status"] for s in bad.values()]).value_counts().to_string()
              if bad else "")
        if not retry:
            return
        meta, _ = load_meta(P)
        rows = meta[meta["pmid"].isin(retry)].sort_values("pmid")
        k = len([c for c in chunk_manifests(P) if c.startswith("r")])
        for i in range(0, len(rows), CHUNK_SIZE):
            name = f"r{k:05d}"
            write_chunk(P, name, rows.iloc[i:i + CHUNK_SIZE], "retry")
            print(f"{name}: {min(CHUNK_SIZE, len(rows) - i)} papers (submit with submit --yes)")
            k += 1


def cmd_export(P, a):
    thr = json.load(open(L.FROZEN, encoding="utf-8"))
    assert thr["model"] == L.MODEL
    t_main, t_alt = float(thr["thresholds"]["0.98"]), float(thr["thresholds"]["0.95"])
    pmids = read_pmids(P)
    meta, missing = load_meta(P)
    missing = set(missing)
    meta = meta.set_index("pmid")
    state, dup_ok = paper_state(P)
    no_abs = {int(x) for x in open(f"{P.root}/not_screened_no_abstract.txt", encoding="utf-8").read().split()} \
        if os.path.exists(f"{P.root}/not_screened_no_abstract.txt") else set()
    labeled = set(pd.read_csv("data/labeled_500.csv")["pmid"].astype(int))
    rows = []
    for p in pmids:
        if p in missing:
            s = {"status": "no_metadata"}
        elif p in no_abs:
            s = {"status": "no_abstract"}
        else:
            s = state.get(p, {"status": "not_prepared"})
        m = meta.loc[p] if p in meta.index else {}
        ok = s["status"] == "ok"
        dec = ("keep" if s["score"] >= t_main else "exclude") if ok else "not_screened"
        dec_alt = ("keep" if s["score"] >= t_alt else "exclude") if ok else "not_screened"
        rows.append({"pmid": p, "pmcid": m.get("pmcid", "") if len(m) else "",
                     "doi": m.get("doi", "") if len(m) else "",
                     "title": m.get("title", "") if len(m) else "",
                     "year": m.get("year", "") if len(m) else "",
                     "label": int(dec != "exclude"),
                     "decision": dec, "decision_alt95": dec_alt, "status": s["status"],
                     "score": s.get("score"), "llm_eligible": s.get("llm_eligible"),
                     "human_health": s.get("human_health"), "lmic": s.get("lmic"),
                     "new_dataset": s.get("new_dataset"), "lmic_countries": s.get("lmic_countries"),
                     "hh_why": s.get("hh_why"), "lmic_why": s.get("lmic_why"),
                     "nd_why": s.get("nd_why"), "attempts": s.get("attempts", 0),
                     "batch_id": s.get("batch_id"), "in_labeled_500": p in labeled})
    df = pd.DataFrame(rows)
    df["pmcid"] = df["pmcid"].fillna("")
    # coverage: every collected PMID exactly once, nothing extra
    assert df["pmid"].is_unique and set(df["pmid"]) == set(pmids) and len(df) == len(pmids)
    assert not ((df["status"] != "ok") & (df["decision"] == "exclude")).any()
    out = f"{P.export}/screening_filter_b.csv"
    tmp = out + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, out)
    spent, tin, tout = spent_usd(P)
    summary = {"exported": now(), "n_pmids": len(df), "threshold_main_98": t_main,
               "threshold_alt_95": t_alt, "status": df["status"].value_counts().to_dict(),
               "decision": df["decision"].value_counts().to_dict(),
               "decision_alt95": df["decision_alt95"].value_counts().to_dict(),
               "duplicate_ok_answers_ignored": len(dup_ok),
               "spent_usd_batch_price": round(spent, 4), "input_tokens": tin,
               "output_tokens": tout, "model": L.MODEL, "effort": L.EFFORT,
               "complete": bool((df["status"] == "ok").sum()
                                + df["status"].isin(["no_metadata", "no_abstract"]).sum()
                                == len(df))}
    write_json(f"{P.export}/summary.json", summary)
    print(json.dumps(summary, indent=1))
    print(f"-> {out}  (fetch_availability.py --data {out} : label 1 = keep or not_screened)")


# ------------------------------------------------------------------ fake API (dry-run)
class FakeClient:
    """Local stand-in for client.messages.batches: persists batches on disk,
    ends them immediately and simulates failures (deterministic per request)."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.messages = self
        self.batches = self

    def _p(self, bid):
        return f"{self.root}/{bid}.json"

    def create(self, requests):
        bid = "msgbatch_fake_" + uuid.uuid4().hex[:12]
        for r in requests:
            assert set(r) == {"custom_id", "params"} and r["params"]["model"] == L.MODEL
        b = {"id": bid, "created_at": now(), "processing_status": "in_progress",
             "polls": 0, "custom_ids": [r["custom_id"] for r in requests]}
        write_json(self._p(bid), b)
        return self.retrieve(bid)

    def retrieve(self, bid):
        b = json.load(open(self._p(bid), encoding="utf-8"))
        b["polls"] += 1
        if b["polls"] >= 2:
            b["processing_status"] = "ended"
        write_json(self._p(bid), b)
        n = len(b["custom_ids"])
        counts = {"processing": 0 if b["processing_status"] == "ended" else n,
                  "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0}
        if b["processing_status"] == "ended":
            for cid in b["custom_ids"]:
                t = self._outcome(bid, cid)[0]
                counts[t if t in counts else "succeeded"] += 1
        return {"id": bid, "created_at": b["created_at"], "processing_status": b["processing_status"],
                "request_counts": counts}

    def list(self, limit=100):
        out = []
        for f in sorted(glob.glob(f"{self.root}/*.json")):
            b = json.load(open(f, encoding="utf-8"))
            out.append({"id": b["id"], "created_at": b["created_at"],
                        "processing_status": b["processing_status"],
                        "request_counts": {"processing": len(b["custom_ids"]), "succeeded": 0,
                                           "errored": 0, "canceled": 0, "expired": 0}})
        return out

    def _outcome(self, bid, cid):
        pmid = int(cid[5:])
        u = random.Random(f"{bid}{cid}").random()
        if pmid % 97 == 0:
            return ("errored", "invalid_request_error")   # persistent, non-retryable
        if u < 0.03:
            return ("errored", "api_error")
        if u < 0.05:
            return ("expired", None)
        if u < 0.06:
            return ("succeeded", "bad_json")
        if u < 0.07:
            return ("succeeded", "max_tokens")
        return ("succeeded", "ok")

    def results(self, bid):
        b = json.load(open(self._p(bid), encoding="utf-8"))
        order = list(b["custom_ids"])
        random.Random(bid).shuffle(order)              # results come in any order
        for cid in order:
            t, kind = self._outcome(bid, cid)
            if t == "errored":
                yield {"custom_id": cid, "result": {"type": "errored", "error": {
                    "type": "error", "error": {"type": kind, "message": "simulated"}}}}
            elif t == "expired":
                yield {"custom_id": cid, "result": {"type": "expired"}}
            else:
                score = round(random.Random(cid).random() ** 3, 2)
                body = {"human_health": {"decision": "yes", "justification": "sim"},
                        "lmic": {"decision": "uncertain", "countries_of_data_collection": [],
                                 "justification": "sim"},
                        "new_dataset": {"decision": "no", "justification": "sim"},
                        "eligible": score > 0.5, "eligibility_score": score}
                text = json.dumps(body) if kind != "bad_json" else '{"eligible": tr'
                yield {"custom_id": cid, "result": {"type": "succeeded", "message": {
                    "id": "msg_fake", "model": L.MODEL, "role": "assistant", "type": "message",
                    "stop_reason": "max_tokens" if kind == "max_tokens" else "end_turn",
                    "content": [{"type": "text", "text": text}],
                    "usage": {"input_tokens": 2350, "output_tokens": 250}}}}


# ------------------------------------------------------------------ CLI
def main():
    global CHUNK_SIZE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["collect", "prepare", "verify-prompt", "estimate", "submit",
                                       "status", "fetch", "reconcile", "retry", "export"])
    p.add_argument("--root", default=ROOT)
    p.add_argument("--fake", action="store_true", help="simulated API (dry-run, no cost)")
    p.add_argument("--from-file", help="collect: frozen PMID list instead of ESearch")
    p.add_argument("--compare", help="collect: PMID file to diff against")
    p.add_argument("--force", action="store_true")
    p.add_argument("--sample", type=int, help="prepare: random subset (dry-run roots only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-parts", type=int, help="prepare: EFetch at most N parts this run")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--max-chunks", type=int, default=1)
    p.add_argument("--budget-usd", type=float)
    p.add_argument("--queue-limit", type=int, default=QUEUE_LIMIT)
    p.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    p.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    a = p.parse_args()
    CHUNK_SIZE = a.chunk_size
    if a.sample and a.root == ROOT:
        sys.exit("--sample is only allowed with a dry-run --root")
    if a.fake and a.root == ROOT:
        sys.exit("--fake must use a separate --root (never mix simulated and real results)")
    P = Paths(a.root)
    {"collect": cmd_collect, "prepare": cmd_prepare, "verify-prompt": cmd_verify_prompt,
     "estimate": cmd_estimate, "submit": cmd_submit, "status": cmd_status, "fetch": cmd_fetch,
     "reconcile": cmd_reconcile, "retry": cmd_retry, "export": cmd_export}[a.command](P, a)


if __name__ == "__main__":
    main()
