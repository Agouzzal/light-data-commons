"""DataCards: LLM extraction of dataset characteristics (Batch API), with quote checks.

Commands (run from the repository root):
  pilot-sample         stratified sample of 100 papers + blind annotation sheet (no API)
  prepare --set S      build request chunks for S = pilot | all (no API)
  estimate --set S     cost estimate (no API)
  submit --set S --yes --budget-usd X   paid: submit chunks while the total stays under X
  status | fetch       follow and download batches
  merge                add verified LLM fields to the V1 cards -> data/filter_b/datacards/v1_llm/

Rules
  - Each extractive field needs a verbatim quote from the text given to the model; the
    quote is checked by exact (normalised) search. Failed check -> the value is dropped
    and the field stays unknown.
  - Raw batch results are kept; a paper already answered is never requested again.
  - The budget counts the real cost of fetched batches + an estimate of running ones.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import re
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from multiprocessing import Pool
from xml.etree import ElementTree as ET

csv.field_size_limit(10**9)
ROOT = "data/filter_b/datacards"
V1 = f"{ROOT}/v1/cards.jsonl"
L = f"{ROOT}/llm"
RAW = "data/raw/fulltext_bulk"
MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 4000
PRICE_IN, PRICE_OUT, BATCH = 0.10, 0.50, 0.5   # $/1M tokens, batch discount
CHUNK = 8000
ABSTRACT_MAX, METHODS_MAX, STATEMENT_MAX = 2500, 3000, 2000
PROMPT_VERSION = "v2"   # v1 = first pilot (archived in llm/archive_v1)

DATA_TYPES = ["Tabular", "Text", "Time series", "Geospatial", "Image", "Omics",
              "Speech/audio", "Video", "Ultrasound"]
DESIGNS = ["cross_sectional", "cohort", "rct", "case_control", "qualitative", "mixed_methods",
           "surveillance_or_registry", "other", "unclear"]
SENSITIVE = ["identifiable", "minors", "hiv_status", "mental_health", "genetic", "geolocated",
             "sexual_reproductive_health", "other_sensitive"]

SYSTEM = """You extract facts about the dataset collected in a health study, to build a \
catalogue card. You are given the paper's title, its data availability statement, its \
abstract and an excerpt of its methods.

Rules:
- Use only the text given. Never guess. If something is not stated, return "" (and [] \
for lists).
- Every "quote" must be copied verbatim (exact characters) from the text given, at most \
20 words (the shortest span that supports the value). If you cannot quote it, leave value \
and quote empty. Keep every field short: no commentary.
- dataset_title: at most 10 words naming place, topic and kind of data (e.g. "Abuja HIV \
mental-health survey"). description: one factual sentence, at most 25 words. Both describe \
the DATA, not the findings.
- data_types: what was collected (questionnaires or records -> Tabular; interview \
transcripts -> Text; repeated measures over time -> Time series; GPS or maps -> \
Geospatial; sequencing or other omics -> Omics; images, audio, video, ultrasound accordingly).
- sample_size: the number of participants or units in the dataset collected by this \
study (enrolled or included), with its unit (participants, households, samples, \
records...). value = digits only. label = short text such as "1,187 adults". If several \
counts exist, choose the main collected sample and say why in "explanation" (at most 12 words; "" if \
only one count is given).
- collection_period: dates of data collection only (not publication). Use YYYY or YYYY-MM.
- scope_offered and custodian_named come only from the DATA AVAILABILITY STATEMENT: what \
data are offered (e.g. "de-identified individual data", "transcripts") and the person or \
body named as holding or approving access (not "the corresponding author").
- variables: a short comma-separated list of the main measured variables (at most 12 items).
- data_language: languages of questionnaires, interviews or recordings, if stated.
- multiple_datasets: true only if the paper clearly describes two or more distinct data \
collections (different populations, sites or access conditions); note = "" when false."""

QV = {"type": "object", "properties": {"value": {"type": "string"}, "quote": {"type": "string"}},
      "required": ["value", "quote"], "additionalProperties": False}
SCHEMA = {
    "type": "object",
    "properties": {
        "dataset_title": {"type": "string"},
        "description": {"type": "string"},
        "data_types": {"type": "array", "items": {"type": "string", "enum": DATA_TYPES}},
        "study_design": {"type": "string", "enum": DESIGNS},
        "population": QV,
        "sample_size": {"type": "object", "properties": {
            "value": {"type": "string"}, "unit": {"type": "string"}, "label": {"type": "string"},
            "explanation": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["value", "unit", "label", "explanation", "quote"], "additionalProperties": False},
        "collection_period": {"type": "object", "properties": {
            "start": {"type": "string"}, "end": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["start", "end", "quote"], "additionalProperties": False},
        "subnational_location": QV,
        "variables": QV,
        "data_language": {"type": "object", "properties": {
            "value": {"type": "array", "items": {"type": "string"}}, "quote": {"type": "string"}},
            "required": ["value", "quote"], "additionalProperties": False},
        "sensitivity_flags": {"type": "array", "items": {"type": "string", "enum": SENSITIVE}},
        "cohort_name": QV,
        "scope_offered": QV,
        "custodian_named": QV,
        "multiple_datasets": {"type": "object", "properties": {
            "value": {"type": "boolean"}, "note": {"type": "string"}},
            "required": ["value", "note"], "additionalProperties": False},
    },
    "required": ["dataset_title", "description", "data_types", "study_design", "population",
                 "sample_size", "collection_period", "subnational_location", "variables",
                 "data_language", "sensitivity_flags", "cohort_name", "scope_offered",
                 "custodian_named", "multiple_datasets"],
    "additionalProperties": False,
}
METHODS_TITLE = re.compile(r"method|material|study (?:design|setting|area|site|population|participants)|"
                           r"setting|participant|data collection|sampl|population|procedure|recruit|"
                           r"subjects|design", re.I)


def norm(s):
    return " ".join((s or "").split())


def text(e):
    return norm("".join(e.itertext())) if e is not None else ""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_input(card):
    p = card["publications"][0]
    root = ET.parse(gzip.open(f"{RAW}/{p['pmcid']}.xml.gz")).getroot()
    am = root.find(".//article-meta")
    abstract = text(am.find("abstract")) if am is not None else ""
    parts, used = [], 0
    body = root.find(".//body")
    secs = body.findall("sec") if body is not None else []
    for s in secs:
        if METHODS_TITLE.search(text(s.find("title"))):
            t = text(s)
            parts.append(t[:METHODS_MAX - used])
            used += len(parts[-1])
            if used >= METHODS_MAX:
                break
    if not parts and secs:          # no method heading: sections after the introduction
        t = " ".join(text(s) for s in secs[1:3]) or text(secs[0])
        parts.append(t[:METHODS_MAX])
    methods = " ".join(parts)
    return (f"TITLE: {p['title']}\n"
            f"YEAR: {p['year'] or ''}\n\n"
            f"DATA AVAILABILITY STATEMENT:\n{p['statement']['text'][:STATEMENT_MAX]}\n\n"
            f"ABSTRACT:\n{abstract[:ABSTRACT_MAX]}\n\n"
            f"METHODS (excerpt):\n{methods}")


def request(pmid, user):
    return {"custom_id": f"dc-{pmid}",
            "params": {"model": MODEL, "max_tokens": MAX_TOKENS, "system": [{"type": "text", "text": SYSTEM,
                                                                    "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                       "output_config": {"effort": EFFORT,
                                         "format": {"type": "json_schema", "schema": SCHEMA}},
                       "messages": [{"role": "user", "content": user}]}}


# ------------------------------------------------------------------ state
def ledger(event):
    event = {"ts": now(), **event}
    with open(f"{L}/ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()
        os.fsync(f.fileno())


def ledger_read():
    if not os.path.exists(f"{L}/ledger.jsonl"):
        return []
    return [json.loads(x) for x in open(f"{L}/ledger.jsonl", encoding="utf-8")]


def chunk_state():
    st = {}
    for e in ledger_read():
        if e["event"] in ("submitting", "submitted", "fetched", "create_raised"):
            st.setdefault(e["chunk"], {}).update({"state": e["event"], **{k: v for k, v in e.items()
                                                                           if k in ("batch_id",)}})
    return st


def answered_pmids():
    done = set()
    d = f"{L}/results"
    for fn in os.listdir(d) if os.path.isdir(d) else []:
        for line in open(f"{d}/{fn}", encoding="utf-8"):
            r = json.loads(line)
            if parse(r)[0] == "ok":
                done.add(r["custom_id"][3:])
    return done


def load_cards():
    return {json.loads(x)["publications"][0]["pmid"]: json.loads(x) for x in open(V1, encoding="utf-8")}


# --------------------------------------------------------------- commands
def cmd_pilot_sample(a):
    cards = load_cards()

    def period(y):
        y = int(y or 0)
        return "≤2015" if y <= 2015 else "2016-2019" if y <= 2019 else "2020-2022" if y <= 2022 else "≥2023"
    strata = {}
    for pm, c in cards.items():
        k = (c["access"]["declared_category"], period(c["publications"][0]["year"]))
        strata.setdefault(k, []).append(pm)
    N, n = len(cards), 100
    alloc = {k: n * len(v) / N for k, v in strata.items()}
    take = {k: int(x) for k, x in alloc.items()}
    for k in sorted(alloc, key=lambda k: alloc[k] - take[k], reverse=True)[:n - sum(take.values())]:
        take[k] += 1                       # largest remainders -> exactly 100
    rng = random.Random(20261215)
    sample = []
    for k in sorted(strata):
        for pm in rng.sample(sorted(strata[k]), take[k]):
            sample.append((pm, k, len(strata[k]), take[k]))
    os.makedirs(L, exist_ok=True)
    with open(f"{L}/pilot_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pmid", "category", "period", "stratum_size", "stratum_sample", "weight"])
        for pm, (cat, per), size, t in sample:
            w.writerow([pm, cat, per, size, t, size / t])
    # Blind sheet: the annotator sees the paper link and statement, never the LLM output.
    cols = ["pmid", "pmc_link", "title", "statement", "dataset_title", "data_types", "study_design",
            "population", "sample_size_value", "sample_size_unit", "period_start", "period_end",
            "subnational_location", "variables", "data_language", "sensitivity_flags", "cohort_name",
            "scope_offered", "custodian_named", "multiple_datasets", "is_new_lmic_health_dataset",
            "annotator", "notes"]
    with open(f"{L}/pilot_annotation_blind.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for pm, *_ in sample:
            p = cards[pm]["publications"][0]
            w.writerow([pm, p["statement"]["source_url"], p["title"], p["statement"]["text"]]
                       + [""] * (len(cols) - 4))
    print(f"{len(sample)} papers; strata: " +
          ", ".join(f"{k[0]}/{k[1]}={take[k]}" for k in sorted(take)))


def _input_row(pm_card):
    pm, card = pm_card
    try:
        return pm, build_input(card), None
    except Exception as e:  # noqa: BLE001
        return pm, None, f"{type(e).__name__}: {e}"


def cmd_prepare(a):
    cards = load_cards()
    if a.set == "pilot":
        pmids = [r["pmid"] for r in csv.DictReader(open(f"{L}/pilot_sample.csv", encoding="utf-8"))]
    else:
        pmids = sorted(cards, key=int)
    done = answered_pmids()
    todo = [p for p in pmids if p not in done]
    os.makedirs(f"{L}/chunks", exist_ok=True)
    st = chunk_state()
    existing = {fn[:-6] for fn in os.listdir(f"{L}/chunks") if fn.endswith(".jsonl")}
    queued = set()
    for c in existing:
        if st.get(c, {}).get("state") in ("submitting", "submitted", "create_raised"):
            queued |= set(json.load(open(f"{L}/chunks/{c}.json", encoding="utf-8"))["pmids"])
    todo = [p for p in todo if p not in queued]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        rows = pool.map(_input_row, [(p, cards[p]) for p in todo], chunksize=100)
    errors = [(p, e) for p, u, e in rows if e]
    rows = [(p, u) for p, u, e in rows if u]
    prefix = "p" if a.set == "pilot" else "a"
    k = 1 + max([int(c[1:]) for c in existing if c.startswith(prefix)] or [-1])
    for i in range(0, len(rows), CHUNK):
        name = f"{prefix}{k:04d}"
        part = rows[i:i + CHUNK]
        with open(f"{L}/chunks/{name}.jsonl", "w", encoding="utf-8") as f:
            for p, u in part:
                f.write(json.dumps(request(p, u)) + "\n")
        chars = sum(len(u) for _, u in part)
        json.dump({"pmids": [p for p, _ in part], "n": len(part), "user_chars": chars,
                   "sha256": hashlib.sha256(open(f"{L}/chunks/{name}.jsonl", "rb").read()).hexdigest()},
                  open(f"{L}/chunks/{name}.json", "w", encoding="utf-8"))
        print(f"{name}: {len(part)} requests, {chars / len(part):.0f} chars/paper")
        k += 1
    print(f"{len(rows)} requests prepared, {len(errors)} input errors, {len(done)} already answered")
    if errors:
        json.dump(errors, open(f"{L}/prepare_errors.json", "w", encoding="utf-8"))


def token_model():
    """Mean input and output tokens per answered paper, from fetched results (None before any)."""
    tin = tout = n = 0
    d = f"{L}/results"
    for fn in os.listdir(d) if os.path.isdir(d) else []:
        for line in open(f"{d}/{fn}", encoding="utf-8"):
            r = json.loads(line)
            if r["result"]["type"] == "succeeded":
                u = r["result"]["message"]["usage"]
                tin, tout, n = tin + eff_in(u), tout + u["output_tokens"], n + 1
    return (tin / n, tout / n, None) if n else (None, None, None)


def eff_in(u):
    """Input tokens in 'full-price' units: cache reads 0.1x, 1h cache writes 2x."""
    return (u["input_tokens"] + 0.1 * (u.get("cache_read_input_tokens") or 0)
            + 2.0 * (u.get("cache_creation_input_tokens") or 0))


def chunk_cost(m, mean_in=None, mean_out=None):
    if mean_in is None:                    # prior: ~3.6 chars/token + ~1,300 tokens of system/schema
        mean_in = m["user_chars"] / m["n"] / 3.6 + 1300
        mean_out = 900
    return 1.15 * m["n"] * (mean_in * PRICE_IN + mean_out * PRICE_OUT) / 1e6 * BATCH


def spent():
    tin = tout = 0
    d = f"{L}/results"
    for fn in os.listdir(d) if os.path.isdir(d) else []:
        for line in open(f"{d}/{fn}", encoding="utf-8"):
            r = json.loads(line)
            if r["result"]["type"] == "succeeded":
                u = r["result"]["message"]["usage"]
                tin += eff_in(u)
                tout += u["output_tokens"]
    return (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 * BATCH, tin, tout


def manifests():
    return {c[:-5]: json.load(open(f"{L}/chunks/{c}", encoding="utf-8")) for c in sorted(os.listdir(f"{L}/chunks"))
            if c.endswith(".json")}


def cmd_estimate(a):
    man = manifests()
    st = chunk_state()
    mi, mo, _ = token_model()
    todo = [c for c in man if c not in st and c.startswith("p" if a.set == "pilot" else "a")]
    cost = sum(chunk_cost(man[c], mi, mo) for c in todo)
    s, ti, to = spent()
    basis = f"measured ({mi:.0f} in / {mo:.0f} out tokens per paper)" if mi else "prior"
    print(f"{sum(man[c]['n'] for c in todo)} requests to submit, est. ${cost:.2f} "
          f"(+15 % margin, {basis}); spent so far ${s:.3f}")


def client():
    import anthropic
    return anthropic.Anthropic(max_retries=5)


def as_dict(x):
    return x if isinstance(x, dict) else json.loads(x.to_json())


def cmd_submit(a):
    if not a.yes:
        sys.exit("Paid action: rerun with --yes --budget-usd X")
    st = chunk_state()
    bad = [c for c, s in st.items() if s["state"] in ("submitting", "create_raised")]
    if bad:
        sys.exit(f"Unresolved submission {bad}: check the Console before going on.")
    man = manifests()
    prefix = "p" if a.set == "pilot" else "a"
    todo = [c for c in man if c.startswith(prefix) and c not in st]
    mi, mo, _ = token_model()
    s, _, _ = spent()
    fetched = {e["chunk"] for e in ledger_read() if e["event"] == "fetched"}
    committed = s + sum(chunk_cost(man[c], mi, mo) for c, x in st.items()
                        if x["state"] == "submitted" and c not in fetched)
    cl = client()
    for c in todo:
        m = man[c]
        if hashlib.sha256(open(f"{L}/chunks/{c}.jsonl", "rb").read()).hexdigest() != m["sha256"]:
            sys.exit(f"{c}: file changed since prepare")
        cost = chunk_cost(m, mi, mo)
        if committed + cost > a.budget_usd:
            print(f"Stop before {c}: estimated total ${committed + cost:.2f} > budget ${a.budget_usd:.2f}")
            break
        reqs = [json.loads(x) for x in open(f"{L}/chunks/{c}.jsonl", encoding="utf-8")]
        att = uuid.uuid4().hex
        ledger({"event": "submitting", "chunk": c, "attempt": att, "n": m["n"], "est_usd": round(cost, 3)})
        try:
            b = as_dict(cl.messages.batches.create(requests=reqs))
        except Exception as e:  # noqa: BLE001
            ledger({"event": "create_raised", "chunk": c, "attempt": att, "error": f"{type(e).__name__}: {e}"})
            sys.exit(f"{c}: create raised {e}")
        ledger({"event": "submitted", "chunk": c, "attempt": att, "batch_id": b["id"]})
        committed += cost
        print(f"{c}: {m['n']} requests -> {b['id']} (est. ${cost:.2f}, committed ${committed:.2f})")


def cmd_fetch(a):
    cl = client()
    os.makedirs(f"{L}/results", exist_ok=True)
    man = manifests()
    for c, s in chunk_state().items():
        if s["state"] != "submitted":
            continue
        bid = s["batch_id"]
        path = f"{L}/results/{c}__{bid}.jsonl"
        b = as_dict(cl.messages.batches.retrieve(bid))
        if b["processing_status"] != "ended":
            print(f"{c} {bid}: {b['processing_status']} {b['request_counts']}")
            continue
        tmp = path + ".tmp"
        ids = []
        with open(tmp, "w", encoding="utf-8") as f:
            for r in cl.messages.batches.results(bid):
                d = as_dict(r)
                ids.append(d["custom_id"])
                f.write(json.dumps(d) + "\n")
            f.flush()
            os.fsync(f.fileno())
        exp = {f"dc-{p}" for p in man[c]["pmids"]}
        if len(set(ids)) != len(ids) or set(ids) - exp:
            os.remove(tmp)
            sys.exit(f"{bid}: unexpected custom_ids")
        os.replace(tmp, path)
        ledger({"event": "fetched", "chunk": c, "batch_id": bid, "n": len(ids), "missing": len(exp - set(ids))})
        print(f"{c} {bid}: {len(ids)} results ({len(exp - set(ids))} missing)")
    s_, ti, to = spent()
    print(f"spent ${s_:.3f} ({ti} in / {to} out tokens)")


def cmd_status(a):
    cl = client()
    for c, s in chunk_state().items():
        if s["state"] == "submitted":
            b = as_dict(cl.messages.batches.retrieve(s["batch_id"]))
            print(c, s["batch_id"], b["processing_status"], b["request_counts"])
        else:
            print(c, s["state"])
    print("spent $%.3f (%d in / %d out)" % spent())


# ----------------------------------------------------------------- merge
def parse(d):
    res = d["result"]
    if res["type"] != "succeeded":
        return res["type"], None
    msg = res["message"]
    if msg.get("stop_reason") != "end_turn":
        return f"stop:{msg.get('stop_reason')}", None
    txt = next((b["text"] for b in msg.get("content", []) if b.get("type") == "text"), None)
    try:
        out = json.loads(txt)
        assert set(SCHEMA["required"]) <= set(out)
    except (TypeError, ValueError, AssertionError):
        return "invalid_output", None
    return "ok", out


def canon(s):
    s = (s or "").lower()
    s = s.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                   "–": "-", "—": "-", "−": "-", " ": " "}))
    return " ".join(s.split())


def found(quote, src):
    q = canon(quote).strip(" .\"'")
    return bool(q) and q in src


def merge_card(card, out, src, stats):
    """Writes verified LLM values into the card. src = canonical text the model saw."""
    ds, acc = card["dataset"], card["access"]
    llm = {"method": "llm"}

    def put(target, key, value, quote, section="article", status="author_stated"):
        if value in ("", [], None):
            return
        if not found(quote, src):
            stats[f"rejected_{key}"] += 1
            return
        stats[f"kept_{key}"] += 1
        target[key] = {**target.get(key, {}), "value": value, "status": status, **llm,
                       "evidence": {"quote": quote, "section": section, "source_url": None}}

    # Syntheses: no quote possible, marked inferred.
    for key, val in (("title", out["dataset_title"]), ("description", out["description"])):
        if val:
            ds[key] = {"value": val, "status": "inferred", "method": "llm", "evidence": None}
            stats[f"kept_{key}"] += 1
    if out["data_types"]:
        ds["data_types"] = {"value": out["data_types"], "status": "inferred", "method": "llm", "evidence": None}
    if out["study_design"] not in ("", "unclear"):
        ds["study_design"] = {"value": out["study_design"], "status": "inferred", "method": "llm", "evidence": None}
    if out["sensitivity_flags"]:
        ds["sensitivity_flags"] = {"value": out["sensitivity_flags"], "status": "inferred",
                                   "method": "llm", "evidence": None}
    put(ds, "population", out["population"]["value"], out["population"]["quote"])
    put(ds, "subnational_location", out["subnational_location"]["value"], out["subnational_location"]["quote"])
    put(ds, "variables", out["variables"]["value"], out["variables"]["quote"])
    put(ds, "cohort_family", out["cohort_name"]["value"], out["cohort_name"]["quote"])
    if out["data_language"]["value"]:
        put(ds, "data_language", out["data_language"]["value"], out["data_language"]["quote"])
    ss = out["sample_size"]
    digits = re.sub(r"\D", "", ss["value"])
    if digits and found(ss["quote"], src) and digits in re.sub(r"[,\s.]", "", canon(ss["quote"])):
        ds["sample_size"] = {"value": int(digits), "unit": ss["unit"] or None, "label": ss["label"] or None,
                             "explanation": ss["explanation"] or None, "status": "author_stated",
                             "method": "llm", "evidence": {"quote": ss["quote"], "section": "article",
                                                           "source_url": None}}
        stats["kept_sample_size"] += 1
    elif digits:
        stats["rejected_sample_size"] += 1
    cp = out["collection_period"]
    if (cp["start"] or cp["end"]) and found(cp["quote"], src) and \
            all(y in canon(cp["quote"]) for y in re.findall(r"\d{4}", cp["start"] + " " + cp["end"])):
        lab = cp["start"] if cp["start"] == cp["end"] or not cp["end"] else f"{cp['start']} – {cp['end']}"
        ds["collection_period"] = {"value": lab, "start": cp["start"] or None, "end": cp["end"] or None,
                                   "label": lab, "status": "author_stated", "method": "llm",
                                   "evidence": {"quote": cp["quote"], "section": "article", "source_url": None}}
        stats["kept_collection_period"] += 1
    elif cp["start"] or cp["end"]:
        stats["rejected_collection_period"] += 1
    put(acc, "scope_offered", out["scope_offered"]["value"], out["scope_offered"]["quote"], "das")
    cn = out["custodian_named"]
    if cn["value"] and not acc["custodian"]["name"]:
        if found(cn["quote"], src):
            acc["custodian"].update({"name": cn["value"], "value": cn["value"], "status": "author_stated",
                                     "method": "llm", "evidence": {"quote": cn["quote"], "section": "das",
                                                                  "source_url": None}})
            stats["kept_custodian_named"] += 1
        else:
            stats["rejected_custodian_named"] += 1
    if out["multiple_datasets"]["value"]:
        card["review"]["reviewer_notes"] = "LLM: article may describe several datasets — " + \
            out["multiple_datasets"]["note"]
        stats["multiple_datasets"] += 1
    gaps = [g for g in card["review"]["gaps"] if "LLM pending" not in g]
    for key, label in (("title", "dataset title"), ("data_types", "data types"),
                       ("sample_size", "sample size"), ("collection_period", "collection period"),
                       ("variables", "variables"), ("population", "population")):
        if ds[key].get("value") in (None, [], ""):
            gaps.append(f"{label} not extracted")
    card["review"]["gaps"] = gaps
    card["provenance"]["llm"] = {"model": MODEL, "effort": EFFORT,
                                 "prompt_hash": hashlib.sha256((SYSTEM + json.dumps(SCHEMA)).encode()).hexdigest()[:16]}
    card["provenance"]["pipeline_version"] = "datacards_v1.0+llm"


def _merge_one(args):
    line, out = args
    card = json.loads(line)
    stats = Counter()
    if out is not None:
        src = canon(build_input(card))
        merge_card(card, out, src, stats)
    return card, stats


def cmd_merge(a):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.datacards_v1 import coverage, to_html, SHARD
    answers, status = {}, Counter()
    d = f"{L}/results"
    for fn in sorted(os.listdir(d)):
        for line in open(f"{d}/{fn}", encoding="utf-8"):
            r = json.loads(line)
            s, out = parse(r)
            status[s] += 1
            if s == "ok":
                answers[r["custom_id"][3:]] = out
    lines = open(V1, encoding="utf-8").read().splitlines()
    jobs = [(x, answers.get(json.loads(x)["publications"][0]["pmid"])) for x in lines]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(_merge_one, jobs, chunksize=200)
    out_dir = f"{ROOT}/v1_llm"
    os.makedirs(f"{out_dir}/html", exist_ok=True)
    stats = Counter()
    cards = []
    with open(f"{out_dir}/cards.jsonl", "w", encoding="utf-8") as f:
        for card, st in res:
            stats.update(st)
            cards.append(card)
            f.write(json.dumps(card, ensure_ascii=False) + "\n")
    for old in os.listdir(f"{out_dir}/html"):
        os.remove(f"{out_dir}/html/{old}")
    for i in range(0, len(cards), SHARD):
        json.dump([to_html(c) for c in cards[i:i + SHARD]],
                  open(f"{out_dir}/html/records_{i // SHARD:03d}.json", "w", encoding="utf-8"), ensure_ascii=False)
    n_llm = len(answers)
    summary = {"cards": len(cards), "llm_answered": n_llm, "result_status": dict(status),
               "quote_checks": {k: v for k, v in sorted(stats.items())},
               "spent_usd": round(spent()[0], 4), "coverage_v1_fields": coverage(cards)}
    json.dump(summary, open(f"{out_dir}/summary.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: summary[k] for k in ("cards", "llm_answered", "result_status", "quote_checks",
                                              "spent_usd")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot-sample", "prepare", "estimate", "submit", "status", "fetch", "merge"])
    ap.add_argument("--set", choices=["pilot", "all"], default="pilot")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--budget-usd", type=float)
    a = ap.parse_args()
    if a.cmd == "submit" and a.budget_usd is None:
        sys.exit("--budget-usd is required")
    {"pilot-sample": cmd_pilot_sample, "prepare": cmd_prepare, "estimate": cmd_estimate,
     "submit": cmd_submit, "status": cmd_status, "fetch": cmd_fetch, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
