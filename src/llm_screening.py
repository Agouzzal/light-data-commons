"""
Zero-shot LLM screening (Claude Haiku 5.5) on the 397 development papers.

Same information as the SVM: title, abstract, affiliations, MeSH.
Same criteria as data/ANNOTATION_RULES.md (human health, LMIC data
collection, new dataset); data availability is NOT considered. No annotated
example is given to the model (zero-shot). The 100 final-test papers are
dropped as soon as the data are read.

Stages (run separately):
  estimate  token / cost / time estimate, NO API call
  run       calls the API, one request per paper; every raw response is saved
            to results/llm_screening/raw/<pmid>.json and never requested again.
            Requires --yes (budget approved).  --limit N for a pilot.
  evaluate  metrics vs the SVM, NO API call (src/llm_screening_eval.py)

Usage:
  python -m src.llm_screening estimate
  python -m src.llm_screening run --yes --limit 20     # pilot
  python -m src.llm_screening run --yes                # all 397 (cached ones skipped)
  python -m src.llm_screening run --yes --target dev_rep2   # 2nd pass, variability
  python -m src.llm_screening run --yes --target test       # final test, only once
                                                            # the thresholds are frozen
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

MODEL = "claude-haiku-5-5"
EFFORT = "low"          # classification task: lowest thinking depth
MAX_TOKENS = 4000       # room for adaptive thinking + JSON; truncation is logged
PRICE_IN, PRICE_OUT = 0.10, 0.50          # $ / 1M tokens (Haiku 5.5, prompts < 100K)
BATCH_DISCOUNT = 0.5                       # Message Batches API
N_FILTER_B = 311_195
OUT = "results/llm_screening"
RAW = f"{OUT}/raw"
WORKERS = 8

SYSTEM = """You screen biomedical papers for a catalogue of health datasets from \
low- and middle-income countries. Decide from the title, abstract, author \
affiliations and MeSH terms given.

A paper is ELIGIBLE only if all 3 criteria are met; otherwise it is NOT ELIGIBLE.

1. Human health: disease, mental health, nutrition, maternal health, etc.
   - Participants' own health behaviour counts (hygiene, care-seeking, prevention).
   - Evaluations of a system, of training, or of medical equipment do not count.
   - Animals, plants, vectors, soil do not count (not human health).
2. LMIC: data collected in a low- or middle-income country (World Bank \
classification at the time of collection).
   - Only the country of data collection counts, not the authors' affiliations.
   - Multi-country studies: if most countries are high-income -> not met.
   - Country cannot be confirmed -> not met.
3. New dataset: data collected or assembled by the authors (recruitment, survey, \
records from their own hospitals).
   - Existing public databases (TCGA, GEO, UK Biobank, DHS, DrugBank...) -> not met.
   - Sub-analysis of a large, named, previously published study -> not met.
   - Re-analysis of routine surveillance data -> not met.
   - The main dataset decides: a study built on a public database with a small \
local validation -> not met; a study built on its own new data with a small \
public validation set -> met.
   - Secondary analysis of the authors' own unnamed study ("we recruited...") -> met.

Whether the data are publicly available is NOT a criterion: ignore it.

For each criterion answer "yes", "no" or "uncertain" with a short justification \
(one sentence). "eligible" is true only if all three criteria are "yes". \
"eligibility_score" is your estimate, between 0 and 1, that the paper is \
eligible."""

CRITERION = {
    "type": "object",
    "properties": {"decision": {"type": "string", "enum": ["yes", "no", "uncertain"]},
                   "justification": {"type": "string"}},
    "required": ["decision", "justification"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {
        "human_health": CRITERION,
        "lmic": {"type": "object",
                 "properties": {"decision": {"type": "string",
                                             "enum": ["yes", "no", "uncertain"]},
                                "countries_of_data_collection": {"type": "string"},
                                "justification": {"type": "string"}},
                 "required": ["decision", "countries_of_data_collection",
                              "justification"],
                 "additionalProperties": False},
        "new_dataset": CRITERION,
        "eligible": {"type": "boolean"},
        "eligibility_score": {"type": "number"},
    },
    "required": ["human_health", "lmic", "new_dataset", "eligible", "eligibility_score"],
    "additionalProperties": False,
}


def load_dev():
    split = pd.read_csv("data/split_500.csv")
    dev = set(split.loc[split["role"] == "dev", "pmid"])
    data = pd.read_csv("data/labeled_500.csv")
    data = data[data["pmid"].isin(dev)].reset_index(drop=True)
    assert len(data) == 397
    return data


def user_message(row):
    def f(col):
        v = row[col]
        return "" if pd.isna(v) else str(v)
    return (f"Title: {f('title')}\n\nAbstract: {f('abstract')}\n\n"
            f"Author affiliations: {f('affiliations') or 'not available'}\n\n"
            f"MeSH terms: {f('mesh') or 'not available'}")


def request_params(row):
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "system": SYSTEM,
            "output_config": {"effort": EFFORT,
                              "format": {"type": "json_schema", "schema": SCHEMA}},
            "messages": [{"role": "user", "content": user_message(row)}]}


def params_hash(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- estimate
def estimate():
    """Budget estimate from character counts (no API call, approximate)."""
    dev = load_dev()
    chars = np.array([len(SYSTEM) + len(user_message(r)) for _, r in dev.iterrows()])
    rows = []
    for label, cpt in [("conservative (3.5 chars/token)", 3.5), ("typical (4 chars/token)", 4.0)]:
        tin = chars / cpt + 30   # + message framing
        for out_label, tout in [("JSON only (~250)", 250), ("JSON + low-effort thinking (~1000)", 1000),
                                ("worst case (~2500)", 2500)]:
            per = (tin.mean() * PRICE_IN + tout * PRICE_OUT) / 1e6
            rows.append({"input_tokens_assumption": label,
                         "output_tokens_assumption": out_label,
                         "mean_input_tokens": round(tin.mean()),
                         "cost_per_paper_usd": per,
                         "cost_397_usd": per * 397,
                         "cost_filter_b_usd": per * N_FILTER_B,
                         "cost_filter_b_batch_usd": per * N_FILTER_B * BATCH_DISCOUNT})
    est = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    est.to_csv(f"{OUT}/budget_estimate.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(dev)} dev papers; prompt characters: mean {chars.mean():.0f}, "
          f"max {chars.max()}")
    print(est.round(4).to_string(index=False))


# ---------------------------------------------------------------- run
def call_one(client, row, raw=RAW):
    import anthropic
    pmid = int(row["pmid"])
    path = f"{raw}/{pmid}.json"
    params = request_params(row)
    if os.path.exists(path):
        return pmid, "cached"
    t0 = time.perf_counter()
    try:
        resp = client.messages.create(**params)
    except anthropic.BadRequestError as e:
        return pmid, f"bad request: {e.message}"
    except anthropic.RateLimitError:
        return pmid, "rate limited after retries"
    except anthropic.APIStatusError as e:
        return pmid, f"API error {e.status_code}"
    except anthropic.APIConnectionError:
        return pmid, "connection error"
    latency = time.perf_counter() - t0
    record = {"pmid": pmid, "params_hash": params_hash(params), "model": MODEL,
              "effort": EFFORT, "latency_s": latency,
              "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "request_id": resp._request_id, "response": resp.to_dict()}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f)
    os.replace(tmp, path)
    return pmid, resp.stop_reason


def load_test():
    split = pd.read_csv("data/split_500.csv")
    test = set(split.loc[split["role"] == "test", "pmid"])
    data = pd.read_csv("data/labeled_500.csv")
    data = data[data["pmid"].isin(test)].reset_index(drop=True)
    assert len(data) == 100
    return data


# target -> (papers, raw directory). "dev_rep2" re-asks the same dev papers
# (identical request) to measure the run-to-run variability of the LLM.
TARGETS_RUN = {"dev": (load_dev, RAW), "dev_rep2": (load_dev, f"{OUT}/raw_rep2"),
               "test": (load_test, f"{OUT}/raw_test")}
FROZEN = f"{OUT}/frozen_thresholds.json"


def run(limit, yes, target="dev"):
    if not yes:
        raise SystemExit("Paid API calls: re-run with --yes once the budget is approved.")
    if target == "test" and not os.path.exists(FROZEN):
        raise SystemExit(f"Final test refused: freeze the thresholds first ({FROZEN}).")
    import anthropic
    loader, raw = TARGETS_RUN[target]
    os.makedirs(raw, exist_ok=True)
    dev = loader()
    todo = [r for _, r in dev.iterrows() if not os.path.exists(f"{raw}/{int(r['pmid'])}.json")]
    if limit:
        # pilot: a fixed, reproducible subset
        todo = sorted(todo, key=lambda r: hashlib.md5(str(r["pmid"]).encode()).hexdigest())[:limit]
    print(f"[{target}] {len(dev)} papers, {len(dev) - len(todo) if not limit else 'some'} cached, "
          f"{len(todo)} to request with {MODEL} (effort {EFFORT}, {WORKERS} workers)")
    client = anthropic.Anthropic()
    if not todo:
        print("nothing to request")
        return
    # One request first: stop at once on an account-level error (no credits,
    # authentication) instead of sending every request to fail the same way.
    first_pmid, first = call_one(client, todo[0], raw)
    if first not in ("end_turn", "cached"):
        raise SystemExit(f"first request failed ({first_pmid}): {first}")
    t0 = time.perf_counter()
    status = {first_pmid: first}
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(call_one, client, r, raw) for r in todo[1:]]
        for i, fut in enumerate(as_completed(futures), 1):
            pmid, s = fut.result()
            status[pmid] = s
            if i % 25 == 0 or i == len(todo) - 1:
                print(f"  {i + 1}/{len(todo)}")
    wall = time.perf_counter() - t0
    log = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "target": target,
           "n_requested": len(todo),
           "wall_clock_s": wall, "workers": WORKERS, "status": status}
    tag = "" if target == "dev" else f"{target}_"
    with open(f"{OUT}/run_log_{tag}{time.strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    bad = {p: s for p, s in status.items() if s not in ("end_turn", "cached")}
    print(f"wall clock {wall:.1f}s; non-standard outcomes: {bad or 'none'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["estimate", "run"])
    ap.add_argument("--yes", action="store_true", help="budget approved: allow paid calls")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--target", choices=list(TARGETS_RUN), default="dev")
    args = ap.parse_args()
    if args.stage == "estimate":
        estimate()
    else:
        run(args.limit, args.yes, args.target)


if __name__ == "__main__":
    main()
