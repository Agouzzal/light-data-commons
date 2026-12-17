"""
Unattended driver for src/screen_filter_b.py: every --every seconds,
status -> fetch -> submit (queue and budget guards) ; when every chunk is
submitted and fetched, retry failures ; stop when nothing is left, then export.
Safe to kill and restart at any time (all state is in the ledger on disk).
PAID: submits Anthropic Batch API requests (stops at --budget-usd). Input and
output: the --root folder of src/screen_filter_b.py (default data/filter_b/).

  python -m src.screen_filter_b_loop --yes --budget-usd 70 --queue-limit 90000
"""
import argparse
import os
import time
from types import SimpleNamespace

from src import screen_filter_b as S


def unfinished(P):
    st = S.chunk_states(P)
    man = S.chunk_manifests(P)
    unsub = [c for c in man if st.get(c, {}).get("state") != "submitted"]
    running = [c for c, s in st.items() if s["state"] == "submitted"
               and not os.path.exists(f"{P.results}/{s['batch_id']}.jsonl")]
    stuck = [c for c, s in st.items() if s["state"] == "submitting"]
    return unsub, running, stuck


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=S.ROOT)
    p.add_argument("--yes", action="store_true")
    p.add_argument("--budget-usd", type=float, required=True)
    p.add_argument("--queue-limit", type=int, default=90_000)
    p.add_argument("--every", type=int, default=600)
    p.add_argument("--fake", action="store_true")
    a = p.parse_args()
    if not a.yes:
        raise SystemExit("Paid action: add --yes")
    args = SimpleNamespace(root=a.root, fake=a.fake, yes=True, max_chunks=1000,
                           budget_usd=a.budget_usd, queue_limit=a.queue_limit,
                           max_attempts=S.MAX_ATTEMPTS, force=False)
    P = S.Paths(a.root)
    while True:
        print(f"\n===== {S.now()}", flush=True)
        unsub, running, stuck = unfinished(P)
        if stuck:
            S.cmd_reconcile(P, args)
            unsub, running, stuck = unfinished(P)
            if stuck:
                time.sleep(a.every)
                continue
        if running:
            S.cmd_fetch(P, args)
        if unsub:
            S.cmd_submit(P, args)
        unsub, running, _ = unfinished(P)
        if not unsub and not running:
            n_before = len(S.chunk_manifests(P))
            S.cmd_retry(P, args)
            if len(S.chunk_manifests(P)) == n_before:
                break
            continue
        S.cmd_status(P, args)
        time.sleep(a.every)
    S.cmd_export(P, args)


if __name__ == "__main__":
    main()
