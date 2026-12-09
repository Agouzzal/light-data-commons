"""
Model B: Random Forest on frozen SPECTER2 embeddings of "title [SEP] abstract".

Usage (from the repo root):
    python -m src.models.rf_specter2             -> normal version + learning curve
    python -m src.models.rf_specter2 --tuned     -> nested CV, maximizing PR-AUC
    python -m src.models.rf_specter2 --tuned --metric f2

How it plugs into evaluation.py WITHOUT modifying it
----------------------------------------------------
evaluation.py hands the model a pandas Series built by build_text(). That text
is NOT what SPECTER2 should see, so Specter2Embedder ignores the CONTENT of X
and only uses X.index: the index is the row position in data/labeled.csv
(RangeIndex from pd.read_csv, preserved by sklearn when it splits folds), and
the embeddings were pre-computed once from the title and abstract columns.

Consequences (all expected):
- The "title+abstract+affiliations+mesh" row of the results table is IDENTICAL
  to the "title+abstract" row by construction (same embeddings, same seed).
  Ignore it. If the two rows differ, something is wrong with the lookup.
- In evaluate_learning_curve(), with_extra=True is a misleading label for this
  model, but the numbers are valid for the SPECTER2 input (title [SEP] abstract).
- The "Best hyperparameters" printed by --tuned are likewise valid (same input).

Other notes:
- SPECTER2 is frozen: it never sees the labels, so there is no leakage.
- Text format: B sees "title [SEP] abstract" (official SPECTER2 format), while
  Model A sees "title abstract" (build_text). Intentional: we compare models.
- Missing abstract: the official format is kept with an empty abstract
  ("title[SEP]"); no imputation, no row dropped.
- source="cache" (default) is ONLY valid for CV on labeled.csv. A new DataFrame
  with a default RangeIndex would silently map onto the labeled embeddings.
  For anything else (predict_article, predict_bulk) call embed_papers() or use
  source="text".
- The model is loaded lazily (first call of encode_texts), never in __init__.
  With a cache on disk, torch/transformers are never even imported.
"""
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.evaluation import DATA, SEED, run

MODEL_NAME = "allenai/specter2_base"
ADAPTER_NAME = "allenai/specter2"   # proximity adapter
SEP = "[SEP]"
MAX_LENGTH = 512
BATCH_SIZE = 16
EMBED_DIM = 768
N_ESTIMATORS = 300  # same as Model A

# Cache for the labeled set only (the 300k bulk run must use its own files)
EMB_PATH = "results/specter2_embeddings.npy"   # float32, shape (n_papers, 768)
INDEX_PATH = "results/specter2_index.csv"      # columns: pmid, row


# ---------------------------------------------------------------------------
# Encoding (single code path, shared with predict_article and predict_bulk)
# ---------------------------------------------------------------------------
def format_input(title, abstract):
    """Official SPECTER2 input: title + sep_token + abstract (missing -> "")."""
    title = "" if pd.isna(title) else str(title)
    abstract = "" if pd.isna(abstract) else str(abstract)
    return title + SEP + abstract


@lru_cache(maxsize=1)
def _load_encoder():
    """Loads tokenizer + base model + adapter once per process (lazy)."""
    # Heavy imports kept local: not needed when the cache is on disk
    import torch
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.sep_token != SEP:
        raise RuntimeError(f"Unexpected sep_token {tokenizer.sep_token!r}")
    model = AutoAdapterModel.from_pretrained(MODEL_NAME)
    model.load_adapter(ADAPTER_NAME, source="hf", load_as="proximity",
                       set_active=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


def encode_texts(texts, batch_size=BATCH_SIZE):
    """Encodes already formatted strings (see format_input) -> float32 array."""
    import torch

    texts = list(texts)
    if not texts:
        return np.empty((0, EMBED_DIM), dtype=np.float32)
    tokenizer, model, device = _load_encoder()
    batches = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[i:i + batch_size], padding=True,
                               truncation=True, max_length=MAX_LENGTH,
                               return_tensors="pt",
                               return_token_type_ids=False).to(device)
            # [CLS] token of the last layer = document embedding
            cls = model(**inputs).last_hidden_state[:, 0, :]
            batches.append(cls.cpu().numpy().astype(np.float32))
    return np.vstack(batches)


def embed_papers(titles, abstracts, batch_size=BATCH_SIZE):
    """Title and abstract sequences -> embeddings. The function to reuse everywhere."""
    texts = [format_input(t, a) for t, a in zip(titles, abstracts)]
    return encode_texts(texts, batch_size)


# ---------------------------------------------------------------------------
# Cache of the labeled set
# ---------------------------------------------------------------------------
def build_cache():
    """Computes the embeddings of data/labeled.csv once and saves them."""
    df = pd.read_csv(DATA)
    print(f"Computing SPECTER2 embeddings for {len(df)} papers...")
    emb = embed_papers(df["title"], df["abstract"])
    os.makedirs("results", exist_ok=True)
    np.save(EMB_PATH, emb)
    pd.DataFrame({"pmid": df["pmid"], "row": np.arange(len(df))}).to_csv(
        INDEX_PATH, index=False)
    load_cache.cache_clear()
    print(f"Saved {EMB_PATH} {emb.shape} and {INDEX_PATH}")


def ensure_cache():
    """Builds the cache if it does not exist (call it BEFORE the CV starts)."""
    if not (os.path.exists(EMB_PATH) and os.path.exists(INDEX_PATH)):
        build_cache()


@lru_cache(maxsize=1)
def load_cache():
    """Returns (embeddings, pmid_to_row). Fails loudly if the cache is stale."""
    if not (os.path.exists(EMB_PATH) and os.path.exists(INDEX_PATH)):
        raise FileNotFoundError(
            "SPECTER2 cache not found. Run `python -m src.models.rf_specter2` "
            "once (or call ensure_cache()) before using source='cache'.")
    emb = np.load(EMB_PATH)
    index = pd.read_csv(INDEX_PATH)
    # Compare as strings: robust to an int64 / object dtype mismatch
    cached = index["pmid"].astype(str).to_numpy()
    pmids = pd.read_csv(DATA, usecols=["pmid"])["pmid"].astype(str).to_numpy()
    if not (len(emb) == len(index) == len(pmids)
            and np.array_equal(cached, pmids)):
        raise ValueError(
            "SPECTER2 cache does not match data/labeled.csv (different pmids "
            "or order). Delete the two cache files to rebuild them.")
    emb.setflags(write=False)
    return emb, dict(zip(index["pmid"], index["row"]))


# ---------------------------------------------------------------------------
# sklearn transformer
# ---------------------------------------------------------------------------
class Specter2Embedder(BaseEstimator, TransformerMixin):
    """Frozen SPECTER2 as a sklearn transformer.

    source="cache": X is a pandas Series whose INDEX is the row position in
        data/labeled.csv; its content is ignored (see module docstring).
        Raises if the index is not valid. No silent fallback.
    source="text": X holds strings already formatted with format_input();
        they are encoded on the fly (lazy model loading).
    """

    def __init__(self, source="cache"):
        # Only store parameters (sklearn convention, needed by clone())
        self.source = source

    def fit(self, X, y=None):
        # Nothing to learn: SPECTER2 is frozen and never sees the labels
        return self

    def transform(self, X):
        if self.source == "cache":
            emb, _ = load_cache()
            if not isinstance(X, pd.Series):
                raise TypeError("source='cache' needs a pandas Series whose "
                                "index is the row position in labeled.csv")
            idx = X.index.to_numpy()
            if len(idx) and (not np.issubdtype(idx.dtype, np.integer)
                             or idx.min() < 0 or idx.max() >= len(emb)):
                raise ValueError("X.index is not a valid row position of the "
                                 "SPECTER2 cache (labeled.csv)")
            return emb[idx]
        if self.source == "text":
            return encode_texts(X)
        raise ValueError(f"Unknown source: {self.source!r}")


def make_model():
    """Returns a NEW untrained SPECTER2 embedder + Random Forest pipeline."""
    return Pipeline([
        ("embed", Specter2Embedder(source="cache")),
        # n_jobs=1: GridSearchCV already parallelizes (n_jobs=-1) in tuned()
        ("rf", RandomForestClassifier(n_estimators=N_ESTIMATORS,
                                      random_state=SEED, n_jobs=1)),
    ])


# 2 * 2 * 2 = 8 combinations (RF part of Model A's grid)
PARAM_GRID = {
    "rf__class_weight": [None, "balanced"],
    "rf__max_features": ["sqrt", "log2"],
    "rf__min_samples_leaf": [1, 2],
}


def _sanity_check_lookup():
    """Both text variants must map to the very same embeddings (see docstring)."""
    from src.evaluation import CV, build_text, load_data
    df, y = load_data()
    X_a = build_text(df, False)
    X_b = build_text(df, True)
    emb = Specter2Embedder(source="cache")
    # Level 1: both text variants must map to the very same embeddings
    if not np.array_equal(emb.transform(X_a), emb.transform(X_b)):
        raise RuntimeError(
            "SPECTER2 lookup is broken: transform(X) differs between the two "
            "text variants. X.index is not preserved by build_text.")
    # Level 2: slicing a fold (X.iloc[...]) must keep X.index = row position,
    # on the very same folds as evaluate()
    for train_idx, test_idx in CV.split(X_a, y):
        if not (np.array_equal(X_a.iloc[train_idx].index, train_idx)
                and np.array_equal(X_a.iloc[test_idx].index, test_idx)):
            raise RuntimeError(
                "SPECTER2 lookup is broken: slicing a CV fold does not "
                "preserve X.index.")
    print("SPECTER2 lookup sanity check: OK")


def _smoke_test_encoder():
    """Encodes 2 dummy texts: checks that the model + adapter load and run.

    Only called when the cache is absent (otherwise the encoder is never used).
    Fails fast, BEFORE the long embedding of the whole labeled set.
    """
    emb = embed_papers(
        ["Malaria incidence among children under five in rural Uganda",
         "A transformer architecture for protein structure prediction"],
        ["We surveyed 1,200 households in two districts.",
         "We train a deep network on public structure databases."])
    if emb.shape != (2, EMBED_DIM):
        raise RuntimeError(f"Unexpected embedding shape {emb.shape}, "
                           f"expected (2, {EMBED_DIM})")
    if np.allclose(emb[0], emb[1]):
        raise RuntimeError("Two different texts gave the same embedding: the "
                           "encoder is not working as expected.")
    print("SPECTER2 encoder smoke test: OK")


def prepare_cache():
    """Makes sure the SPECTER2 cache exists and is valid. Call before run().

    The lookup check needs the cache (Level 1 calls transform), so it cannot
    run before the cache exists. Order:
      cache present: sanity check first (fails fast on a stale cache,
                     before any CV work)
      cache absent : encoder smoke test (fails fast, before the long
                     embedding), build the cache, then sanity check
    Shared by every model built on SPECTER2 embeddings.
    """
    if not (os.path.exists(EMB_PATH) and os.path.exists(INDEX_PATH)):
        _smoke_test_encoder()
        ensure_cache()
    _sanity_check_lookup()


if __name__ == "__main__":
    prepare_cache()
    run(make_model, PARAM_GRID, "rf_specter2")
