"""Embeddings for the 8 additional models of the supervised-correlation study.

Kept separate from embeddings_ogbn_v2.py on purpose (that script is part of the
frozen pipeline).  Output layout and filenames are identical to it:
``<short>_title_abstract_embeddings_with_labels_mag_ids.npy`` with columns
``[embedding_dims..., mag_paper_id, class_idx]``, rows in nodes.csv order.

Models (``--model`` key):
  ogb_word2vec   OGB's own 128-d skip-gram node features (no inference)
  tfidf_svd      TF-IDF -> TruncatedSVD(256), L2-normalised (CPU only)
  minilm         sentence-transformers/all-MiniLM-L6-v2     mean pool, L2
  mpnet          sentence-transformers/all-mpnet-base-v2    mean pool, L2
  e5_large       intfloat/e5-large-v2   "query: " prefix    mean pool, L2
  gte_large      thenlper/gte-large                         mean pool, L2
  scibert        allenai/scibert_scivocab_uncased           mean pool
  specter2       allenai/specter2_base  title[SEP]abstract  CLS (no adapter)

Plain ``transformers`` + hand-written pooling is used so no new dependency
(sentence-transformers / adapters) is needed.  HF ids are best guesses —
run ``--verify-ids`` before the real run.
"""

import argparse
import gzip
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

HF_MODELS = {
    "minilm":    dict(hf_id="sentence-transformers/all-MiniLM-L6-v2", pooling="mean", normalize=True, max_length=256),
    "mpnet":     dict(hf_id="sentence-transformers/all-mpnet-base-v2", pooling="mean", normalize=True, max_length=384),
    # e5 model card: "query: " is the prefix for symmetric tasks (clustering, classification)
    "e5_large":  dict(hf_id="intfloat/e5-large-v2", pooling="mean", normalize=True, max_length=512, prefix="query: "),
    "gte_large": dict(hf_id="thenlper/gte-large", pooling="mean", normalize=True, max_length=512),
    "scibert":   dict(hf_id="allenai/scibert_scivocab_uncased", pooling="mean", normalize=False, max_length=512),
    "specter2":  dict(hf_id="allenai/specter2_base", pooling="cls", normalize=False, max_length=512, sep=True),
}
ALL_MODELS = ["ogb_word2vec", "tfidf_svd"] + list(HF_MODELS)


def output_name(key: str) -> str:
    short = {"ogb_word2vec": "ogb_word2vec", "tfidf_svd": "tfidf_svd_256"}.get(key) or key
    return f"{short}_title_abstract_embeddings_with_labels_mag_ids.npy"


def texts_for(df: pd.DataFrame, sep_token: str | None, prefix: str = "") -> list[str]:
    title = df["title"].fillna("").astype(str)
    abstract = df["abstract"].fillna("").astype(str)
    if sep_token:
        return (prefix + title + f" {sep_token} " + abstract).tolist()
    return (prefix + title + ". " + abstract).str.strip().tolist()


def embed_hf(key: str, df: pd.DataFrame, device: str, batch_size: int) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    cfg = HF_MODELS[key]
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"])
    model = AutoModel.from_pretrained(cfg["hf_id"], torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32)
    model.to(device).eval()
    texts = texts_for(df, tok.sep_token if cfg.get("sep") else None, cfg.get("prefix", ""))

    # length-sorted batching: far fewer padding tokens, output restored to original order
    order = np.argsort([len(t) for t in texts])
    out = None
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True,
                      max_length=cfg["max_length"], return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state.float()
            if cfg["pooling"] == "cls":
                e = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()
                e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            if cfg["normalize"]:
                e = torch.nn.functional.normalize(e, dim=-1)
            if out is None:
                out = np.zeros((len(texts), e.shape[1]), dtype=np.float32)
            out[idx] = e.cpu().numpy()
            if (i // batch_size) % 100 == 0:
                logging.info(f"[{key}] {i}/{len(texts)}  {time.time() - t0:.0f}s")
    return out


def embed_tfidf_svd(df: pd.DataFrame, dim: int = 256, seed: int = 42) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=5, max_df=0.5,
                        max_features=200_000, dtype=np.float32).fit_transform(texts_for(df, None))
    logging.info(f"[tfidf_svd] tf-idf matrix {X.shape}, svd -> {dim}")
    Z = TruncatedSVD(n_components=dim, random_state=seed).fit_transform(X)
    return normalize(Z).astype(np.float32)


def embed_ogb_word2vec(df: pd.DataFrame, raw_dir: Path) -> np.ndarray:
    with gzip.open(raw_dir / "node-feat.csv.gz", "rt") as f:
        x = pd.read_csv(f, header=None).to_numpy(dtype=np.float32)
    assert len(x) == 169_343, len(x)
    return x[df["node_id"].to_numpy()]


def verify_ids() -> None:
    from huggingface_hub import model_info
    for key, cfg in HF_MODELS.items():
        try:
            info = model_info(cfg["hf_id"])
            logging.info(f"OK   {key:10s} {cfg['hf_id']}  gated={info.gated}")
        except Exception as e:
            logging.error(f"FAIL {key:10s} {cfg['hf_id']}  {type(e).__name__}: {str(e)[:100]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="+", choices=ALL_MODELS + ["all"], default=["all"])
    p.add_argument("--nodes-csv", default="data/nodes.csv")
    p.add_argument("--raw-dir", default="dataset/ogbn_arxiv/raw")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="smoke test: only the first N papers")
    p.add_argument("--verify-ids", action="store_true", help="only check the HF ids exist, then exit")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if a.verify_ids:
        return verify_ids()

    df = pd.read_csv(a.nodes_csv, low_memory=False)
    if a.limit:
        df = df.iloc[:a.limit]
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = np.stack([df["mag_paper_id"].to_numpy(dtype=np.float64), df["class_idx"].to_numpy(dtype=np.float64)], 1)

    for key in (ALL_MODELS if "all" in a.model else a.model):
        dst = out_dir / output_name(key)
        if dst.exists() and not a.limit:
            logging.info(f"[{key}] {dst.name} exists, skipping")
            continue
        if key == "ogb_word2vec":
            emb = embed_ogb_word2vec(df, Path(a.raw_dir))
        elif key == "tfidf_svd":
            emb = embed_tfidf_svd(df)
        else:
            emb = embed_hf(key, df, a.device, a.batch_size)
        bad = int((~np.isfinite(emb)).any(1).sum())
        logging.info(f"[{key}] shape {emb.shape}, non-finite rows: {bad}")
        arr = np.hstack([emb.astype(np.float32), meta.astype(np.float32)])  # same float32 id storage as the pipeline
        np.save(dst if not a.limit else out_dir / f"smoke_{dst.name}", arr)


if __name__ == "__main__":
    main()
