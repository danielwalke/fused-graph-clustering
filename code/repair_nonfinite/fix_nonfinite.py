# Run on the GPU server (paths are those of that server; see README).
"""Recompute the non-finite embedding rows of Qwen3-8B / Qwen3-Embedding-8B (ogbn-arxiv, title_abstract) in a safe dtype.
Mirrors embeddings_ogbn_v2.py (title + " " + abstract, max_length 512, base_model of the CausalLM; Qwen3-8B: masked mean, no L2;
Qwen3-Embedding-8B: last token, L2). Usage: fix_nonfinite.py MODEL_KEY(qwen3_8b|qwen3_embedding_8b) [--cpu-check N]"""
import sys, json, os, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
os.environ.setdefault("HF_HUB_OFFLINE", "1")
key = sys.argv[1]; ncpu = int(sys.argv[sys.argv.index("--cpu-check") + 1]) if "--cpu-check" in sys.argv else 0
CFG = {"qwen3_8b": ("Qwen/Qwen3-8B", "mean", False), "qwen3_embedding_8b": ("Qwen/Qwen3-Embedding-8B", "last_token", True)}
hf, pool, norm = CFG[key]; ROOT = os.path.expanduser("~/git/abhi")
E = np.load(f"/data/ogbn_dataset/abhi_study/embeddings_all/{key}_title_abstract_embeddings_with_labels_mag_ids.npy", mmap_mode="r")
bad = np.nonzero(~np.isfinite(np.asarray(E[:, :-2])).all(1))[0]; print(key, "non-finite rows:", len(bad), flush=True)
rng = np.random.default_rng(0); good = rng.choice(np.setdiff1d(np.arange(len(E)), bad), 16, replace=False)
df = pd.read_csv(f"{ROOT}/src_unpack/eigen_cite-develop/data/nodes.csv"); assert len(df) == len(E)
assert (df["node_id"].values == np.arange(len(df))).all()
text = lambda i: (lambda t, a: f"{t}" + (f" {a}" if a else ""))(*(("" if pd.isna(df[c].iloc[i]) else str(df[c].iloc[i])) for c in ("title", "abstract")))
tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True, use_fast=True)
def embed(model, idx, dev, diag=False):
    out, info = [], []
    for i in idx:
        enc = tok([text(i)], return_tensors="pt", truncation=True, max_length=512, return_attention_mask=True, return_token_type_ids=False); enc = {k: v.to(dev) for k, v in enc.items()}
        first = {}
        hooks = []
        if diag:
            for li, layer in enumerate(model.layers):
                def h(m, a, o, li=li):
                    t = o[0] if isinstance(o, tuple) else o
                    if "layer" not in first and not torch.isfinite(t).all(): first["layer"] = li; first["max_abs_prev"] = float(a[0].abs().max()) if torch.isfinite(a[0]).all() else None
                hooks.append(layer.register_forward_hook(h))
        with torch.no_grad(): H = model(**enc).last_hidden_state
        for h_ in hooks: h_.remove()
        H = H.float(); m = enc["attention_mask"]
        v = H[0, m[0].nonzero().max()] if pool == "last_token" else (H[0] * m[0, :, None].float()).sum(0) / m[0].sum()
        if norm: v = torch.nn.functional.normalize(v, dim=0)
        out.append(v.cpu().numpy()); info.append(dict(idx=int(i), n_tokens=int(m.sum()), first_tok=tok.convert_ids_to_tokens(int(enc["input_ids"][0, 0])), finite=bool(torch.isfinite(v).all()), **first))
    return np.stack(out), info
def load(dtype, dev):
    m = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True).base_model
    return m.to(dev).eval()
cos = lambda a, b: float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
R = {"model": key, "bad_idx": bad.tolist()}; dev = "cuda:0"
m = load(torch.float16, dev)
G16, _ = embed(m, good, dev); R["fp16_vs_stored_good_cos_min"] = min(cos(G16[j], np.asarray(E[i, :-2], dtype=np.float32)) for j, i in enumerate(good))
B16, info16 = embed(m, bad, dev, diag=True); R["fp16_bad_rows_finite"] = int(sum(d["finite"] for d in info16)); R["fp16_info"] = info16; print("fp16 reproduces NaN:", len(bad) - R["fp16_bad_rows_finite"], "of", len(bad), flush=True)
del m; torch.cuda.empty_cache()
m = load(torch.bfloat16, dev); Bb, infob = embed(m, bad, dev); GB, _ = embed(m, good, dev)
R["bf16_bad_rows_finite"] = int(sum(d["finite"] for d in infob)); R["bf16_vs_stored_good_cos_min"] = min(cos(GB[j], np.asarray(E[i, :-2], dtype=np.float32)) for j, i in enumerate(good))
print("bf16 finite:", R["bf16_bad_rows_finite"], "good-row cos vs stored (min):", R["bf16_vs_stored_good_cos_min"], flush=True)
del m; torch.cuda.empty_cache()
np.savez(f"{ROOT}/nan_fix/fixed_{key}_bf16.npz", idx=bad, emb=Bb.astype(np.float32))
if ncpu:
    m = load(torch.float32, "cpu"); C, infoc = embed(m, bad[:ncpu], "cpu"); R["fp32cpu_vs_bf16_cos"] = [cos(C[j], Bb[j]) for j in range(ncpu)]; R["fp32cpu_finite"] = [d["finite"] for d in infoc]; print("cpu fp32 vs bf16 cos:", R["fp32cpu_vs_bf16_cos"], flush=True)
    np.savez(f"{ROOT}/nan_fix/fp32cpu_{key}.npz", idx=bad[:ncpu], emb=C.astype(np.float32))
json.dump(R, open(f"{ROOT}/nan_fix/report_{key}.json", "w"), indent=1); print("done")
