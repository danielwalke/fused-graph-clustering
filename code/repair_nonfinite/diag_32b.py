# Run on the GPU server (paths are those of that server; see README).
"""Compute the embedding of the one paper (node 102053) that is missing from the Qwen3-32B-AWQ file, and validate the pipeline on 12 stored rows."""
import os, sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.expanduser("~/git/abhi/nan_fix/pylib"))
from transformers import AutoTokenizer, AutoModelForCausalLM
ROOT = os.path.expanduser("~/git/abhi"); NODE = 102053; hf = "Qwen/Qwen3-32B-AWQ"
E = np.load("/data/ogbn_dataset/abhi_study/embeddings_all/qwen3_32b_awq_title_abstract_embeddings_with_labels_mag_ids.npy", mmap_mode="r")
df = pd.read_csv(f"{ROOT}/src_unpack/eigen_cite-develop/data/nodes.csv"); assert len(df) == len(E) + 1
text = lambda i: (lambda t, a: f"{t}" + (f" {a}" if a else ""))(*(("" if pd.isna(df[c].iloc[i]) else str(df[c].iloc[i])) for c in ("title", "abstract")))
tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.float16, trust_remote_code=True, low_cpu_mem_usage=True, device_map="auto").eval()
base = getattr(model, "model", model)
first = {}
def mk(li):
    def h(m, a, o):
        t = o[0] if isinstance(o, tuple) else o
        if "layer" not in first and not torch.isfinite(t).all():
            bad = (~torch.isfinite(t)).any(-1)[0].nonzero().flatten().tolist(); first.update(layer=li, bad_positions=bad[:10], n_bad_positions=len(bad), prev_max_abs=float(a[0].abs().max()) if torch.isfinite(a[0]).all() else None)
    return h
for li, layer in enumerate(base.layers): layer.register_forward_hook(mk(li))
enc = tok([text(NODE)], return_tensors="pt", truncation=True, max_length=512, return_attention_mask=True, return_token_type_ids=False); enc = {k: v.to("cuda:0") for k, v in enc.items()}
print("first token:", tok.convert_ids_to_tokens(int(enc["input_ids"][0, 0])), "n tokens", enc["input_ids"].shape[1])
with torch.no_grad(): H = base(**enc).last_hidden_state
print("first non-finite:", first, "final finite:", bool(torch.isfinite(H).all()))
