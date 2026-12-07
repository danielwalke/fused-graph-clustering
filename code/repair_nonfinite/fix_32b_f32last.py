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
from awq.utils.packing_utils import dequantize_gemm
layer = base.layers[len(base.layers) - 1]
def to_lin(m):
    W = dequantize_gemm(m.qweight, m.qzeros, m.scales, 4, 128).float().t().contiguous()
    lin = torch.nn.Linear(W.shape[1], W.shape[0], bias=m.bias is not None, device=W.device, dtype=torch.float32); lin.weight.data.copy_(W)
    if m.bias is not None: lin.bias.data.copy_(m.bias.float())
    return lin
for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
    for n in names: setattr(parent, n, to_lin(getattr(parent, n)))
layer.float(); base.norm.float()
def f32(x):
    if torch.is_tensor(x) and x.is_floating_point(): return x.float()
    if isinstance(x, tuple): return tuple(f32(t) for t in x)
    return x
layer.register_forward_pre_hook(lambda m, a, k: (f32(a), {kk: f32(v) for kk, v in k.items()}), with_kwargs=True)
def emb(i):
    enc = tok([text(i)], return_tensors="pt", truncation=True, max_length=512, return_attention_mask=True, return_token_type_ids=False); enc = {k: v.to("cuda:0") for k, v in enc.items()}
    with torch.no_grad(): H = base(**enc).last_hidden_state.to("cuda:0").float()
    m = enc["attention_mask"]; v = (H[0] * m[0, :, None].float()).sum(0) / m[0].sum(); return v.cpu().numpy(), int(m.sum())
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
rng = np.random.default_rng(0); good = rng.choice(np.setdiff1d(np.arange(len(df)), [NODE]), 12, replace=False)
cs = []
for n in good:
    row = n if n < NODE else n - 1; v, _ = emb(int(n)); cs.append(cos(v, np.asarray(E[row, :-2], dtype=np.float32)))
v, nt = emb(NODE); print("good-row cosine vs stored: min %.6f mean %.6f" % (min(cs), np.mean(cs))); print("node", NODE, "tokens", nt, "finite", bool(np.isfinite(v).all()), "norm %.2f" % np.linalg.norm(v), "stored typical norm %.2f" % np.linalg.norm(np.asarray(E[:200, :-2], dtype=np.float32), axis=1).mean(), "label", int(df.class_idx.iloc[NODE]))
np.savez(f"{ROOT}/nan_fix/fixed_f32lastlayer_qwen3_32b_node{NODE}.npz", emb=v, node=NODE, label=int(df.class_idx.iloc[NODE]), mag=float(df.mag_paper_id.iloc[NODE]), cos_good=np.array(cs))
