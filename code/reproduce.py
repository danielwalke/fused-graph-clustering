"""Reproduces all clustering numbers of Table 1 (ogbn-arxiv, full graph).
Usage: python3 reproduce.py OUTDIR model1,model2,...   (one JSON per model, resumable)
       python3 reproduce.py OUTDIR citation             (citation-graph-only spectral baseline)
Per model and per preprocessing variant (raw / std = per-dimension standardization):
  K-Means (k=40, n_init=1, 5 seeds), spectral on cosine kNN graph (k=10, symmetrized, unweighted,
  40 eigvecs of D^-1/2 A D^-1/2, row-normalized, K-Means 3 seeds), fused graph A_emb + A_cite.
Rows with non-finite values are dropped; a missing node (qwen3_32b_awq) is realigned via labels."""
import sys, os, json, time, numpy as np, pandas as pd, scipy.sparse as sp, scipy.sparse.linalg as sla, torch
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
torch.set_num_threads(int(os.environ.get('THREADS', 16)))
ROOT = os.environ.get('ARXIV_RAW', 'data/ogbn_arxiv/raw/')
EMB = os.environ.get('EMB_DIR', 'data/embeddings/')
out, arg = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
y_full = pd.read_csv(ROOT + 'node-label.csv.gz', header=None).values.ravel(); N = len(y_full)
E_ = pd.read_csv(ROOT + 'edge.csv.gz', header=None).values
Ac_full = sp.coo_matrix((np.ones(len(E_)), (E_[:, 0], E_[:, 1])), shape=(N, N)).tocsr(); Ac_full = ((Ac_full + Ac_full.T) > 0).astype(np.float64)

def score(y, p): return nmi(y, p), ari(y, p)
def agg(r): r = np.array(r); return dict(nmi=r[:, 0].mean(), nmi_sd=r[:, 0].std(), ari=r[:, 1].mean(), ari_sd=r[:, 1].std())
def spec(A, y, seeds=3):
    d = np.asarray(A.sum(1)).ravel(); s = sp.diags(1 / np.sqrt(np.maximum(d, 1e-12)))
    _, V = sla.eigsh(s @ A @ s, k=40, which='LA', tol=1e-3, v0=np.random.RandomState(0).uniform(-1, 1, A.shape[0]))
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return agg([score(y, KMeans(40, n_init=1, random_state=i).fit_predict(V)) for i in range(seeds)])
def knn(X, k=10, bs=2048):
    n = len(X); X = torch.from_numpy(X); X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12); R = []; C = []
    for i in range(0, n, bs):
        S = X[i:i + bs] @ X.T; S[torch.arange(S.shape[0]), torch.arange(i, i + S.shape[0])] = -2
        idx = S.topk(k, dim=1).indices.numpy(); R.append(np.repeat(np.arange(i, i + len(idx)), k)); C.append(idx.ravel())
    A = sp.coo_matrix((np.ones(n * k), (np.concatenate(R), np.concatenate(C))), shape=(n, n)).tocsr(); return ((A + A.T) > 0).astype(np.float64)

if arg == 'citation':
    json.dump(spec(Ac_full, y_full), open(f'{out}/citation.json', 'w'), indent=1); sys.exit()
for m in arg.split(','):
    f = f'{out}/{m}.json'
    if os.path.exists(f): continue
    t0 = time.time(); raw = np.load(EMB + f'{m}_title_abstract_embeddings_with_labels_mag_ids.npy', mmap_mode='r')
    X0 = np.ascontiguousarray(raw[:, :-2]).astype(np.float32); lab = np.asarray(raw[:, -1]).astype(int); nodes = np.arange(len(X0))
    if len(X0) == N: assert (lab == y_full).all(), 'embedding rows are not in ogbn node order'
    if len(X0) < N:
        i = np.nonzero(y_full[:len(lab)] != lab)[0][0]; nodes = np.concatenate([np.arange(i), np.arange(i + 1, N)]); assert (y_full[nodes] == lab).all()
    ok = np.isfinite(X0).all(1); X0 = X0[ok]; nodes = nodes[ok]; y = y_full[nodes]; Ac = Ac_full[nodes][:, nodes]
    res = dict(n_rows=int(len(nodes)), dim=int(X0.shape[1]))
    for v in ('raw', 'std'):
        X = X0 if v == 'raw' else (X0 - X0.mean(0)) / (X0.std(0) + 1e-6)
        res[f'kmeans_{v}'] = agg([score(y, KMeans(40, n_init=1, random_state=s).fit_predict(X)) for s in range(5)])
        A = knn(X); res[f'spectral_{v}'] = spec(A, y); res[f'fused_{v}'] = spec(A + Ac, y)
        print(m, v, {k: round(res[f'{k}_{v}']['nmi'], 3) for k in ('kmeans', 'spectral', 'fused')}, round(time.time() - t0), 's', flush=True)
    json.dump(res, open(f, 'w'), indent=1)
