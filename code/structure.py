"""Why does spectral/fused clustering work? Homophily, connectivity, ablation, cluster-shape analysis.
Usage: python3 structure.py OUTDIR MODEL PREP   (PREP = raw|std)   -> OUTDIR/structure_MODEL.json (+ .npz arrays)"""
import sys, os, json, time, numpy as np, pandas as pd, scipy.sparse as sp, scipy.sparse.linalg as sla, torch
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
torch.set_num_threads(int(os.environ.get('THREADS', 12)))
ROOT = os.environ.get('ARXIV_RAW', 'data/ogbn_arxiv/raw/')
EMB = os.environ.get('EMB_DIR', 'data/embeddings/')
out, m, prep = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
y_full = pd.read_csv(ROOT + 'node-label.csv.gz', header=None).values.ravel(); N = len(y_full)
E_ = pd.read_csv(ROOT + 'edge.csv.gz', header=None).values
Ac = sp.coo_matrix((np.ones(len(E_)), (E_[:, 0], E_[:, 1])), shape=(N, N)).tocsr(); Ac = ((Ac + Ac.T) > 0).astype(np.float64); Ac.setdiag(0); Ac.eliminate_zeros()
raw = np.load(EMB + f'{m}_title_abstract_embeddings_with_labels_mag_ids.npy', mmap_mode='r')
X = np.ascontiguousarray(raw[:, :-2]).astype(np.float32); assert len(X) == N and np.isfinite(X).all(), 'use a model without missing/NaN rows'
if prep == 'std': X = (X - X.mean(0)) / (X.std(0) + 1e-6)
y = y_full; rng = np.random.default_rng(0)

def knn(X, k=10, bs=2048):
    n = len(X); T = torch.from_numpy(X); T = T / T.norm(dim=1, keepdim=True).clamp_min(1e-12); R = []; C = []
    for i in range(0, n, bs):
        S = T[i:i + bs] @ T.T; S[torch.arange(S.shape[0]), torch.arange(i, i + S.shape[0])] = -2
        C.append(S.topk(k, dim=1).indices.numpy())
    idx = np.concatenate(C); R = np.repeat(np.arange(n), k)
    A = sp.coo_matrix((np.ones(n * k), (R, idx.ravel())), shape=(n, n)).tocsr(); return ((A + A.T) > 0).astype(np.float64), idx
def spec(A, seeds=3):
    d = np.asarray(A.sum(1)).ravel(); s = sp.diags(1 / np.sqrt(np.maximum(d, 1e-12)))
    _, V = sla.eigsh(s @ A @ s, k=40, which='LA', tol=1e-3, v0=np.random.RandomState(0).uniform(-1, 1, A.shape[0])); V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    P = [KMeans(40, n_init=1, random_state=i).fit_predict(V) for i in range(seeds)]
    r = np.array([(nmi(y, p), ari(y, p)) for p in P]); return dict(nmi=r[:, 0].mean(), nmi_sd=r[:, 0].std(), ari=r[:, 1].mean(), ari_sd=r[:, 1].std()), P[0]
def cluster_acc(p):  # majority-label accuracy per node
    ct = pd.crosstab(p, y); maj = ct.values.argmax(1); return (maj[np.searchsorted(ct.index.values, p)] == y)
def homophily(A):
    A = sp.triu(A).tocoo(); return float(np.average(y[A.row] == y[A.col], weights=A.data))
R = dict(model=m, prep=prep); t0 = time.time()
A, idx = knn(X); print('knn', round(time.time() - t0), flush=True)
# ---- homophily / overlap
both = A.multiply(Ac); only_c = Ac - both; only_e = A - both
R['homophily'] = dict(citation=homophily(Ac), knn=homophily(A), fused=homophily(A + Ac), both=homophily(both), only_citation=homophily(only_c), only_knn=homophily(only_e),
    n_edges=dict(citation=int(Ac.nnz // 2), knn=int(A.nnz // 2), both=int(both.nnz // 2)), citation_edges_also_knn=float(both.nnz / Ac.nnz))
dc = np.asarray(Ac.sum(1)).ravel(); de = np.asarray(A.sum(1)).ravel()
nh = lambda M: np.asarray((M.multiply(y[:, None] == y[None, :]) if False else sp.csr_matrix(M)).sum(1)).ravel()
Mc = sp.triu(Ac).tocoo(); same = (y[Mc.row] == y[Mc.col]).astype(float)
cs = np.bincount(Mc.row, same, N) + np.bincount(Mc.col, same, N); R['node_homophily_citation_hist'] = np.histogram(np.where(dc > 0, cs / np.maximum(dc, 1), np.nan)[dc > 0], bins=10, range=(0, 1))[0].tolist()
Me = sp.triu(A).tocoo(); same = (y[Me.row] == y[Me.col]).astype(float)
es = np.bincount(Me.row, same, N) + np.bincount(Me.col, same, N); R['node_homophily_knn_hist'] = np.histogram((es / np.maximum(de, 1)), bins=10, range=(0, 1))[0].tolist()
# ---- connectivity
def comp(M):
    k, l = connected_components(M, directed=False); s = np.sort(np.bincount(l))[::-1]; return dict(n_components=int(k), largest=int(s[0]), isolated=int((np.bincount(l) == 1).sum()))
R['connectivity'] = dict(citation=comp(Ac), knn=comp(A), fused=comp(A + Ac), deg_citation=dict(mean=float(dc.mean()), median=float(np.median(dc)), min=float(dc.min()), p_le2=float((dc <= 2).mean()), p_le1=float((dc <= 1).mean()), max=float(dc.max())),
    deg_knn=dict(mean=float(de.mean()), median=float(np.median(de)), min=float(de.min()), max=float(de.max())))
# ---- cluster shape: spherical (nearest class mean) vs local (kNN vote) separability
T = torch.from_numpy(X); T = T / T.norm(dim=1, keepdim=True).clamp_min(1e-12); Tn = T.numpy()
mu = np.stack([Tn[y == c].mean(0) for c in range(40)]); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
ncm = (Tn @ mu.T).argmax(1); ncm_acc = ncm == y
vote = np.array([np.bincount(y[r], minlength=40).argmax() for r in idx]); knn_acc = vote == y
shape = []
for c in range(40):
    ii = np.nonzero(y == c)[0]; S = Tn[rng.choice(ii, min(3000, len(ii)), replace=False)]; S = S - S.mean(0); ev = np.linalg.svd(S, compute_uv=False) ** 2
    sub = A[ii][:, ii]; k, l = connected_components(sub, directed=False); cnt = np.sort(np.bincount(l))[::-1]
    subc = Ac[ii][:, ii]; kc, lc = connected_components(subc, directed=False); cc = np.sort(np.bincount(lc))[::-1]
    shape.append(dict(cls=c, n=int(len(ii)), ncm_acc=float(ncm_acc[ii].mean()), knn_acc=float(knn_acc[ii].mean()), part_ratio=float(ev.sum() ** 2 / (ev ** 2).sum()), top1_var=float(ev[0] / ev.sum()),
        knn_largest_frac=float(cnt[0] / len(ii)), knn_modes=int((cnt >= 0.05 * len(ii)).sum()), cit_largest_frac=float(cc[0] / len(ii))))
R['shape'] = dict(ncm_acc=float(ncm_acc.mean()), knn_acc=float(knn_acc.mean()), per_class=shape)
# ---- ablation + degree analysis
bins = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 10 ** 9)]
def by_deg(corr): return [float(corr[(dc >= a) & (dc <= b)].mean()) for a, b in bins]
R['degree_bins'] = [f'{a}' if a == b else (f'{a}+' if b > 10 ** 8 else f'{a}-{b}') for a, b in bins]; R['frac_nodes_per_bin'] = [float(((dc >= a) & (dc <= b)).mean()) for a, b in bins]
abl = {}; perm = rng.permutation(N); Ash = Ac[perm][:, perm]
for name, M in [('embedding_only', A), ('citation_only', Ac)] + [(f'fused_w{w}', A + w * Ac) for w in (0.25, 0.5, 1, 2, 4)] + [('fused_shuffled_citation', A + Ash)]:
    r, p = spec(M); r['acc'] = float(cluster_acc(p).mean()); r['acc_by_degree'] = by_deg(cluster_acc(p)); abl[name] = r; print(name, round(r['nmi'], 3), round(time.time() - t0), flush=True)
R['ablation'] = abl; json.dump(R, open(f'{out}/structure_{m}_{prep}.json', 'w'), indent=1)
ksw = {}
for k in (5, 20, 40):
    Ak, _ = knn(X, k); a, _ = spec(Ak); b, _ = spec(Ak + Ac); ksw[k] = dict(embedding=a, fused=b); print('k', k, round(a['nmi'], 3), round(b['nmi'], 3), flush=True)
ksw[10] = dict(embedding=abl['embedding_only'], fused=abl['fused_w1']); R['k_sweep'] = ksw
json.dump(R, open(f'{out}/structure_{m}_{prep}.json', 'w'), indent=1)
