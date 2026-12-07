"""Insert the recomputed rows (results/study/repair/*.npz) into the original embedding files.
Usage (from code/): python3 repair_nonfinite/patch_embeddings.py ORIGINAL_DIR PATCHED_DIR
Original files stay untouched. Checks: only the non-finite rows change, label/id columns stay identical, result is finite."""
import sys, os, numpy as np, pandas as pd
src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
REP = '../results/study/repair/'; RAW = os.environ.get('ARXIV_RAW', '../data/ogbn_arxiv/raw/'); MAP = os.environ.get('ARXIV_MAP', '../data/ogbn_arxiv/mapping/nodeidx2paperid.csv.gz')
y = pd.read_csv(RAW + 'node-label.csv.gz', header=None).values.ravel(); mag = pd.read_csv(MAP).iloc[:, 1].values
name = lambda m: f'{m}_title_abstract_embeddings_with_labels_mag_ids.npy'
for m in ('qwen3_8b', 'qwen3_embedding_8b'):  # 34 rows each: float16 overflow, recomputed in float32
    A = np.load(src + name(m)); z = np.load(REP + f'fp32cpu_{m}.npz'); idx, e = z['idx'], z['emb']
    bad = np.nonzero(~np.isfinite(A[:, :-2]).all(1))[0]; assert set(bad) == set(idx) and len(idx) == 34
    B = A.copy(); B[idx, :-2] = e; assert np.isfinite(B).all() and np.array_equal(B[:, -2:], A[:, -2:])
    ok = np.ones(len(A), bool); ok[idx] = False; assert np.array_equal(B[ok], A[ok]); np.save(dst + name(m), B); print(m, 'patched', len(idx), 'rows')
m = 'qwen3_32b_awq'  # 1 row missing (node 102053): insert it
A = np.load(src + name(m)); z = np.load(REP + 'fixed_f32lastlayer_qwen3_32b_node102053.npz'); N = int(z['node']); assert A.shape[0] == len(y) - 1 and int(z['label']) == y[N]
row = np.concatenate([z['emb'].astype(np.float32), np.float32([mag[N]]), np.float32([y[N]])])[None]; B = np.insert(A, N, row, axis=0)
assert np.isfinite(B).all() and (B[:, -1].astype(int) == y).all() and (np.abs(B[:, -2].astype(np.float64) - mag) / mag).max() < 1e-6
np.save(dst + name(m), B); print(m, 'inserted node', N)
