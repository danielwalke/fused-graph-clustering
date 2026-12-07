"""Cluster-size statistics of text-only vs fused spectral clusters (explains the ARI gain). Usage: sizes.py OUTDIR MODEL PREP"""
import sys, re
src = open('structure.py').read().split("R = dict(model=m")[0]
sys.argv = ['x'] + sys.argv[1:]; exec(src)
A, idx = knn(X); res = {}
def stats(p):
    c = np.bincount(p, minlength=40) / len(p); e = -(c[c > 0] * np.log(c[c > 0])).sum()
    ct = pd.crosstab(p, y); frac = ct.values.max(1) / ct.values.sum(1)
    return dict(largest_share=float(c.max()), smallest_share=float(c.min()), size_entropy=float(e / np.log(40)), mean_purity=float(frac.mean()), true_largest=float(np.bincount(y).max() / len(y)), true_entropy=float((lambda t: -(t[t > 0] * np.log(t[t > 0])).sum() / np.log(40))(np.bincount(y) / len(y))))
for name, M in [('embedding_only', A), ('fused_w1', A + Ac)]:
    r, p = spec(M); res[name] = dict(nmi=r['nmi'], ari=r['ari'], **stats(p)); print(name, res[name], flush=True)
json.dump(res, open(f'{out}/sizes_{m}.json', 'w'), indent=1)
