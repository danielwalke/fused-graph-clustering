"""Chord diagram of citations between the 40 arXiv subject areas (ogbn-arxiv). Output: ../results/figures/chord_citations.pdf"""
import os; os.makedirs('../results/figures', exist_ok=True)
import numpy as np, pandas as pd, scipy.sparse as sp, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Wedge
import os
R = os.environ.get('ARXIV_DIR', '../data/ogbn_arxiv/')
y = pd.read_csv(R + 'raw/node-label.csv.gz', header=None).values.ravel(); E = pd.read_csv(R + 'raw/edge.csv.gz', header=None).values
names = pd.read_csv(R + 'mapping/labelidx2arxivcategeory.csv.gz')['arxiv category'].str.replace('arxiv cs ', 'cs.').str.upper().str.replace('CS.', 'cs.').tolist()
C = np.zeros((40, 40)); np.add.at(C, (y[E[:, 0]], y[E[:, 1]]), 1); C = C + C.T; np.fill_diagonal(C, np.diag(C) / 2 * 2)  # symmetric counts; diagonal = 2*within edges
within = np.trace(C) / C.sum(); print('within-area fraction of edge ends', within)
off = C.copy(); np.fill_diagonal(off, 0); tot = C.sum(1)
# per-area share of citations leaving the area, and top partners
leave = off.sum(1) / tot
json.dump(dict(within=within, leave=dict(zip(names, leave)), top=sorted([(names[i], names[j], int(off[i, j] / 1)) for i in range(40) for j in range(i + 1, 40)], key=lambda t: -t[2])[:10]), open('../results/study/chord_stats.json', 'w'), indent=1)
from scipy.cluster.hierarchy import linkage, leaves_list
F = C / tot[:, None]  # fraction of an area's citation ends that go to each area
order = leaves_list(linkage(np.sqrt(F), 'average'))  # related areas end up next to each other
gap = 0.03; W = (2 * np.pi - 40 * gap) / 40; start = np.arange(40) * (W + gap)
pos = {int(c): [start[k], W] for k, c in enumerate(order)}
from scipy.cluster.hierarchy import fcluster
Z = linkage(np.sqrt(F), 'average'); grp = fcluster(Z, 7, 'maxclust'); OIc = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7']; col = {int(c): OIc[(grp[c] - 1) % 7] for c in range(40)}
fig = plt.figure(figsize=(6.6, 6.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.axis('off'); ax.set_aspect('equal')
P = lambda a, r=1.0: (r * np.cos(a), r * np.sin(a))
def w2a(c, v): return v / tot[c] * pos[c][1]
rank = {int(c): k for k, c in enumerate(order)}
seg = {}
for c in range(40):
    cur_a = pos[c][0] + w2a(c, C[c, c])
    for d in sorted([d for d in range(40) if d != c and off[c, d] > 0], key=lambda d: -((rank[d] - rank[c]) % 40)):
        w = w2a(c, off[c, d]); seg[(c, d)] = (cur_a, cur_a + w); cur_a += w
share = np.maximum(F, F.T); thr = np.sort(share[np.triu_indices(40, 1)])[::-1][110]
for v, i, j in sorted(((share[i, j], i, j) for i in range(40) for j in range(i + 1, 40) if off[i, j] > 0)):
    if v < thr: continue
    a0, a1 = seg[(i, j)]; b0, b1 = seg[(j, i)]; r = 0.95
    th = lambda s_, e_: np.linspace(s_, e_, 12)
    pts = [P(a, r) for a in th(a0, a1)]; codes = [Path.MOVETO] + [Path.LINETO] * 11
    pts += [(0, 0), P(b0, r)]; codes += [Path.CURVE3, Path.CURVE3]
    pts += [P(a, r) for a in th(b0, b1)][1:]; codes += [Path.LINETO] * 11
    pts += [(0, 0), P(a0, r)]; codes += [Path.CURVE3, Path.CURVE3]
    ax.add_patch(PathPatch(Path(pts, codes), fc=col[i if F[i, j] >= F[j, i] else j], ec='none', alpha=0.6, lw=0))
for c in range(40):
    s, wd = pos[c]; ax.add_patch(Wedge((0, 0), 1.0, np.degrees(s), np.degrees(s + wd), width=0.025, fc=col[c], ec='none'))
    inner = w2a(c, C[c, c]); ax.add_patch(Wedge((0, 0), 0.975, np.degrees(s), np.degrees(s + inner), width=0.05, fc=col[c], ec='k', lw=0.3, alpha=0.9))
    m = s + wd / 2; x, yy = P(m, 1.04); rot = np.degrees(m); ha = 'left'
    if 90 < rot % 360 < 270: rot += 180; ha = 'right'
    ax.text(x, yy, names[c], rotation=rot, rotation_mode='anchor', ha=ha, va='center', fontsize=11.5)
top = sorted(((off[i, j], i, j) for i in range(40) for j in range(i + 1, 40)), reverse=True)[:3]
for k_, (v, i, j) in enumerate(top):
    am = (np.mean(seg[(i, j)]) + np.mean(seg[(j, i)])); mid = np.array(P(np.mean(seg[(i, j)]), 1)) * 0.0
    pi, pj = np.array(P(np.mean(seg[(i, j)]), 0.55)), np.array(P(np.mean(seg[(j, i)]), 0.55)); q = (pi + pj) / 2
    ax.text(q[0] + 0.1, q[1] + [0.25, 0.12, -0.3][k_], f'{names[i]}\u2013{names[j]}\n{v/1000:.1f}k edges', fontsize=9, ha='center', va='center', bbox=dict(fc='w', ec='0.5', lw=0.5, pad=1.5, alpha=0.9))
fig.savefig('../results/figures/chord_citations.pdf', bbox_inches='tight', pad_inches=0.02); print('saved')
