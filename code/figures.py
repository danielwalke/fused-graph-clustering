"""Figures from struct_out/*.json -> ../figures/*.pdf (vector)."""
import os; os.makedirs('../results/figures', exist_ok=True)
import json, glob, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10.5, 'axes.labelsize': 10, 'legend.fontsize': 9, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
OI = dict(cit='#E69F00', emb='#0072B2', fus='#009E73', shuf='#CC79A7', grey='#777777')
NAMES = {'llama_3.2_1b': 'Llama 3.2 1B', 'bge_base_en_v1.5': 'BGE-base'}
D = {}
for f in sorted(glob.glob('../results/study/structure/structure_*.json')):
    r = json.load(open(f)); D[r['model']] = r
ms = [m for m in NAMES if m in D]; LS = {ms[0]: '-', **({ms[1]: '--'} if len(ms) > 1 else {})}
# ---------- Fig 1: homophily and connectivity
fig = plt.figure(figsize=(6.6, 6.0)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.62, wspace=0.42)
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
r0 = D[ms[0]]; H = lambda k: np.mean([D[m]['homophily'][k] for m in ms]); NE = lambda k: np.mean([D[m]['homophily']['n_edges'][k] for m in ms])
oc = NE('citation') - NE('both'); oe = NE('knn') - NE('both')
lab = ['Citation\n(all)', 'kNN\n(all)', 'Citation\nonly', 'kNN\nonly', 'In\nboth']; vals = [H('citation'), H('knn'), H('only_citation'), H('only_knn'), H('both')]; cnt = [NE('citation'), NE('knn'), oc, oe, NE('both')]
ax[0].bar(range(5), vals, color=[OI['cit'], OI['emb'], '#F2C46D', '#7FB8DD', OI['fus']]); ax[0].set_xticks(range(5)); ax[0].set_xticklabels(lab, fontsize=8.5); ax[0].set_ylim(0, 1); ax[0].set_ylabel('Edge homophily')
for i, (v, c) in enumerate(zip(vals, cnt)): ax[0].text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=9)
ax[0].set_title('A  Edge homophily', loc='left')
bc = (np.arange(10) + 0.5) / 10; w = 0.04
ax[1].bar(bc - w / 2 - 0.002, np.array(r0['node_homophily_citation_hist']) / sum(r0['node_homophily_citation_hist']), w, color=OI['cit'], label='Citation graph')
ax[1].bar(bc + w / 2 + 0.002, np.array(r0['node_homophily_knn_hist']) / sum(r0['node_homophily_knn_hist']), w, color=OI['emb'], label='Text kNN graph')
ax[1].set_xlim(0, 1); ax[1].set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1]); ax[1].set_xlabel("Share of a paper's neighbors that\nhave the paper's own area (0 to 1)"); ax[1].set_ylabel('Share of papers'); ax[1].legend(frameon=False, loc='upper center', fontsize=8.5); ax[1].set_ylim(0, 0.42); ax[1].set_title('B  Per-paper homophily', loc='left')
bins = r0['degree_bins']; x = np.arange(len(bins)); a_ = r0['ablation']
for key, c, l in [('citation_only', 'cit', 'Citation only'), ('embedding_only', 'emb', 'Text only'), ('fused_w1', 'fus', 'Fused')]:
    ax[2].plot(x, a_[key]['acc_by_degree'], color=OI[c], marker={'cit': 'o', 'emb': 's', 'fus': '^'}[c], ms=5, lw=1.6, ls='--' if c == 'fus' else '-', label=l)
ax[2].set_xticks(x); ax[2].set_xticklabels(bins); ax[2].set_xlabel('Number of links (citations and references) of a paper'); ax[2].set_ylabel('Papers in the majority area\nof their cluster'); ax[2].set_ylim(0, 0.85); ax[2].set_title('C  Citations are weak for papers with few links', loc='left')
ax[2].legend(frameon=False, loc='upper left', ncol=3, fontsize=9); ax[2].text(5.0, 0.75, 'Text only and\nfused overlap', ha='right', fontsize=8.5, color='0.3')
ax2 = ax[2].twinx(); ax2.bar(x, np.array(r0['frac_nodes_per_bin']) * 100, 0.55, color=OI['grey'], alpha=0.25); ax2.set_ylim(0, 100); ax2.set_ylabel('Share of all papers (%)', color='0.4'); ax2.tick_params(axis='y', colors='0.4'); ax2.spines['right'].set_visible(True); ax2.spines['right'].set_color('0.6'); ax[2].set_zorder(ax2.get_zorder() + 1); ax[2].patch.set_visible(False)
fig.savefig('../results/figures/homophily_connectivity.pdf', bbox_inches='tight'); plt.close(fig)
# ---------- Fig 2: ablation
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3))
ws = [0, 0.25, 0.5, 1, 2, 4]; keys = ['embedding_only'] + [f'fused_w{w}' for w in ws[1:]]; xs = np.arange(len(ws) + 1)
for m in ms:
    a = D[m]['ablation']; ys = [a[k]['nmi'] for k in keys] + [a['citation_only']['nmi']]
    ax[0].plot(xs, ys, LS[m], color=OI['fus'], marker='o', ms=4, label=NAMES[m])
    ax[0].text(3.18, a['fused_shuffled_citation']['nmi'], NAMES[m].split()[0], fontsize=8.5, va='center', color=OI['shuf']); ax[0].scatter([3], [a['fused_shuffled_citation']['nmi']], marker='x', color=OI['shuf'], s=70, zorder=5, linewidths=2, label='Shuffled citations, weight 1' if m == ms[0] else None)
ax[0].set_xticks(xs); ax[0].set_xticklabels(['0\n(text only)', '0.25', '0.5', '1', '2', '4', '$\\infty$\n(citations only)']); ax[0].set_xlabel('Weight of the citation edges'); ax[0].set_ylabel('NMI'); ax[0].legend(frameon=False, loc='lower center', fontsize=8.5); ax[0].set_title('A  Fusion weight', loc='left')
ks = [5, 10, 20, 40]
for m in ms:
    s = D[m].get('k_sweep')
    if not s: continue
    ax[1].plot(range(4), [s[str(k)]['embedding']['nmi'] for k in ks], LS[m], color=OI['emb'], marker='o', ms=4, label='Text kNN' if m == ms[-1] else None)
    ax[1].plot(range(4), [s[str(k)]['fused']['nmi'] for k in ks], LS[m], color=OI['fus'], marker='o', ms=4, label='Fused' if m == ms[-1] else None)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(ks); ax[1].set_xlabel('Neighbors $k$ in the text graph'); ax[1].set_ylabel('NMI'); ax[1].set_ylim(0.425, 0.53); from matplotlib.lines import Line2D
ax[1].legend(handles=[Line2D([], [], color=OI['emb'], marker='o', label='Text kNN'), Line2D([], [], color=OI['fus'], marker='o', label='Fused'), Line2D([], [], color='k', ls='-', label=NAMES[ms[0]]), Line2D([], [], color='k', ls='--', label=NAMES[ms[1]])], frameon=False, fontsize=8.5, loc='lower right', ncol=2); ax[1].set_title('B  Neighborhood size', loc='left')
fig.tight_layout(); fig.savefig('../results/figures/ablation.pdf', bbox_inches='tight'); plt.close(fig)
# ---------- Fig 3: cluster shape (grouped by area size)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3))
n = np.array([p['n'] for p in D[ms[0]]['shape']['per_class']]); groups = [('Large\n(>5,000)', n > 5000), ('Medium\n(1,000-5,000)', (n > 1000) & (n <= 5000)), ('Small\n(<1,000)', n <= 1000)]
def gm(key, mask): return np.mean([np.mean(np.array([p[key] for p in D[m]['shape']['per_class']])[mask]) for m in ms])
x = np.arange(3); w = 0.38
ax[0].bar(x - w / 2, [gm('ncm_acc', mk) for _, mk in groups], w, color=OI['cit'], label='Nearest class mean\n(assumes round areas)'); ax[0].bar(x + w / 2, [gm('knn_acc', mk) for _, mk in groups], w, color=OI['emb'], label='Majority of 10 neighbors\n(local)')
for i, (_, mk) in enumerate(groups): ax[0].text(i, 0.96 if i == 0 else 0.76 if i == 1 else 0.66, f'{mk.sum()} areas', ha='center', fontsize=8, color='0.3')
ax[0].set_xticks(x); ax[0].set_xticklabels([g for g, _ in groups], fontsize=8.5); ax[0].set_ylim(0, 1.05); ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax[0].set_ylabel('Share of papers assigned\nto their own area'); ax[0].legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.32), fontsize=8.5, ncol=1, handlelength=1.2); ax[0].set_title('A  Which description fits?', loc='left')
ax[1].bar(x - w / 2, [gm('cit_largest_frac', mk) for _, mk in groups], w, color=OI['cit'], label='Citation graph'); ax[1].bar(x + w / 2, [gm('knn_largest_frac', mk) for _, mk in groups], w, color=OI['emb'], label='Text kNN graph')
ax[1].set_xticks(x); ax[1].set_xticklabels([g for g, _ in groups], fontsize=8.5); ax[1].set_ylim(0, 1.05); ax[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax[1].set_ylabel('Share of an area\'s papers in its\nlargest connected part'); ax[1].legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.32), fontsize=8.5, ncol=1); ax[1].set_title('B  Is an area one connected piece?', loc='left')
fig.tight_layout(); fig.savefig('../results/figures/cluster_shape.pdf', bbox_inches='tight'); plt.close(fig)
print('ok')
