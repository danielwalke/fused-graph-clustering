"""Figure 2: K-Means NMI versus model size, raw and standardized embeddings. Reads the JSON files of reproduce.py.
Usage (from code/): python3 size_figure.py [BENCHMARK_DIR]   (default ../results/study/benchmark)"""
import os; os.makedirs('../results/figures', exist_ok=True)
import sys, glob, json, os, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else '../results/study/benchmark'
params = {'qwen3_0.6b': 0.6, 'qwen3_1.7b': 1.7, 'qwen3_4b': 4, 'qwen3_8b': 8, 'qwen3_32b_awq': 32, 'llama_3.2_1b': 1.2, 'llama_3.2_3b': 3.2, 'llama_3.1_8b': 8,
          'qwen3_embedding_0.6b': 0.6, 'qwen3_embedding_4b': 4, 'qwen3_embedding_8b': 8, 'bge_small_en_v1.5': 0.033, 'bge_base_en_v1.5': 0.109, 'bge_large_en_v1.5': 0.335, 'nomic_embed_text_v1.5': 0.137}
R = {m: json.load(open(f'{D}/{m}.json')) for m in params if os.path.exists(f'{D}/{m}.json')}
fam = {'Qwen3 (generic)': [m for m in R if m.startswith('qwen3_') and 'embedding' not in m], 'Llama 3.x (generic)': [m for m in R if m.startswith('llama')],
       'Qwen3-Embedding': [m for m in R if 'qwen3_embedding' in m], 'BGE': [m for m in R if 'bge' in m], 'Nomic Embed': [m for m in R if 'nomic' in m]}
col = {'Qwen3 (generic)': '#D55E00', 'Llama 3.x (generic)': '#CC79A7', 'Qwen3-Embedding': '#0072B2', 'BGE': '#555555', 'Nomic Embed': '#E69F00'}
mk = {'Qwen3 (generic)': 'o', 'Llama 3.x (generic)': 's', 'Qwen3-Embedding': '^', 'BGE': 'D', 'Nomic Embed': 'P'}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for a, (key, t) in zip(ax, [('kmeans_raw', 'A) raw embeddings'), ('kmeans_std', 'B) standardized embeddings')]):
    for f, ms in fam.items():
        ms = sorted(ms, key=lambda m: params[m]); a.plot([params[m] for m in ms], [R[m][key]['nmi'] for m in ms], mk[f] + '-', c=col[f], label=f, ms=4, lw=1.2)
    a.set_xscale('log'); a.set_title(t, fontsize=11); a.set_xlabel('parameters (B)', fontsize=10); a.tick_params(labelsize=10); a.grid(alpha=.3)
ax[0].set_ylabel('$K$-Means NMI ($K$=40)', fontsize=10); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, fontsize=8, frameon=False)
plt.tight_layout(rect=(0, 0.09, 1, 1)); plt.savefig('../results/figures/size_raw_vs_std.pdf')
