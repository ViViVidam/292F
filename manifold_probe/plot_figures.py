"""
Figures for the manifold probe (800 queries per dataset).
 fig1_euclid_vs_manifold : MA-DPR Fig. 2 style - per (query, passage) pair, Euclidean distance (x) vs
                           graph/manifold distance d_DC (y); colour = RankLLaMA score, qrels-relevant pairs in orange
 fig2_tau_by_band        : Kendall tau with RankLLaMA per band, for dot / graph DC / graph UC (95% bootstrap CI)
 fig3_concordance_by_gap : pairwise agreement dot vs RankLLaMA at matched |delta dot|, per band (range-restriction control)
usage: python plot_figures.py <results_dir> <out_dir>
"""
import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

W = '/mnt/storage/wentai/manifold_probe'
RES, OUT = sys.argv[1], sys.argv[2]

# reference palette (dataviz skill): light surface, inks, categorical slots 1-3, blue sequential ramp
SURF, INK, INK2, GRID = '#ffffff', '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SEQ = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
SEQ_CMAP = LinearSegmentedColormap.from_list('blue_seq', SEQ)
BAND_RAMP = ['#0e3d7e', '#2370cd', '#519ced', '#9dc8f7']  # near -> far (ordinal, all >= 2:1 except the lightest, labelled)
BANDS = ['b1_1-10', 'b2_11-100', 'b3_101-1000', 'b4_random']
BAND_LABEL = ['1–10\n(all 10)', '11–100\n(20 sampled)', '101–1000\n(100 sampled)', 'random\n(10, outside\ntop-1000)']
DS_TITLE = {'msmarco': 'MS MARCO dev', 'scidocs': 'BEIR SciDocs'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 11.5,
    'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'legend.frameon': False, 'savefig.dpi': 200,
})


def load_qrels(dataset):
    qrels = defaultdict(dict)
    if dataset == 'msmarco':
        for q, dd in json.load(open('/mnt/storage/wentai/msmarco_data/dev_qrel.json')).items():
            qrels[q] = {d: int(v) for d, v in dd.items()}
    else:
        for i, l in enumerate(open('/mnt/storage/wentai/beir_data/beir_datasets/scidocs/scidocs/qrels/test.tsv')):
            if i:
                q, d, s = l.rstrip('\n').split('\t')
                qrels[q][d] = int(s)
    return qrels


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('saved', f'{OUT}/{name}.png')


def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, ds in zip(axes, ['msmarco', 'scidocs']):
        qrels = load_qrels(ds)
        rows = [json.loads(l) for l in open(f'{W}/{ds}/all800_full.jsonl')]
        e = np.sqrt(np.clip(2 - 2 * np.array([r['dot'] for r in rows]), 0, None))
        g = np.array([r['g_DC'] for r in rows])
        s = np.array([r['rerank'] for r in rows])
        rel = np.array([qrels.get(r['qid'], {}).get(r['docid'], 0) > 0 for r in rows])
        ok = np.isfinite(g)
        vmin, vmax = np.percentile(s, [2, 98])
        o = np.argsort(s)
        o = o[ok[o] & ~rel[o]]
        sc = ax.scatter(e[o], g[o], c=s[o], cmap=SEQ_CMAP, vmin=vmin, vmax=vmax, s=3, lw=0, alpha=0.55,
                        rasterized=True)
        r = rel & ok
        ax.scatter(e[r], g[r], s=16, c=ORANGE, edgecolors=SURF, linewidths=0.6, zorder=3, rasterized=True)
        lim = [min(e.min(), g[ok].min()) * 0.98, None]
        ax.plot([lim[0], e.max()], [lim[0], e.max()], color=INK2, lw=1, ls='--', zorder=4)
        rho = np.corrcoef(e[ok], g[ok])[0, 1]
        ax.set_title(f'{DS_TITLE[ds]}  ({len(rows):,} pairs, 800 queries)', loc='left')
        ax.text(0.02, 0.97, f'Pearson r(Euclid, graph) = {rho:.2f}\nrelevant (qrels) pairs: {r.sum():,}',
                transform=ax.transAxes, ha='left', va='top', fontsize=8.5, color=INK2)
        ax.set_xlabel('Euclidean distance  $\\|q-d\\|=\\sqrt{2-2\\,q\\cdot d}$')
        ax.set_ylabel('manifold distance  $d_{\\mathrm{DC}}$ (kNN graph, K=8)')
        cb = fig.colorbar(sc, ax=ax, pad=0.01, aspect=30)
        cb.set_label('RankLLaMA score', color=INK2)
        cb.outline.set_visible(False)
        cb.solids.set_alpha(1)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc=ORANGE, mec=SURF, ms=7, label='relevant (qrels)'),
                        Line2D([], [], marker='o', ls='', mfc=SEQ[4], mec=SEQ[4], ms=5,
                               label='all other pairs, coloured by RankLLaMA score'),
                        Line2D([], [], color=INK2, lw=1, ls='--', label='graph distance = Euclidean')],
               loc='outside lower center', ncol=3, fontsize=9, labelcolor=INK2)
    fig.suptitle('Euclidean vs MA-DPR manifold distance per (query, passage) pair — RepLLaMA-8B',
                 x=0.01, ha='left', color=INK, fontsize=12.5, fontweight='bold')
    save(fig, 'fig1_euclid_vs_manifold')


def fig2():
    R = json.load(open(f'{RES}/graph800.json'))
    series = [('dot', 'dot product', BLUE, 'o'), ('-graph_DC', 'graph distance DC (Euclid. edges)', ORANGE, 's'),
              ('-graph_UC', 'graph distance UC (hops)', AQUA, 'D')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, constrained_layout=True)
    x = np.arange(4)
    for ax, ds in zip(axes, ['msmarco', 'scidocs']):
        for k, (key, lab, col, m) in enumerate(series):
            v = np.array([R[ds][b][key][:3] for b in BANDS])
            xo = x + (k - 1) * 0.09
            ax.errorbar(xo, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, lw=2, marker=m,
                        ms=8, mec=SURF, mew=1.5, capsize=0, elinewidth=1.5, label=lab, zorder=3 + k)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x, BAND_LABEL)
        ax.set_xlabel('dense-retrieval rank band (by dot product)')
        ax.set_title(DS_TITLE[ds], loc='left')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Kendall τ with RankLLaMA\n(per query, mean ± 95% CI)')
    axes[0].legend(handles=[Line2D([], [], color=c, lw=2, marker=m, ms=8, mec=SURF, mew=1.5, label=l)
                            for _, l, c, m in series], loc='upper right', fontsize=9, labelcolor=INK2)
    fig.suptitle('Agreement with the reranker falls with distance; graph (manifold) distance does not restore it',
                 x=0.01, ha='left', color=INK, fontsize=12.5, fontweight='bold')
    save(fig, 'fig2_tau_by_band')


def fig3():
    R = {r['dataset']: r for r in json.load(open(f'{RES}/bands800.json'))}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, constrained_layout=True)
    for ax, ds in zip(axes, ['msmarco', 'scidocs']):
        C = R[ds]['C_concordance_by_gap']
        ed = np.array(C['edges'])
        for b, lab, col in zip(BANDS, ['1–10', '11–100', '101–1000', 'random'], BAND_RAMP):
            vals = [v for v, n in C[b]]
            xs = np.arange(len(vals))
            y = np.array([np.nan if v is None else v for v in vals])
            ax.plot(xs, y, color=col, lw=2, marker='o', ms=7, mec=SURF, mew=1.5, label=lab)
            ax.annotate(lab, (xs[-1], y[-1]), xytext=(6, 0), textcoords='offset points', va='center',
                        fontsize=8.5, color=INK2)
        ax.axhline(0.5, color=INK2, lw=1, ls='--')
        ax.text(len(ed) - 1.4, 0.503, 'chance', color=INK2, fontsize=8.5, va='bottom', ha='right')
        ax.set_xticks(np.arange(len(ed) - 1), [f'{lo * 1e3:.1f}–{hi * 1e3:.1f}' if i < len(ed) - 2 else f'>{lo * 1e3:.1f}'
                                                for i, (lo, hi) in enumerate(zip(ed[:-1], ed[1:]))],
                      rotation=30, fontsize=8.5)
        ax.set_xlabel('|Δdot| between the two passages (×10⁻³, octile bins)')
        ax.set_title(DS_TITLE[ds], loc='left')
        ax.set_xlim(-0.3, len(ed) - 1 + 0.6)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('P[dot and RankLLaMA order the pair the same way]')
    axes[0].legend(title='rank band', loc='upper left', fontsize=9, title_fontsize=9, labelcolor=INK2)
    fig.suptitle('At the same dot-product gap, agreement is highest among the top-10 and vanishes for random passages',
                 x=0.01, ha='left', color=INK, fontsize=12.5, fontweight='bold')
    save(fig, 'fig3_concordance_by_gap')


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
