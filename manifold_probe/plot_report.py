"""Report versions of fig2/fig3: level names Close/Medium/Far/Outskirt, no suptitle (the doc caption carries it).
usage: python plot_report.py <results_dir> <out_dir>"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RES, OUT = sys.argv[1], sys.argv[2]
SURF, INK, INK2, GRID = '#ffffff', '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
BAND_RAMP = ['#0e3d7e', '#2370cd', '#519ced', '#9dc8f7']
BANDS = ['b1_1-10', 'b2_11-100', 'b3_101-1000', 'b4_random']
LEVEL = ['Close', 'Medium', 'Far', 'Outskirt']
LEVEL_TICK = ['Close\nranks 1–10', 'Medium\nranks 11–100', 'Far\nranks 101–1000', 'Outskirt\nrandom']
DS_TITLE = {'msmarco': 'MS MARCO dev', 'scidocs': 'BEIR SciDocs'}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'legend.frameon': False, 'savefig.dpi': 200,
})


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('saved', f'{OUT}/{name}.png')


def tau():
    R = json.load(open(f'{RES}/graph800.json'))
    series = [('dot', 'd1 = dot product', BLUE, 'o'), ('-graph_DC', 'd1 = graph distance, DC', ORANGE, 's'),
              ('-graph_UC', 'd1 = graph distance, UC', AQUA, 'D')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    x = np.arange(4)
    for ax, ds in zip(axes, ['msmarco', 'scidocs']):
        for k, (key, lab, col, m) in enumerate(series):
            v = np.array([R[ds][b][key][:3] for b in BANDS])
            ax.errorbar(x + (k - 1) * 0.09, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, lw=2,
                        marker=m, ms=8, mec=SURF, mew=1.5, capsize=0, elinewidth=1.5, label=lab, zorder=3 + k)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x, LEVEL_TICK)
        ax.set_title(DS_TITLE[ds], loc='left')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Kendall’s τ with d2 (RankLLaMA)')
    axes[0].legend(handles=[Line2D([], [], color=c, lw=2, marker=m, ms=8, mec=SURF, mew=1.5, label=l)
                            for _, l, c, m in series], loc='upper right', fontsize=9.5, labelcolor=INK2)
    save(fig, 'fig_tau_by_level')


def gap():
    R = {r['dataset']: r for r in json.load(open(f'{RES}/bands800.json'))}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, constrained_layout=True)
    for ax, ds in zip(axes, ['msmarco', 'scidocs']):
        C = R[ds]['C_concordance_by_gap']
        ed = np.array(C['edges'])
        for b, lab, col in zip(BANDS, LEVEL, BAND_RAMP):
            y = np.array([np.nan if v is None else v for v, n in C[b]])
            xs = np.arange(len(y))
            ax.plot(xs, y, color=col, lw=2, marker='o', ms=7, mec=SURF, mew=1.5, label=lab)
            ax.annotate(lab, (xs[-1], y[-1]), xytext=(6, 0), textcoords='offset points', va='center',
                        fontsize=9, color=INK2)
        ax.axhline(0.5, color=INK2, lw=1, ls='--')
        ax.text(len(ed) - 1.4, 0.503, 'chance', color=INK2, fontsize=9, va='bottom', ha='right')
        ax.set_xticks(np.arange(len(ed) - 1), [f'{lo * 1e3:.1f}–{hi * 1e3:.1f}' if i < len(ed) - 2 else f'>{lo * 1e3:.1f}'
                                                for i, (lo, hi) in enumerate(zip(ed[:-1], ed[1:]))],
                      rotation=30, fontsize=9)
        ax.set_xlabel('dot-product gap |Δd1| between the two passages (×10⁻³)')
        ax.set_title(DS_TITLE[ds], loc='left')
        ax.set_xlim(-0.3, len(ed) - 1 + 0.9)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('concordance rate of d1 and d2')
    axes[0].legend(title='distance level', loc='upper left', fontsize=9.5, title_fontsize=9.5, labelcolor=INK2)
    save(fig, 'fig_concordance_by_gap')


tau()
gap()
