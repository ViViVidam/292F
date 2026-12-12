"""
Does dot(q,d) agree with RankLLaMA(q,d) better locally (top ranks) than far away?

Per dataset, from pairs_scored.jsonl (bands b1 1-10 / b2 11-100 (20) / b3 101-1000 (100) / b4 random (10)):
 A. within-band rank correlation dot vs rerank, per query (Spearman, Kendall), mean + 95% bootstrap CI
 B. equal-n control: b2/b3 subsampled to 10 docs per query (Kendall), so every band has n=10 like b1
 C. dot-gap control: pairwise concordance P[sign(d_dot)=sign(d_rerank)] for doc pairs of the same query,
    binned by |d_dot| (shared bins), per band  -> compares bands at the same dot difference
 D. pooled over all 140 docs per query (with / without b4)
 E. score spreads per band (dot std, rerank std, rerank mean)
"""
import argparse
import json
from collections import defaultdict

import math

import numpy as np
from scipy.stats import kendalltau, spearmanr

BANDS = ['b1_1-10', 'b2_11-100', 'b3_101-1000', 'b4_random']


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(x)


def fmt(t):
    return f'{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]'


def pair_concordance(dot, rr):
    i, j = np.triu_indices(len(dot), 1)
    dd, dr = dot[i] - dot[j], rr[i] - rr[j]
    ok = dd != 0
    return np.abs(dd[ok]), (np.sign(dd[ok]) == np.sign(dr[ok])).astype(float)


def analyze(path, name, seed=0):
    rng = np.random.default_rng(seed)
    by_q = defaultdict(lambda: defaultdict(list))
    n_bad = 0
    for l in open(path):
        r = json.loads(l)
        if not math.isfinite(r['rerank']):
            n_bad += 1
            continue
        by_q[r['qid']][r['band']].append((r['dot'], r['rerank'], r['rank']))
    qids = sorted(by_q)
    res = {'dataset': name, 'n_queries': len(qids), 'n_nonfinite_dropped': n_bad}

    # A + E
    A, E = {}, {}
    for b in BANDS:
        sp, kt, sd_dot, sd_rr, mean_rr, mean_dot = [], [], [], [], [], []
        for q in qids:
            a = np.array(by_q[q][b])
            sp.append(spearmanr(a[:, 0], a[:, 1])[0])
            kt.append(kendalltau(a[:, 0], a[:, 1])[0])
            sd_dot.append(a[:, 0].std()); sd_rr.append(a[:, 1].std())
            mean_rr.append(a[:, 1].mean()); mean_dot.append(a[:, 0].mean())
        A[b] = {'spearman': boot_ci(sp), 'kendall': boot_ci(kt), 'n_per_query': len(by_q[qids[0]][b])}
        E[b] = {'dot_mean': float(np.mean(mean_dot)), 'dot_std_within_q': float(np.mean(sd_dot)),
                'rerank_mean': float(np.mean(mean_rr)), 'rerank_std_within_q': float(np.mean(sd_rr))}
    res['A_within_band'] = A
    res['E_spread'] = E

    # B: equal n = 10
    B = {}
    for b in BANDS:
        kts = []
        for q in qids:
            a = np.array(by_q[q][b])
            if len(a) <= 10:
                kts.append(kendalltau(a[:, 0], a[:, 1])[0])
            else:
                vals = [kendalltau(*a[rng.choice(len(a), 10, replace=False)][:, :2].T)[0] for _ in range(20)]
                kts.append(np.nanmean(vals))
        B[b] = boot_ci(kts)
    res['B_equal_n10_kendall'] = B

    # C: concordance vs |dot gap|, per band, shared bins
    gaps, conc = {}, {}
    for b in BANDS:
        g_all, c_all = [], []
        for q in qids:
            a = np.array(by_q[q][b])
            g, c = pair_concordance(a[:, 0], a[:, 1])
            g_all.append(g); c_all.append(c)
        gaps[b], conc[b] = np.concatenate(g_all), np.concatenate(c_all)
    edges = np.quantile(np.concatenate([gaps[b] for b in BANDS[:3]]), np.linspace(0, 1, 9))
    edges[-1] = max(edges[-1], max(gaps[b].max() for b in BANDS)) + 1e-9
    C = {'edges': edges.tolist()}
    for b in BANDS:
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (gaps[b] >= lo) & (gaps[b] < hi)
            rows.append((float(conc[b][m].mean()) if m.sum() >= 30 else None, int(m.sum())))
        C[b] = rows
    res['C_concordance_by_gap'] = C

    # D: pooled
    D = {}
    for label, use in [('all_4_bands', BANDS), ('top1000_only', BANDS[:3])]:
        sp = []
        for q in qids:
            a = np.concatenate([np.array(by_q[q][b]) for b in use])
            sp.append(spearmanr(a[:, 0], a[:, 1])[0])
        D[label] = boot_ci(sp)
    res['D_pooled_spearman'] = D
    return res


def report(res):
    out = [f"## {res['dataset']}  ({res['n_queries']} queries, {res['n_nonfinite_dropped']} non-finite rerank rows dropped)", '',
           '| band | n/query | Spearman ρ [95% CI] | Kendall τ [95% CI] | Kendall τ, n=10 | dot std | rerank std | rerank mean |',
           '|---|---|---|---|---|---|---|---|']
    for b in BANDS:
        a, e = res['A_within_band'][b], res['E_spread'][b]
        out.append(f"| {b} | {a['n_per_query']} | {fmt(a['spearman'])} | {fmt(a['kendall'])} | "
                   f"{fmt(res['B_equal_n10_kendall'][b])} | {e['dot_std_within_q']:.4f} | "
                   f"{e['rerank_std_within_q']:.2f} | {e['rerank_mean']:.2f} |")
    C = res['C_concordance_by_gap']
    out += ['', 'Pairwise concordance P[dot and RankLLaMA order a pair the same way], by |Δdot| bin (n pairs):', '',
            '| |Δdot| bin | ' + ' | '.join(BANDS) + ' |', '|---|' + '---|' * len(BANDS)]
    for k, (lo, hi) in enumerate(zip(C['edges'][:-1], C['edges'][1:])):
        cells = []
        for b in BANDS:
            v, n = C[b][k]
            cells.append(f'{v:.3f} ({n})' if v is not None else f'– ({n})')
        out.append(f'| {lo:.4f}–{hi:.4f} | ' + ' | '.join(cells) + ' |')
    D = res['D_pooled_spearman']
    out += ['', f"Pooled per-query Spearman over all 140 docs: {fmt(D['all_4_bands'])}; "
                f"over the 130 top-1000 docs: {fmt(D['top1000_only'])}", '']
    return '\n'.join(out)


def compare_scorers(path, name):
    """dot vs MA-DPR graph distances (negated), per band and pooled: Kendall tau-b with RankLLaMA;
    paired per-query difference (graph - dot) with bootstrap CI."""
    by_q = defaultdict(lambda: defaultdict(list))
    for l in open(path):
        r = json.loads(l)
        if not math.isfinite(r['rerank']):
            continue
        by_q[r['qid']][r['band']].append((r['dot'], -r['g_DC'], -r['g_UC'], r['rerank']))
    qids = sorted(by_q)
    scorers = ['dot', '-graph_DC', '-graph_UC']
    groups = [(b, [b]) for b in BANDS] + [('b2+b3 (11-1000)', BANDS[1:3]), ('pooled 140', BANDS)]
    res = {}
    for g, bands in groups:
        kt = {s: [] for s in scorers}
        reach = []
        for q in qids:
            a = np.concatenate([np.array(by_q[q][b]) for b in bands])
            fin = np.isfinite(a[:, 1])
            reach.append(fin.mean())
            for k, s in enumerate(scorers):
                x = a[fin]
                kt[s].append(kendalltau(x[:, k], x[:, 3])[0] if fin.sum() > 2 else np.nan)
        res[g] = {s: boot_ci(kt[s]) for s in scorers}
        for s in scorers[1:]:
            res[g][f'{s} - dot'] = boot_ci(np.array(kt[s]) - np.array(kt['dot']))
        res[g]['reachable'] = float(np.mean(reach))
    out = [f"## {name}: dot vs MA-DPR graph distance (Kendall τ-b with RankLLaMA, per query)", '',
           '| docs | dot | −graph DC | −graph UC | DC − dot | UC − dot | reachable |', '|---|---|---|---|---|---|---|']
    for g, _ in groups:
        x = res[g]
        out.append(f"| {g} | {fmt(x['dot'])} | {fmt(x['-graph_DC'])} | {fmt(x['-graph_UC'])} | "
                   f"{fmt(x['-graph_DC - dot'])} | {fmt(x['-graph_UC - dot'])} | {x['reachable']:.3f} |")
    return res, '\n'.join(out) + '\n'


if __name__ == '__main__' and __import__('sys').argv[1] == 'graph':
    import sys
    allres, md = {}, []
    for spec in sys.argv[3:]:
        name, path = spec.split('=', 1)
        r, m = compare_scorers(path, name)
        allres[name] = r
        md.append(m)
    json.dump(allres, open(sys.argv[2] + '.json', 'w'), indent=1, default=float)
    open(sys.argv[2] + '.md', 'w').write('\n'.join(md))
    print('\n'.join(md))
    raise SystemExit

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True, help='name=path/to/pairs_scored.jsonl')
    ap.add_argument('--out_json', required=True)
    ap.add_argument('--out_md', required=True)
    args = ap.parse_args()
    allres, md = [], []
    for spec in args.inputs:
        name, path = spec.split('=', 1)
        r = analyze(path, name)
        allres.append(r)
        md.append(report(r))
    json.dump(allres, open(args.out_json, 'w'), indent=1, default=float)
    open(args.out_md, 'w').write('\n'.join(md))
    print('\n'.join(md))
