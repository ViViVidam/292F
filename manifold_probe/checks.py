"""Sanity checks; each exits non-zero when the check fails so the pipeline stops."""
import json
import pickle
import sys
from collections import defaultdict

import numpy as np


def encoder(qpkl, dpkl):
    q, qi = pickle.load(open(qpkl, 'rb'))
    Q, QI = pickle.load(open('/mnt/storage/wentai/repllama-8B/index/queries_emb.pkl', 'rb'))
    assert qi == QI[:len(qi)]
    cq = (q * Q[:len(qi)]).sum(1)
    d, di = pickle.load(open(dpkl, 'rb'))
    D, DI = pickle.load(open('/mnt/storage/wentai/repllama-8B/index/corpus_emb.00.pkl', 'rb'))
    assert di == DI[:len(di)]
    cd = (d * D[:len(di)]).sum(1)
    diff = np.abs(q @ d.T - Q[:len(qi)] @ D[:len(di)].T).max()
    print(f'[encoder] cos(query, stored) min {cq.min():.5f} mean {cq.mean():.5f}; '
          f'cos(doc, stored) min {cd.min():.5f} mean {cd.mean():.5f}; max |dot diff| {diff:.5f}')
    sys.exit(0 if min(cq.min(), cd.min()) > 0.995 else 1)


def load_qrels(dataset):
    qrels = defaultdict(dict)
    if dataset == 'msmarco':
        for q, dd in json.load(open('/mnt/storage/wentai/msmarco_data/dev_qrel.json')).items():
            qrels[q] = {d: int(v) for d, v in dd.items()}
    else:
        for i, l in enumerate(open('/mnt/storage/wentai/beir_data/beir_datasets/scidocs/scidocs/qrels/test.tsv')):
            if i == 0:
                continue
            q, d, s = l.rstrip('\n').split('\t')
            qrels[q][d] = int(s)
    return qrels


def metrics(ranked, rel):
    mrr = next((1 / (i + 1) for i, d in enumerate(ranked[:10]) if rel.get(d, 0) > 0), 0.0)
    dcg = sum((2 ** rel.get(d, 0) - 1) / np.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ideal))
    return mrr, (dcg / idcg if idcg > 0 else 0.0)


def full_retrieval(dataset, retrieval_pkl):
    """dense metrics over all queries of a retrieval.pkl (scidocs: validates the new embeddings)"""
    R = pickle.load(open(retrieval_pkl, 'rb'))
    qrels = load_qrels(dataset)
    m = np.array([metrics(list(R['top_ids'][i]), qrels[q]) for i, q in enumerate(R['qids']) if q in qrels])
    rec100 = np.mean([len(set(R['top_ids'][i][:100]) & {d for d, v in qrels[q].items() if v > 0}) /
                      max(1, sum(v > 0 for v in qrels[q].values())) for i, q in enumerate(R['qids']) if q in qrels])
    print(f'[{dataset} dense] n={len(m)} MRR@10 {m[:, 0].mean():.4f} nDCG@10 {m[:, 1].mean():.4f} R@100 {rec100:.4f}')


def reranker(dataset, scored_jsonl, min_gain):
    rows = [json.loads(l) for l in open(scored_jsonl)]
    qrels = load_qrels(dataset)
    by_q = defaultdict(list)
    for r in rows:
        by_q[r['qid']].append(r)
    dense, rr = [], []
    for q, lst in by_q.items():
        dense.append(metrics([r['docid'] for r in sorted(lst, key=lambda r: r['rank'])], qrels[q]))
        rr.append(metrics([r['docid'] for r in sorted(lst, key=lambda r: -r['rerank'])], qrels[q]))
    dense, rr = np.array(dense), np.array(rr)
    print(f'[{dataset} rerank top-100, {len(by_q)} q] dense MRR@10 {dense[:, 0].mean():.4f} nDCG@10 {dense[:, 1].mean():.4f}'
          f' | RankLLaMA MRR@10 {rr[:, 0].mean():.4f} nDCG@10 {rr[:, 1].mean():.4f}')
    # reranker must not be broken: on msmarco it should clearly beat the dense ranking
    sys.exit(0 if rr[:, 1].mean() - dense[:, 1].mean() > min_gain else 1)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'encoder':
        encoder(sys.argv[2], sys.argv[3])
    elif cmd == 'full':
        full_retrieval(sys.argv[2], sys.argv[3])
    elif cmd == 'reranker':
        reranker(sys.argv[2], sys.argv[3], float(sys.argv[4]))


def compare_run(retrieval_pkl, run_txt):
    """faiss top-1000 vs the existing RepLLaMA-8B msmarco run file"""
    R = pickle.load(open(retrieval_pkl, 'rb'))
    want = set(R['qids'])
    run = defaultdict(list)
    for l in open(run_txt):
        q, d, s = l.split()
        if q in want:
            run[q].append((d, float(s)))
    ov, dmax = [], 0.0
    for i, q in enumerate(R['qids']):
        old = dict(run[q])
        ov.append(len(set(R['top_ids'][i]) & set(old)) / len(R['top_ids'][i]))
        common = [j for j, d in enumerate(R['top_ids'][i]) if d in old]
        dmax = max(dmax, max(abs(R['top_scores'][i][j] - old[R['top_ids'][i][j]]) for j in common))
    print(f'[compare_run] top-1000 overlap with existing run: mean {np.mean(ov):.4f} min {np.min(ov):.4f}; '
          f'max |score diff| {dmax:.2e}')
    sys.exit(0 if np.mean(ov) > 0.99 else 1)


if __name__ == '__main__' and sys.argv[1] == 'compare_run':
    compare_run(sys.argv[2], sys.argv[3])
