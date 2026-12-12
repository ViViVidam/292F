"""
MA-DPR style manifold distance (arXiv 2509.13562, Sec. 3):
  - nodes = corpus passages; edge {i,j} if j in kNN(i) or i in kNN(j) (union rule), K=8, Euclidean on
    l2-normalized embeddings (||a-b|| = sqrt(2-2 a.b))
  - edge cost: DC = Euclidean distance, UC = 1 (hop count)
  - query: temporary node with edges to its K nearest passages (cost: DC Euclidean / UC 1), outgoing only,
    so no shortest path can pass through another query
  - manifold distance = Dijkstra shortest path from the query node
kNN source: --corpus (exact faiss kNN, small corpora) or --knn_npz (precomputed, e.g. HNSW for MS MARCO;
            docids must then be str(row index)).
query neighbours: exact faiss kNN against --corpus, or the top-K of --retrieval (FAISS top-1000 run).
Adds g_DC / g_UC to every scored (query, doc) pair -> out jsonl (unreachable = inf)
"""
import argparse
import glob
import json
import multiprocessing as mp
import pickle

import faiss
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

_G = None


def load_corpus(spec):
    embs, ids = [], []
    for p in sorted(glob.glob(spec)):
        e, i = pickle.load(open(p, 'rb'))
        embs.append(np.ascontiguousarray(e, dtype=np.float32)); ids.extend(i)
    return np.concatenate(embs), ids


def to_dist(sim):
    return np.sqrt(np.clip(2 - 2 * np.asarray(sim, dtype=np.float64), 0, None))


def knn_edges(I, D, K):
    """drop self, keep K neighbours per row -> directed edge list (row, col, euclid)"""
    n = len(I)
    selfmask = I == np.arange(n)[:, None]
    #: for each row take the first K entries that are not self and not -1
    valid = (~selfmask) & (I >= 0)
    order = np.argsort(~valid, axis=1, kind='stable')[:, :K]
    Ik, Dk = np.take_along_axis(I, order, 1), np.take_along_axis(D, order, 1)
    ok = np.take_along_axis(valid, order, 1)
    r = np.repeat(np.arange(n), K).reshape(n, K)
    return r[ok], Ik[ok].astype(np.int64), to_dist(Dk[ok])


def _run(args):
    src, targets = args
    d = dijkstra(_G, directed=True, indices=src)
    return d[targets]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default=None)
    ap.add_argument('--knn_npz', default=None)
    ap.add_argument('--retrieval', default=None)
    ap.add_argument('--queries', default=None, help='query emb pkl (needed with --corpus)')
    ap.add_argument('--pairs', required=True, help='pairs_scored.jsonl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--procs', type=int, default=16)
    args = ap.parse_args()
    K = args.K
    rows_all = [json.loads(l) for l in open(args.pairs)]
    qids = sorted({r['qid'] for r in rows_all})

    if args.knn_npz:
        z = np.load(args.knn_npz)
        I, D = z['I'], z['D']
        n = len(I)
        pos = lambda d: int(d)
        print(f'loaded kNN {args.knn_npz}: N={n}, recall@K vs exact = {float(z["recall"]):.4f}', flush=True)
    else:
        emb, ids = load_corpus(args.corpus)
        n = len(ids)
        D, I = faiss.knn(emb, emb, K + 1, metric=faiss.METRIC_INNER_PRODUCT)
        pmap = {d: i for i, d in enumerate(ids)}
        pos = pmap.__getitem__

    if args.retrieval:
        R = pickle.load(open(args.retrieval, 'rb'))
        rq = {q: k for k, q in enumerate(R['qids'])}
        Iq = np.stack([R['top_gidx'][rq[q]][:K] for q in qids])
        Dq = np.stack([R['top_scores'][rq[q]][:K] for q in qids])
    else:
        qe, qi = pickle.load(open(args.queries, 'rb'))
        qmap = {q: k for k, q in enumerate(qi)}
        Q = np.ascontiguousarray(qe[[qmap[q] for q in qids]], dtype=np.float32)
        Dq, Iq = faiss.knn(Q, emb, K, metric=faiss.METRIC_INNER_PRODUCT)

    r, c, dist = knn_edges(I, D, K)
    del I, D
    und = np.unique(np.minimum(r, c) * n + np.maximum(r, c))
    print(f'nodes {n}, directed kNN edges {len(r)}, union-graph edges {len(und)}, mean degree {2 * len(und) / n:.2f}', flush=True)
    del und
    q_nodes = n + np.arange(len(qids))
    qr, qc, qd = np.repeat(q_nodes, K), Iq.reshape(-1).astype(np.int64), to_dist(Dq.reshape(-1))
    N = n + len(qids)
    src_r, src_c = np.concatenate([r, c, qr]), np.concatenate([c, r, qc])
    # duplicate edges (i in kNN(j) and j in kNN(i)) carry the same cost; average them after summation
    cnt = sp.csr_matrix((np.ones(len(src_r), dtype=np.float32), (src_r, src_c)), shape=(N, N))
    cnt.sum_duplicates()

    targets = {}
    for row in rows_all:
        targets.setdefault(row['qid'], []).append(pos(row['docid']))
    q_index = {q: k for k, q in enumerate(qids)}

    global _G
    res = {}
    for name in ['DC', 'UC']:
        w = np.concatenate([dist, dist, qd]) if name == 'DC' else np.ones(len(src_r))
        G = sp.csr_matrix((w, (src_r, src_c)), shape=(N, N))
        G.sum_duplicates()
        assert np.array_equal(G.indices, cnt.indices)
        G.data = G.data / cnt.data
        _G = G
        jobs = [(int(q_nodes[q_index[q]]), np.array(targets[q])) for q in qids]
        with mp.get_context('fork').Pool(args.procs) as pool:
            outs = pool.map(_run, jobs, chunksize=1)
        for q, o in zip(qids, outs):
            res[(q, name)] = dict(zip(targets[q], o))
        print(name, 'done', flush=True)

    reach = []
    with open(args.out, 'w') as f:
        for row in rows_all:
            j = pos(row['docid'])
            row['g_DC'] = float(res[(row['qid'], 'DC')][j])
            row['g_UC'] = float(res[(row['qid'], 'UC')][j])
            reach.append(np.isfinite(row['g_DC']))
            f.write(json.dumps(row) + '\n')
    print(f'saved {args.out}; reachable fraction {np.mean(reach):.4f}')


if __name__ == '__main__':
    main()
