"""
Approximate K-NN graph over the full MS MARCO corpus (8.8M x 4096) with faiss HNSW (fp16 storage).
Embeddings are l2-normalized, so L2 order == inner-product order; stored D is the inner product.
Also measures recall@K against exact search for a random sample of docs.
out npz: I int32 [N, K+1] (includes self in general), D float32 [N, K+1] (inner product), recall info
"""
import argparse
import glob
import pickle
import time

import faiss
import numpy as np


def shards(spec):
    off = 0
    for p in sorted(glob.glob(spec)):
        e, ids = pickle.load(open(p, 'rb'))
        assert ids[0] == str(off) and ids[-1] == str(off + len(ids) - 1), 'expected contiguous numeric docids'
        yield off, np.ascontiguousarray(e, dtype=np.float32)
        off += len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus_glob', default='/mnt/storage/wentai/repllama-8B/index/corpus_emb.*.pkl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--M', type=int, default=32)
    ap.add_argument('--ef_construction', type=int, default=80)
    ap.add_argument('--ef_search', type=int, default=128)
    ap.add_argument('--n_check', type=int, default=2000)
    ap.add_argument('--threads', type=int, default=48)
    args = ap.parse_args()
    faiss.omp_set_num_threads(args.threads)
    k1 = args.K + 1

    index = None
    t = time.time()
    sizes = []
    for off, e in shards(args.corpus_glob):
        if index is None:
            index = faiss.IndexHNSWSQ(e.shape[1], faiss.ScalarQuantizer.QT_fp16, args.M)
            index.hnsw.efConstruction = args.ef_construction
            index.train(e[:100000])
        for s in range(0, len(e), 100000):
            index.add(e[s:s + 100000])
        sizes.append(len(e))
        print(f'added up to {index.ntotal} ({time.time() - t:.0f}s)', flush=True)
    N = index.ntotal
    rng = np.random.default_rng(0)
    check = np.sort(rng.choice(N, args.n_check, replace=False))

    index.hnsw.efSearch = args.ef_search
    I = np.zeros((N, k1), dtype=np.int32)
    D = np.zeros((N, k1), dtype=np.float32)
    check_vecs = []
    for off, e in shards(args.corpus_glob):
        for s in range(0, len(e), 100000):
            d2, ii = index.search(e[s:s + 100000], k1)
            I[off + s:off + s + len(ii)] = ii
            D[off + s:off + s + len(ii)] = 1 - d2 / 2
        m = (check >= off) & (check < off + len(e))
        check_vecs.append(e[check[m] - off])
        print(f'searched up to {off + len(e)} ({time.time() - t:.0f}s)', flush=True)
    check_vecs = np.concatenate(check_vecs)

    # exact neighbours of the check docs (second pass, exact inner product)
    bs = np.full((len(check), k1), -np.inf, dtype=np.float32)
    bi = np.full((len(check), k1), -1, dtype=np.int64)
    for off, e in shards(args.corpus_glob):
        d, i = faiss.knn(check_vecs, e, k1, metric=faiss.METRIC_INNER_PRODUCT)
        cs, ci = np.concatenate([bs, d], 1), np.concatenate([bi, i + off], 1)
        o = np.argsort(-cs, 1)[:, :k1]
        bs, bi = np.take_along_axis(cs, o, 1), np.take_along_axis(ci, o, 1)

    def drop_self(rows, idx):
        return [[j for j in r if j != q][:args.K] for r, q in zip(rows, idx)]
    approx, exact = drop_self(I[check], check), drop_self(bi, check)
    recall = np.mean([len(set(a) & set(b)) / args.K for a, b in zip(approx, exact)])
    self_found = np.mean([q in set(r) for r, q in zip(I[check], check)])
    print(f'recall@{args.K} vs exact on {len(check)} docs: {recall:.4f}; self in list: {self_found:.4f}', flush=True)
    np.savez(args.out, I=I, D=D, recall=recall, check=check, exact=bi)
    print('saved', args.out, f'({time.time() - t:.0f}s)')


if __name__ == '__main__':
    main()
