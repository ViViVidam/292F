"""
Exact (flat inner-product) FAISS top-1000 for a random sample of queries, plus dot scores of
random "unrelated" corpus docs (outside the query's top-1000).

msmarco: corpus is 20 contiguous shards of RepLLaMA-8B embeddings (fp32, 4096-d, l2-normalized).
scidocs: single corpus pickle built by encode_repllama.py.

output pickle (dict):
  qids, top_ids [nq,1000] (str), top_scores [nq,1000], rand_ids [nq,R], rand_scores [nq,R], n_corpus
"""
import argparse
import glob
import pickle

import faiss
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--query_emb', required=True)
    ap.add_argument('--corpus_glob', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_queries', type=int, default=500, help='-1 = all')
    ap.add_argument('--depth', type=int, default=1000)
    ap.add_argument('--n_rand_candidates', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exclude', default=None, help='retrieval.pkl whose qids must not be drawn again')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    q_emb, q_ids = pickle.load(open(args.query_emb, 'rb'))
    if args.exclude:
        ex = set(pickle.load(open(args.exclude, 'rb'))['qids'])
        keep = [i for i, q in enumerate(q_ids) if q not in ex]
        print(f'excluding {len(q_ids) - len(keep)} already used queries', flush=True)
        q_emb, q_ids = q_emb[keep], [q_ids[i] for i in keep]
    if args.n_queries > 0 and args.n_queries < len(q_ids):
        sel = np.sort(rng.choice(len(q_ids), args.n_queries, replace=False))
        q_emb, q_ids = q_emb[sel], [q_ids[i] for i in sel]
    q_emb = np.ascontiguousarray(q_emb, dtype=np.float32)
    nq = len(q_ids)

    shards = sorted(glob.glob(args.corpus_glob))
    best_s = np.full((nq, args.depth), -np.inf, dtype=np.float32)
    best_i = np.full((nq, args.depth), -1, dtype=np.int64)
    all_ids = []
    shard_embs_offsets = []
    offset = 0
    for si, path in enumerate(shards):
        emb, ids = pickle.load(open(path, 'rb'))
        emb = np.ascontiguousarray(emb, dtype=np.float32)
        D, I = faiss.knn(q_emb, emb, min(args.depth, len(ids)), metric=faiss.METRIC_INNER_PRODUCT)
        cat_s = np.concatenate([best_s, D], 1)
        cat_i = np.concatenate([best_i, I + offset], 1)
        keep = np.argsort(-cat_s, axis=1, kind='stable')[:, :args.depth]
        best_s = np.take_along_axis(cat_s, keep, 1)
        best_i = np.take_along_axis(cat_i, keep, 1)
        all_ids.extend(ids)
        shard_embs_offsets.append((path, offset, len(ids)))
        offset += len(ids)
        print(f'shard {si} {path} n={len(ids)} done', flush=True)
        del emb

    n_corpus = offset
    # random unrelated docs: draw global indices, drop the query's own top-depth, keep scores
    rand_idx = rng.integers(0, n_corpus, size=(nq, args.n_rand_candidates))
    need = {}
    for qi in range(nq):
        for g in rand_idx[qi]:
            need.setdefault(int(g), []).append(qi)
    rand_score = np.zeros((nq, args.n_rand_candidates), dtype=np.float32)
    for path, off, n in shard_embs_offsets:
        gs = [g for g in need if off <= g < off + n]
        if not gs:
            continue
        emb = pickle.load(open(path, 'rb'))[0]
        for g in gs:
            v = emb[g - off].astype(np.float32)
            for qi in need[g]:
                for j in np.where(rand_idx[qi] == g)[0]:
                    rand_score[qi, j] = q_emb[qi] @ v
        del emb
    all_ids = np.array(all_ids, dtype=object)
    out = dict(qids=q_ids, top_ids=all_ids[best_i], top_scores=best_s,
               rand_ids=all_ids[rand_idx], rand_scores=rand_score, rand_gidx=rand_idx,
               top_gidx=best_i, n_corpus=n_corpus)
    pickle.dump(out, open(args.out, 'wb'))
    print('saved', args.out, best_s.shape)


if __name__ == '__main__':
    main()
