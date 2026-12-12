"""
From retrieval.pkl build the (query, doc) pairs to rerank, per query:
  band1: ranks 1-10   (all 10)
  band2: ranks 11-100 (random 20)
  band3: ranks 101-1000 (random 100)
  band4: random corpus docs outside the query's top-1000 (10)
plus (optional) a validation file: full top-100 of the first --n_val queries, to check the reranker (MRR/nDCG).
Writes pairs.jsonl: {qid, docid, band, rank (dense rank, -1 for band4), dot, query, title, text}
"""
import argparse
import gzip
import json
import pickle

import numpy as np

MSMARCO_CORPUS = ('/home/ir-lab/.cache/huggingface/hub/datasets--Tevatron--msmarco-passage-corpus/snapshots/'
                  '21a2e1a8c6e7b1747c92f82cd2259a97077dc48d/corpus.jsonl.gz')
MSMARCO_QUERIES = '/mnt/storage/wentai/msmarco_data/queries.small.dev.tsv'
SCIDOCS = '/mnt/storage/wentai/manifold_probe/scidocs/'

BANDS = [('b1_1-10', 0, 10, 10), ('b2_11-100', 10, 100, 20), ('b3_101-1000', 100, 1000, 100)]
N_RAND = 10


def load_texts(dataset, need_docs):
    if dataset == 'msmarco':
        queries = dict(l.rstrip('\n').split('\t', 1) for l in open(MSMARCO_QUERIES))
        docs = {}
        with gzip.open(MSMARCO_CORPUS, 'rt') as f:
            for l in f:
                d = json.loads(l)
                if d['docid'] in need_docs:
                    docs[d['docid']] = (d['title'], d['text'])
    else:
        queries = {json.loads(l)['id']: json.loads(l)['text'] for l in open(SCIDOCS + 'queries.jsonl')}
        docs = {}
        for l in open(SCIDOCS + 'corpus.jsonl'):
            d = json.loads(l)
            if d['id'] in need_docs:
                docs[d['id']] = (d['title'], d['text'])
    return queries, docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['msmarco', 'scidocs'], required=True)
    ap.add_argument('--retrieval', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--val_out', default=None)
    ap.add_argument('--n_val', type=int, default=50)
    ap.add_argument('--max_queries', type=int, default=-1, help='random subset of queries; -1 = all')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exclude_pairs', default=None, help='pairs.jsonl whose queries must not be drawn again')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    R = pickle.load(open(args.retrieval, 'rb'))

    qsel = np.arange(len(R['qids']))
    if args.exclude_pairs:
        ex = {json.loads(l)['qid'] for l in open(args.exclude_pairs)}
        qsel = np.array([i for i in qsel if R['qids'][i] not in ex])
        print(f'excluding {len(ex)} already used queries, {len(qsel)} left', flush=True)
    if 0 < args.max_queries < len(qsel):
        qsel = np.sort(rng.choice(qsel, args.max_queries, replace=False))
    rows, val_rows = [], []
    for pos, qi in enumerate(qsel):
        qid = R['qids'][qi]
        top_ids, top_s = R['top_ids'][qi], R['top_scores'][qi]
        assert np.all(np.diff(top_s) <= 1e-6), 'top list must be sorted'
        for name, lo, hi, n in BANDS:
            ranks = np.arange(lo, hi) if n == hi - lo else np.sort(rng.choice(np.arange(lo, hi), n, replace=False))
            for r in ranks:
                rows.append(dict(qid=qid, docid=top_ids[r], band=name, rank=int(r) + 1, dot=float(top_s[r])))
        top_set = set(top_ids)
        seen, k = set(), 0
        for d, s in zip(R['rand_ids'][qi], R['rand_scores'][qi]):
            if d in top_set or d in seen:
                continue
            seen.add(d)
            rows.append(dict(qid=qid, docid=d, band='b4_random', rank=-1, dot=float(s)))
            k += 1
            if k == N_RAND:
                break
        assert k == N_RAND
        if args.val_out and pos < args.n_val:
            for r in range(100):
                val_rows.append(dict(qid=qid, docid=top_ids[r], band='val', rank=r + 1, dot=float(top_s[r])))

    need = {r['docid'] for r in rows} | {r['docid'] for r in val_rows}
    queries, docs = load_texts(args.dataset, need)
    assert len(docs) == len(need), (len(docs), len(need))
    for out, rr in [(args.out, rows), (args.val_out, val_rows)]:
        if not out:
            continue
        with open(out, 'w') as f:
            for r in rr:
                t, x = docs[r['docid']]
                f.write(json.dumps(dict(r, query=queries[r['qid']], title=t, text=x)) + '\n')
        print('wrote', len(rr), 'pairs to', out)


if __name__ == '__main__':
    main()
