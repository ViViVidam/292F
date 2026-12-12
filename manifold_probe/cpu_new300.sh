#!/bin/bash
# CPU: 300 additional queries per dataset (disjoint from the first 500), pairs + MA-DPR graph distances
set -euo pipefail
S=/home/ir-lab/Documents/Repllama/manifold_probe
P=/home/ir-lab/miniconda3/envs/repllama/bin/python
cd /mnt/storage/wentai/manifold_probe
export OMP_NUM_THREADS=48 TOKENIZERS_PARALLELISM=false
# scidocs: retrieval already covers all 1000 queries
$P $S/sample_pairs.py --dataset scidocs --retrieval scidocs/retrieval.pkl --out scidocs/new300.jsonl --max_queries 300 --seed 1 --exclude_pairs scidocs/pairs.jsonl
$P $S/graph_probe.py --corpus scidocs/corpus_emb.pkl --retrieval scidocs/retrieval.pkl --pairs scidocs/new300.jsonl --out scidocs/graph_new300.jsonl --procs 16
# msmarco: 300 new dev queries
$P $S/retrieve.py --query_emb /mnt/storage/wentai/repllama-8B/index/queries_emb.pkl --corpus_glob '/mnt/storage/wentai/repllama-8B/index/corpus_emb.*.pkl' --out msmarco/retrieval_new300.pkl --n_queries 300 --seed 1 --exclude msmarco/retrieval.pkl
$P $S/checks.py full msmarco msmarco/retrieval_new300.pkl
$P $S/sample_pairs.py --dataset msmarco --retrieval msmarco/retrieval_new300.pkl --out msmarco/new300.jsonl --seed 1
$P $S/graph_probe.py --knn_npz msmarco/knn8_hnsw.npz --retrieval msmarco/retrieval_new300.pkl --pairs msmarco/new300.jsonl --out msmarco/graph_new300.jsonl --procs 16
echo CPU NEW300 DONE
