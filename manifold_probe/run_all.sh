#!/bin/bash
# full pipeline; every GPU step goes through wait_gpu.sh (shared GPU)
set -euo pipefail
S=/home/ir-lab/Documents/Repllama/manifold_probe
P=/home/ir-lab/miniconda3/envs/repllama/bin/python
G=$S/wait_gpu.sh
W=/mnt/storage/wentai/manifold_probe
cd $W
export OMP_NUM_THREADS=32 TOKENIZERS_PARALLELISM=false

echo "=== 1. encoder check vs stored msmarco embeddings"
[ -f check/q64.pkl ] || $G 18000 $P $S/encode_repllama.py --input check/msmarco_q64.jsonl --kind query --out check/q64.pkl
[ -f check/d64.pkl ] || $G 18000 $P $S/encode_repllama.py --input check/msmarco_d64.jsonl --kind passage --out check/d64.pkl
$P $S/checks.py encoder check/q64.pkl check/d64.pkl

echo "=== 2. scidocs embeddings"
[ -f scidocs/corpus_emb.pkl ] || $G 18000 $P $S/encode_repllama.py --input scidocs/corpus.jsonl --kind passage --out scidocs/corpus_emb.pkl --batch_size 8
[ -f scidocs/queries_emb.pkl ] || $G 18000 $P $S/encode_repllama.py --input scidocs/queries.jsonl --kind query --out scidocs/queries_emb.pkl --batch_size 8

echo "=== 3. faiss top-1000"
[ -f scidocs/retrieval.pkl ] || $P $S/retrieve.py --query_emb scidocs/queries_emb.pkl --corpus_glob scidocs/corpus_emb.pkl --out scidocs/retrieval.pkl --n_queries -1
$P $S/checks.py full scidocs scidocs/retrieval.pkl
while [ ! -f msmarco/retrieval.pkl ]; do sleep 30; done
$P $S/checks.py full msmarco msmarco/retrieval.pkl
$P $S/checks.py compare_run msmarco/retrieval.pkl /mnt/storage/wentai/repllama-8B/index/8b.msmarco.txt

echo "=== 4. sample pairs"
[ -f msmarco/pairs.jsonl ] || $P $S/sample_pairs.py --dataset msmarco --retrieval msmarco/retrieval.pkl --out msmarco/pairs.jsonl --val_out msmarco/val.jsonl
[ -f scidocs/pairs.jsonl ] || $P $S/sample_pairs.py --dataset scidocs --retrieval scidocs/retrieval.pkl --out scidocs/pairs.jsonl --val_out scidocs/val.jsonl --max_queries 500

echo "=== 5. RankLLaMA"
[ -f msmarco/val_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs msmarco/val.jsonl --out msmarco/val_scored.jsonl
$P $S/checks.py reranker msmarco msmarco/val_scored.jsonl 0.02
[ -f msmarco/pairs_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs msmarco/pairs.jsonl --out msmarco/pairs_scored.jsonl
[ -f scidocs/val_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs scidocs/val.jsonl --out scidocs/val_scored.jsonl
$P $S/checks.py reranker scidocs scidocs/val_scored.jsonl -0.05
[ -f scidocs/pairs_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs scidocs/pairs.jsonl --out scidocs/pairs_scored.jsonl
echo "=== ALL DONE"
