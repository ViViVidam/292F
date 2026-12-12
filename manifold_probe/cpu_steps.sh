#!/bin/bash
# CPU-only steps for scidocs while the shared GPU is busy
set -euo pipefail
S=/home/ir-lab/Documents/Repllama/manifold_probe
P=/home/ir-lab/miniconda3/envs/repllama/bin/python
cd /mnt/storage/wentai/manifold_probe
export OMP_NUM_THREADS=48 TOKENIZERS_PARALLELISM=false
# CPU fp32 path must also reproduce stored msmarco query embeddings
$P $S/encode_repllama.py --input check/msmarco_q64.jsonl --kind query --out check/q64_cpu.pkl --device cpu --batch_size 16
$P $S/checks.py encoder check/q64_cpu.pkl check/d64.pkl
$P $S/encode_repllama.py --input scidocs/queries.jsonl --kind query --out scidocs/queries_emb.pkl --device cpu --batch_size 16
$P $S/retrieve.py --query_emb scidocs/queries_emb.pkl --corpus_glob scidocs/corpus_emb.pkl --out scidocs/retrieval.pkl --n_queries -1
$P $S/checks.py full scidocs scidocs/retrieval.pkl
$P $S/sample_pairs.py --dataset scidocs --retrieval scidocs/retrieval.pkl --out scidocs/pairs.jsonl --val_out scidocs/val.jsonl --max_queries 500
$P $S/graph_probe.py --corpus scidocs/corpus_emb.pkl --retrieval scidocs/retrieval.pkl --pairs scidocs/pairs.jsonl --out scidocs/graph.jsonl --procs 16
echo CPU STEPS DONE
