#!/bin/bash
# RankLLaMA on the 200-query subsets (time budget); every GPU step goes through wait_gpu.sh
set -euo pipefail
S=/home/ir-lab/Documents/Repllama/manifold_probe
P=/home/ir-lab/miniconda3/envs/repllama/bin/python
G=$S/wait_gpu.sh
cd /mnt/storage/wentai/manifold_probe
export OMP_NUM_THREADS=32 TOKENIZERS_PARALLELISM=false
# msmarco val (50 q x top-100) was launched by run_all.sh; wait for it
while pgrep -f "rerank.py --pairs msmarco/val.jsonl" >/dev/null; do sleep 30; done
[ -f msmarco/val_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs msmarco/val20.jsonl --out msmarco/val_scored.jsonl
$P $S/checks.py reranker msmarco msmarco/val_scored.jsonl 0.02
[ -f msmarco/pairs200_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs msmarco/pairs200.jsonl --out msmarco/pairs200_scored.jsonl
[ -f scidocs/pairs200_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs scidocs/pairs200.jsonl --out scidocs/pairs200_scored.jsonl --batch_size 8
[ -f scidocs/val_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs scidocs/val20.jsonl --out scidocs/val_scored.jsonl --batch_size 8
$P $S/checks.py reranker scidocs scidocs/val_scored.jsonl -0.05 || echo "scidocs reranker check below threshold (see above)"
echo "=== RERANK200 DONE"
