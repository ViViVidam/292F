#!/bin/bash
# GPU: RankLLaMA for the remaining 600 queries per dataset (300 already sampled + 300 new); via wait_gpu.sh
set -euo pipefail
S=/home/ir-lab/Documents/Repllama/manifold_probe
P=/home/ir-lab/miniconda3/envs/repllama/bin/python
G=$S/wait_gpu.sh
cd /mnt/storage/wentai/manifold_probe
export OMP_NUM_THREADS=32 TOKENIZERS_PARALLELISM=false
while pgrep -f "run_rerank200.sh" >/dev/null; do sleep 30; done
for ds in msmarco scidocs; do
  bs=16; [ $ds = scidocs ] && bs=8
  [ -f $ds/rest300_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs $ds/rest300.jsonl --out $ds/rest300_scored.jsonl --batch_size $bs
done
for ds in msmarco scidocs; do
  bs=16; [ $ds = scidocs ] && bs=8
  while [ ! -f $ds/new300.jsonl ] || pgrep -f "sample_pairs.py --dataset $ds" >/dev/null; do sleep 60; done
  [ -f $ds/new300_scored.jsonl ] || $G 16500 $P $S/rerank.py --pairs $ds/new300.jsonl --out $ds/new300_scored.jsonl --batch_size $bs
done
echo "=== RERANK MORE DONE"
