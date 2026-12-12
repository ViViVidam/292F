#!/bin/bash
# after run_rerank_more.sh (pid $1): fix non-finite RankLLaMA scores, assemble 800 queries/dataset, analyze
set -euo pipefail
S=/home/ir-lab/Documents/Repllama/manifold_probe
P=/home/ir-lab/miniconda3/envs/repllama/bin/python
G=$S/wait_gpu.sh
cd /mnt/storage/wentai/manifold_probe
while kill -0 $1 2>/dev/null; do sleep 30; done
grep -q "RERANK MORE DONE" rerank_more.log
$G 16500 $P $S/fix_nan.py \
  --pairs   msmarco/val.jsonl msmarco/pairs200.jsonl msmarco/rest300.jsonl msmarco/new300.jsonl \
            scidocs/val20.jsonl scidocs/pairs200.jsonl scidocs/rest300.jsonl scidocs/new300.jsonl \
  --scored  msmarco/val_scored.jsonl msmarco/pairs200_scored.jsonl msmarco/rest300_scored.jsonl msmarco/new300_scored.jsonl \
            scidocs/val_scored.jsonl scidocs/pairs200_scored.jsonl scidocs/rest300_scored.jsonl scidocs/new300_scored.jsonl
$P $S/checks.py reranker msmarco msmarco/val_scored.jsonl 0.02
$P $S/checks.py reranker scidocs scidocs/val_scored.jsonl -0.05 || echo "scidocs: RankLLaMA below dense on val (see above)"
for ds in msmarco scidocs; do
  cat $ds/pairs200_scored.jsonl $ds/rest300_scored.jsonl $ds/new300_scored.jsonl > $ds/all800_scored.jsonl
  cat $ds/graph.jsonl $ds/graph_new300.jsonl > $ds/graph800.jsonl
  $P $S/merge_graph.py $ds/all800_scored.jsonl $ds/graph800.jsonl $ds/all800_full.jsonl
done
mkdir -p results
$P $S/analyze.py --inputs msmarco=msmarco/all800_full.jsonl scidocs=scidocs/all800_full.jsonl --out_json results/bands800.json --out_md results/bands800.md
$P $S/analyze.py graph results/graph800 msmarco=msmarco/all800_full.jsonl scidocs=scidocs/all800_full.jsonl
echo "=== FINISH800 DONE"
