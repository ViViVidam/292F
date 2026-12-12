# 292F: Do RepLLaMA embeddings lie on a manifold?

Code for the 292F course project. It has two parts:

- `manifold_probe/`: tests whether RepLLaMA-8B embeddings lie on a manifold (below).
- `downscaler/`: trains a 768-d projection head on top of RepLLaMA to unfold the embeddings, with the warm-up and
  the finetuning code (see [Downscaler](#downscaler)).

## Manifold probe

The probe compares two distances between a query and a passage:

- **d1**: the dot product of their RepLLaMA-8B embeddings, which the dense retriever ranks by.
- **d2**: the RankLLaMA-7B reranker score, which reads the text and does not depend on the embeddings.

If the embeddings lie on a manifold, d1 and d2 should agree near the query and stop agreeing far from it.
For 800 queries each from MS MARCO (in-domain) and BEIR SciDocs (out-of-domain), passages are sampled at four
distance levels (Close: ranks 1–10, Medium: 20 from 11–100, Far: 100 from 101–1000, Outskirt: 10 outside the
top 1,000), and Kendall's τ between d1 and d2 is computed per query and level. The MA-DPR graph distance
(kNN graph, k = 8, shortest path with Euclidean costs or hop counts) is also compared as a replacement for d1.

### Layout

| Path | What it is |
|---|---|
| `manifold_probe/encode_repllama.py` | fp16 RepLLaMA-8B encoder for queries and passages |
| `manifold_probe/retrieve.py` | exact FAISS top-1000, plus random passages outside the top 1,000 |
| `manifold_probe/sample_pairs.py` | samples the (query, passage) pairs for the four levels |
| `manifold_probe/rerank.py`, `fix_nan.py` | RankLLaMA-7B scores for the pairs |
| `manifold_probe/msmarco_knn.py` | approximate kNN graph over MS MARCO with FAISS HNSW |
| `manifold_probe/graph_probe.py`, `merge_graph.py` | MA-DPR graph distances (DC and UC) |
| `manifold_probe/analyze.py` | Kendall's τ by level, with bootstrap CIs, and concordance by score gap |
| `manifold_probe/checks.py` | sanity checks run between steps |
| `manifold_probe/plot_figures.py`, `plot_report.py` | figures |
| `manifold_probe/*.sh` | the pipeline scripts as run (absolute paths are those of the original machine) |
| `results/` | final numbers for 800 queries per dataset (`bands800` from `analyze.py`, `graph800` with graph distances) |
| `figs/` | figures; `figs/report/` are the versions used in the report |

### Running

`manifold_probe/run_all.sh` runs the pipeline in order: encode, retrieve, sample pairs, rerank. Every GPU step
goes through `wait_gpu.sh`, which waits until enough GPU memory is free. Edit the paths at the top of the
scripts for your machine. Then run `graph_probe.py` and `merge_graph.py` for the graph distances,
`analyze.py` for the tables, and `plot_report.py <results_dir> <out_dir>` for the figures.

Models: RepLLaMA-8B is a LoRA adapter on `meta-llama/Meta-Llama-3-8B` trained in this project (set `CKPT` in
`encode_repllama.py` to your checkpoint). The reranker is `castorini/rankllama-v1-7b-lora-passage` on
`meta-llama/Llama-2-7b-hf`. Both follow Tevatron's input formats.

## Downscaler

The projection head (`downscaler.py`) is Linear(H → H), GELU, Linear(H → 768), followed by L2 normalization. It
sits on top of the RepLLaMA encoder and is shared by queries and passages. Training has three stages.

1. **Base RepLLaMA.** Train the full-size RepLLaMA (a LoRA adapter on Llama) with Tevatron's recipe:
   [Tevatron RepLLaMA example](https://github.com/texttron/tevatron/blob/main/examples/example_repllama.md).
   Then encode the MS MARCO training queries and the corpus with `encode.py`.
2. **Warm-up (distillation).** `train_downscale_emb.sh` first runs `build_emb_dataset.py`, which collects the
   cached embeddings of every query and passage in `Tevatron/msmarco-passage`. It then runs
   `train_downscale_emb.py`, which trains the head alone to match the in-batch score distribution of the full-size
   embeddings (KL divergence, temperature 0.01). `downscale_emb.py` applies the warmed-up head to stored
   embeddings, which gives the warm-up-only model. `pretrain_downscale.py` / `.sh` is the same distillation, but
   runs the frozen LLM online instead of reading cached embeddings.
3. **Finetuning.** `train_downscale.sh` runs `train_downscale.py`. It loads the warmed-up head with
   `--downscaler_path`, adds a new LoRA adapter to the LLM, and trains both with InfoNCE over one positive, 15 hard
   negatives (LION) and in-batch negatives, for one epoch.

The model classes are in `repllama.py` (`DualRepLLaMAScale`, `DualRepLLaMAScaleDistill`) and `wrapper.py`
(`LlamaScaler`). Data loading is in `data.py`; it reads the MS MARCO collection from `$MSMARCO_COLLECTION`.

### Setup

The code imports Tevatron and needs a few extra arguments in `tevatron/retriever/arguments.py`:

- in `ModelArguments`: `freeze_encoder`, `out_dim`, `downscaler_path`, `no_doc_lora`, `no_query_lora`;
- in `DataArguments`: `use_custom_load`, `load_method`.

`downscaler/tevatron_arguments.patch` shows the change. It was made against an older Tevatron copy, so on
current Tevatron it may need to be applied by hand. The shell scripts are SLURM jobs; set `WORK` to your storage
root and adjust the `#SBATCH` lines for your cluster.

The 1B autoencoding warm-up from the report is not in this repository.
