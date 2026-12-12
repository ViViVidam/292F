#!/bin/bash
#SBATCH --job-name="pretrain downscaler on repllama-8b embeddings"
#SBATCH --output="./output/downscale-emb-%j.out"
#SBATCH --error="./output/downscale-emb-%j.err"
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --no-requeue
#SBATCH --gpus=1
#SBATCH --mem=192G
#SBATCH -t 2:00:00

#module purge
module load cuda
#module load cuda/12.6.3


conda activate repllama

# set WORK to your storage root before running
WORK=${WORK:?set WORK}

nvidia-smi

export TRITON_CACHE_DIR=${WORK}/cache
EMB_DIR=${WORK}/index/repllama/msmarco/repllama-8b
DATA_DIR=${EMB_DIR}/downscale_train

# one time: the collection of every query / passage (pos and neg) id in Tevatron/msmarco-passage, as fp16
if [ ! -f ${DATA_DIR}/ids.pkl ]; then
python build_emb_dataset.py \
  --query_emb ${EMB_DIR}/queries_train_emb.pkl \
  --corpus_emb "${EMB_DIR}/corpus_emb.*.pkl" \
  --num_corpus_shards 20 \
  --output_dir ${DATA_DIR} \
  --dataset_name Tevatron/msmarco-passage \
  --num_proc 8 \
  --cache_dir /tmp/cache
fi

# training examples come from Tevatron/msmarco-passage through data.TrainDataset, embeddings from the collection
python train_downscale_emb.py \
  --data_dir ${DATA_DIR} \
  --output_dir ${WORK}/checkpoint/repllama-downscale-emb-8b/ \
  --dataset_name Tevatron/msmarco-passage \
  --num_proc 8 \
  --cache_dir /tmp/cache \
  --train_group_size 16 \
  --num_train_epochs 100 \
  --out_dim 768 \
  --per_device_train_batch_size 32 \
  --learning_rate 1e-3 \
  --warmup_steps 100 \
  --logging_steps 100 \
  --save_steps 0 \
  --save_epochs 5 \
  --dataloader_num_workers 8 \
  --emb_on_gpu \
  --wandb_project repllama-downscale \
  --run_name downscale-emb-8b-768-100ep
