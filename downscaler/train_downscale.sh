#!/bin/bash
#SBATCH --job-name="finetune repllama-8b + pretrained downscaler"
#SBATCH --output="./output/downscale-ft-%j.out"
#SBATCH --error="./output/downscale-ft-%j.err"
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --no-requeue
#SBATCH --gpus=4
#SBATCH --mem=96G
#SBATCH -t 24:00:00

#module purge
module load cuda
#module load cuda/12.6.3


conda activate repllama

# set WORK to your storage root before running
WORK=${WORK:?set WORK}

nvidia-smi

export TRITON_CACHE_DIR=${WORK}/cache

deepspeed --include localhost:0,1,2,3 train_downscale.py \
  --deepspeed ds_config.json \
  --output_dir ${WORK}/checkpoint/repllama-downscale-ft-8b/ \
  --model_name_or_path ${WORK}/checkpoint/repllama/llama-8b \
  --downscaler_path ${WORK}/checkpoint/repllama-downscale-emb-8b \
  --cache_dir ${WORK}/cache \
  --save_steps 500 \
  --dataset_name ${WORK}/datasets/msmarco/lion_hn/ \
  --bf16 \
  --out_dim 768 \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 8 \
  --train_group_size 16 \
  --learning_rate 1e-4 \
  --query_max_len 32 \
  --passage_max_len 196 \
  --num_train_epochs 1 \
  --logging_steps 10 \
  --warmup_steps 100 \
  --load_method lion
#--sep \
#  --no_query_lora \
#  --query_layers 6 \
#  --model_query_name_or_path meta-llama/Llama-3.2-1B
# nvcc error, flash attention error
# build flash-attn with --no-build-isolation