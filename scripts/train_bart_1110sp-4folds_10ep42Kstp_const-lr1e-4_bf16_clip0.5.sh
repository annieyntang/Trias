#!/bin/bash

#SBATCH --job-name=train_1110sp_4folds_bf16_lr1e-4_clip0.5
#SBATCH --nodes=8
#SBATCH --exclude=nid011254
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --time=20:00:00
#SBATCH --output=logs/%j_train_1110sp-4folds_20ep84Kstp_const-lr1e-4_bf16_clip0.5.out

set -euo pipefail

SECONDS=0

export TMPDIR=/lus/lfs1aip2/projects/u6fc/annieyntang/tmp
mkdir -p "$TMPDIR"

module load brics/nccl brics/aws-ofi-nccl
export GPUS_PER_NODE=4
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$((SLURM_NNODES * GPUS_PER_NODE))

source ~/miniforge3/bin/activate
conda activate trias2
cd /lus/lfs1aip2/projects/u6fc/annieyntang/Trias

export PYTHONWARNINGS=ignore
export TRANSFORMERS_VERBOSITY=error
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=Trias
export WANDB_SILENT=true
export ACCELERATE_LOG_LEVEL=error
export TRIAS_DEBUG_PRINT=0
export TRIAS_ABORT_ON_NONFINITE_LOSS=1
export TRIAS_LOSS_DEBUG_THRESHOLD=2.5
export TRIAS_LOSS_DEBUG_MIN_STEP=9000

TRAIN_FILES="/lus/lfs1aip2/projects/u6fc/annieyntang/CDS-LM/data_processing/data/eukaryotes/strict_data_0.01split_with_train_shards/train_shards/fold_00.parquet,/lus/lfs1aip2/projects/u6fc/annieyntang/CDS-LM/data_processing/data/eukaryotes/strict_data_0.01split_with_train_shards/train_shards/fold_01.parquet,/lus/lfs1aip2/projects/u6fc/annieyntang/CDS-LM/data_processing/data/eukaryotes/strict_data_0.01split_with_train_shards/train_shards/fold_02.parquet,/lus/lfs1aip2/projects/u6fc/annieyntang/CDS-LM/data_processing/data/eukaryotes/strict_data_0.01split_with_train_shards/train_shards/fold_03.parquet"

echo "Running on $(hostname)"
echo "Node list: ${SLURM_JOB_NODELIST}"
echo "Num nodes: ${SLURM_NNODES}"
echo "Total GPUs: ${SLURM_GPUS:-not set}"
echo "GPUs per node: ${SLURM_GPUS_PER_NODE:-not set}"
echo "Start time: $(date)"

export SCRIPT="src/trias/main_standard_hf.py"
export SCRIPT_ARGS="\
    --model_name_or_path src/my_model_1110sp \
    --report_to wandb \
    --fp16 False \
    --bf16 True \
    --gradient_checkpointing False \
    --seed 42 \
    --run_name train_1110sp-4folds_20ep84Kstp_const-lr1e-4_bf16_clip0.5 \
    --max_seq_len 2048 \
    --dataset_name /lus/lfs1aip2/projects/u6fc/annieyntang/CDS-LM/data_processing/data/eukaryotes/1110sp_data_split_2m \
    --train_files ${TRAIN_FILES} \
    --output_dir model_outputs/output_isambard/ncbi/output_1110sp-4folds_20ep84Kstp_const-lr1e-4_bf16_clip0.5 \
    --per_device_train_batch_size 64 \
    --per_device_eval_batch_size 64 \
    --dataloader_pin_memory True \
    --dataloader_num_workers 4 \
    --remove_unused_columns False \
    --learning_rate 1e-4 \
    --train_len 8691779 \
    --weight_decay 0.01 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --max_steps 42440 \
    --warmup_steps 848 \
    --logging_steps 20 \
    --logging_nan_inf_filter False \
    --evaluation_strategy steps \
    --eval_steps 1000 \
    --save_strategy steps \
    --save_steps 1000 \
    --save_on_each_node False \
    --save_total_limit 5 \
    --do_train \
    --do_eval \
    --load_best_model_at_end True \
    --metric_for_best_model eval_loss \
    --greater_is_better False"

CMD="accelerate launch \
    --num_machines ${SLURM_NNODES} \
    --num_processes ${WORLD_SIZE} \
    --main_process_ip ${MASTER_ADDR} \
    --main_process_port ${MASTER_PORT} \
    --machine_rank \$SLURM_NODEID \
    --rdzv_backend c10d \
    --dynamo_backend no \
    ${SCRIPT} ${SCRIPT_ARGS}"

echo "CMD: $CMD"

set +e
srun bash -c "$CMD"
train_exit_code=$?
set -e

echo "Training exited with code: ${train_exit_code}"
echo "End time: $(date)"

elapsed=$SECONDS
hours=$((elapsed / 3600))
minutes=$(((elapsed % 3600) / 60))

echo "Total runtime: ${hours}h ${minutes}m"

exit "${train_exit_code}"
