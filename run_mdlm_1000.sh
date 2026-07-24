#!/bin/bash
#SBATCH --job-name=mdlm-1000
#SBATCH --partition=3090
#SBATCH --gres=gpu:3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/mdlm-1000-%j.out
#SBATCH --error=logs/mdlm-1000-%j.err

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate mdlm-server

cd ~/mdlm
mkdir -p logs

export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false

echo "Job ID: ${SLURM_JOB_ID}"
echo "Host: $(hostname)"
date

nvidia-smi

python - <<'PY'
import torch
print("Torch:", torch.__version__)
print("Torch CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA available:", torch.cuda.is_available())
PY

time python -u main.py \
  mode=sample_eval \
  eval.checkpoint_path=kuleshov-group/mdlm-owt \
  data=openwebtext-split \
  model.length=1024 \
  sampling.predictor=ddpm_cache \
  sampling.steps=1000 \
  sampling.num_sample_batches=10 \
  loader.eval_batch_size=1 \
  loader.num_workers=0 \
  trainer.devices=1 \
  backbone=hf_dit \
  eval.compute_generative_perplexity=false \
  +wandb.offline=true

date
