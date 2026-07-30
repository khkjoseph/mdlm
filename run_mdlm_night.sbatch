#!/bin/bash
#SBATCH --job-name=mdlm-night
#SBATCH --partition=3090
#SBATCH --gres=gpu:3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/home/keonhokim/mdlm/logs/slurm/mdlm-night-%j.out
#SBATCH --error=/home/keonhokim/mdlm/logs/slurm/mdlm-night-%j.err

set -u

source /home/keonhokim/miniconda3/etc/profile.d/conda.sh
conda activate mdlm-server
cd /home/keonhokim/mdlm

export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

ROOT="logs/night-${SLURM_JOB_ID}"
mkdir -p "$ROOT"

echo "job_id=${SLURM_JOB_ID}" > "$ROOT/run_info.txt"
echo "host=$(hostname)" >> "$ROOT/run_info.txt"
echo "started=$(date --iso-8601=seconds)" >> "$ROOT/run_info.txt"

git rev-parse HEAD > "$ROOT/git_commit.txt"
git status --short > "$ROOT/git_status.txt"
git diff > "$ROOT/source_changes.patch"
nvidia-smi > "$ROOT/nvidia-smi.txt"

python - <<'PY' > "$ROOT/environment.txt"
import torch
print("Torch:", torch.__version__)
print("Torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

run_case() {
    predictor="$1"
    steps="$2"
    seed="$3"
    batches="$4"
    name="${predictor}_steps${steps}_seed${seed}_batches${batches}"
    logfile="$ROOT/${name}.log"

    echo "START ${name} $(date --iso-8601=seconds)" \
        | tee -a "$ROOT/progress.txt"

    /usr/bin/time \
        -f "[RESOURCE] elapsed_s=%e max_rss_kb=%M" \
        timeout 30m \
        python -u main.py \
          mode=sample_eval \
          eval.checkpoint_path=kuleshov-group/mdlm-owt \
          data=openwebtext-split \
          model.length=1024 \
          sampling.predictor="$predictor" \
          sampling.steps="$steps" \
          sampling.num_sample_batches="$batches" \
          loader.eval_batch_size=1 \
          loader.num_workers=0 \
          trainer.devices=1 \
          backbone=hf_dit \
          seed="$seed" \
          eval.compute_generative_perplexity=false \
          +wandb.offline=true \
          hydra.run.dir="$ROOT/hydra/$name" \
          > "$logfile" 2>&1

    status=$?
    echo "[EXIT] ${status}" >> "$logfile"

    echo "END ${name} status=${status} $(date --iso-8601=seconds)" \
        | tee -a "$ROOT/progress.txt"
}

# Step-count and seed matrix.
for steps in 20 100 500 1000
do
    for seed in 1 2 3
    do
        run_case ddpm_cache "$steps" "$seed" 1
    done
done

# Ordinary DDPM comparison.
run_case ddpm 1000 1 1

# Repository-scale sample batch.
run_case ddpm_cache 1000 11 10

grep -H "\[RESOURCE\]" "$ROOT"/*.log \
    > "$ROOT/runtime_summary.txt" || true

grep -H "\[EXIT\]" "$ROOT"/*.log \
    > "$ROOT/exit_summary.txt" || true

echo "finished=$(date --iso-8601=seconds)" \
    >> "$ROOT/run_info.txt"
