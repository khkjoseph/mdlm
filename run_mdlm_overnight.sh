#!/bin/bash
#SBATCH --job-name=mdlm-base
#SBATCH --partition=3090
#SBATCH --gres=gpu:3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/home/keonhokim/mdlm/logs/overnight/slurm-%j.out
#SBATCH --error=/home/keonhokim/mdlm/logs/overnight/slurm-%j.err

set -u

source /home/keonhokim/miniconda3/etc/profile.d/conda.sh
conda activate mdlm-server
cd /home/keonhokim/mdlm

export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

RUNROOT="logs/overnight/job-${SLURM_JOB_ID}"
mkdir -p "$RUNROOT"

echo "Job ID: ${SLURM_JOB_ID}" | tee "$RUNROOT/run_info.txt"
echo "Hostname: $(hostname)" | tee -a "$RUNROOT/run_info.txt"
echo "Date: $(date)" | tee -a "$RUNROOT/run_info.txt"

nvidia-smi > "$RUNROOT/nvidia-smi.txt"

git rev-parse HEAD > "$RUNROOT/git_commit.txt"
git status --short > "$RUNROOT/git_status.txt"
git diff > "$RUNROOT/source_changes.patch"

python - <<'PY' > "$RUNROOT/environment.txt"
import torch
import transformers
import datasets

print("Torch:", torch.__version__)
print("Torch CUDA:", torch.version.cuda)
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

BASE_ARGS=(
  mode=sample_eval
  eval.checkpoint_path=kuleshov-group/mdlm-owt
  data=openwebtext-split
  model.length=1024
  loader.eval_batch_size=1
  loader.num_workers=0
  trainer.devices=1
  backbone=hf_dit
  eval.compute_generative_perplexity=false
  +wandb.offline=true
)

run_case () {
    predictor="$1"
    steps="$2"
    seed="$3"
    batches="$4"
    name="$5"
    logfile="$RUNROOT/${name}.log"

    echo "Starting $name at $(date)" | tee -a "$RUNROOT/progress.txt"

    /usr/bin/time \
      -f "TIME elapsed_s=%e max_rss_kb=%M" \
      python -u main.py \
        "${BASE_ARGS[@]}" \
        sampling.predictor="$predictor" \
        sampling.steps="$steps" \
        sampling.num_sample_batches="$batches" \
        seed="$seed" \
        > "$logfile" 2>&1

    status=$?
    echo "exit_code=$status" >> "$logfile"
    echo "Finished $name, status=$status at $(date)" \
      | tee -a "$RUNROOT/progress.txt"
}

# A. Sampling-step sweep: latency and qualitative behavior.
for steps in 20 50 100 200 500 1000
do
    for seed in 1 2 3
    do
        run_case \
          ddpm_cache \
          "$steps" \
          "$seed" \
          1 \
          "cache_steps${steps}_seed${seed}"
    done
done

# B. Official-scale generation: 10 sequences at 1,000 steps.
run_case \
  ddpm_cache \
  1000 \
  11 \
  10 \
  "cache_steps1000_ten_samples"

# C. Compare ordinary DDPM against the cached sampler.
run_case \
  ddpm \
  1000 \
  1 \
  1 \
  "ddpm_steps1000_seed1"

echo "All experiments completed at $(date)" \
  | tee -a "$RUNROOT/progress.txt"
