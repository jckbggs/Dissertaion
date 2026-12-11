#!/bin/bash
# Phase 2 (O2) on the university A100. Fill in the <...> placeholders for your cluster first.
# Usage:  sbatch slurm/phase2_a100.sbatch <stage>     (Slurm cluster)
#    or:  bash slurm/phase2_a100.sbatch <stage>       (directly on an A100 machine; activate the conda env first)
#   check      A vs B equivalence + full validation perplexity for A and B          (~10 min)
#   noise      noise check: Baseline A, 50 prompts x 10 repeats, then the analysis   (~1-2 h)
#   baselines  A and B, interleaved, REPEATS from the noise check (default 5)         (~1-2 h)
#   finetune   Baseline C fine-tuning (resumable: resubmit the same stage if it times out)
#   c          perplexity of C, then energy for A, B and C interleaved               (~2-3 h)
#SBATCH --job-name=o2-a100
#SBATCH --partition=<A100_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --gres=gpu:a100:1
#SBATCH --exclusive                 # isolated node: no other jobs drawing power on the GPU
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

STAGE=${1:?give a stage: check | noise | baselines | finetune | c}
REPEATS=${REPEATS:-5}               # set from noise_threshold.json: REPEATS=7 sbatch ... baselines

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"   # under Slurm: submit dir; with bash: repo root
mkdir -p logs
# module load <cuda / anaconda modules for your cluster>
# source activate dissertation-project       (or: conda activate dissertation-project)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes often have no internet: pre-download gpt2 (README)
export PYTHONUNBUFFERED=1

# record the GPU state for the run log
nvidia-smi -q -d CLOCK,POWER,PERFORMANCE,TEMPERATURE > "logs/nvidia-smi-${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}-${STAGE}.txt" || true
# Clock locking needs admin rights. If HPC support enable it (or run it in a prolog), record the value used:
#   nvidia-smi -pm 1 && nvidia-smi -lgc 1410,1410
# Otherwise leave clocks free; run_energy.py records the observed SM clock range for every run.

case "$STAGE" in
  check)
    python eval_harness.py --check-ab
    python eval_harness.py --ppl --configs A B --split validation
    ;;
  noise)
    python run_energy.py --configs A --repeats 10 --tag noise
    python analyse_energy.py "artifacts/runs/$(python -c 'from config import gpu_slug; print(gpu_slug())')/energy_noise" --noise
    ;;
  baselines)
    python run_energy.py --configs A B --repeats "$REPEATS" --tag baselines --resume
    python analyse_energy.py "artifacts/runs/$(python -c 'from config import gpu_slug; print(gpu_slug())')/energy_baselines"
    ;;
  finetune)
    python finetune.py --resume
    ;;
  c)
    python eval_harness.py --ppl --configs C --split validation
    python run_energy.py --configs A B C --repeats "$REPEATS" --tag baselines_abc --resume
    python analyse_energy.py "artifacts/runs/$(python -c 'from config import gpu_slug; print(gpu_slug())')/energy_baselines_abc"
    ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
