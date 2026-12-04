# Vocabulary sparsification for energy-efficient GPT-2 inference

Comparison of fixed clustering, VQ-Logits and multi-probe retrieval output heads for GPT-2 Small (124M) on
WikiText-103, measured by GPU energy per generated token, quality and latency.

## Files

| file | purpose |
|---|---|
| `config.py` | paths, seed (1234), protocol constants, run metadata (commit, versions, GPU) |
| `data_prep.py` | tokenise WikiText-103 (GPT-2 tokeniser), cache as Arrow, document splits, Zipf analysis |
| `embedding_analysis.py` | O1: output-matrix geometry, clustering, sweep confirmation |
| `output_head.py` | shared `OutputHead` interface, `FullSoftmaxHead`, eps-mixture, `evaluate_head` |
| `eval_harness.py` | configurations A/B/C, sliding-window perplexity, prompt set, greedy generation, A-vs-B check |
| `energy.py` | NVML energy counter (primary), sampled power (secondary), idle measurement |
| `run_energy.py` | interleaved, resumable energy benchmark of the generation workload |
| `analyse_energy.py` | per-configuration summaries, paired tests (Holm), noise threshold, MDD, repeat rule |
| `finetune.py` | Baseline C: GPT-2 fine-tuned on WikiText-103 (logs time and energy) |
| `slurm/phase2_a100.sbatch` | Phase 2 job script for the A100 |

## Protocol (fixed)

- Official WikiText-103 splits. Train = fitting, validation = all tuning, test = once, at the end (`--final`).
- Perplexity: sliding window 1024, stride 512, per GPT-2 token on the line-by-line stream (not comparable with
  word-level numbers). Restricted heads use the eps-mixture ("mixture perplexity").
- Generation: the 50 frozen 16-token validation prompts in `artifacts/prompts.json`, 1,000 greedy new tokens,
  batch size 1, `<|endoftext|>` masked, FP16.
- Energy: NVML cumulative counter, idle power measured before each session, warm-up, configurations interleaved per
  prompt. Results are written per GPU (`artifacts/runs/<gpu>/`) so hardware conditions are never mixed.
- Baselines: A = stock GPT-2 forward; B = full softmax through the `OutputHead` path; C = fine-tuned GPT-2.

## Running Phase 2 on the A100

1. **Environment.** Clone the repo, create a Python 3.11 env, install torch for the cluster's CUDA driver, then
   `pip install -r requirements-a100.txt`. (`environment.yml` / `requirements-lock.txt` are the Windows laptop env.)
2. **Model download.** Compute nodes often have no internet. On a login node:
   `python -c "from transformers import GPT2LMHeadModel, GPT2TokenizerFast as T; GPT2LMHeadModel.from_pretrained('gpt2'); T.from_pretrained('gpt2')"`
   (set `HF_HOME` to a project directory with space if the home quota is small).
3. **Data.** Copy `data/wikitext103_gpt2_tokens/` and `data/wikitext103_gpt2_blocks/` from the laptop (or run
   `python data_prep.py`). The harness checks each split's token stream against the SHA-256 in `artifacts/splits.json`
   and stops if it differs. Do not re-create `artifacts/prompts.json`: it is frozen and committed.
4. **Fill in** the `<...>` placeholders in `slurm/phase2_a100.sbatch` (partition, account, modules, env activation).
   Ask HPC support whether you can get exclusive nodes and locked clocks (`nvidia-smi -lgc`); record the answer.
5. **Run the stages in order** and check each output before the next:

   ```
   mkdir -p logs                               # Slurm needs it before the job starts (it is gitignored)
   sbatch slurm/phase2_a100.sbatch check       # must print "A vs B check PASSED"
   sbatch slurm/phase2_a100.sbatch noise       # writes energy_noise/noise_threshold.json
   REPEATS=<recommended> sbatch slurm/phase2_a100.sbatch baselines
   sbatch slurm/phase2_a100.sbatch finetune    # resubmit if it hits the time limit; it resumes
   REPEATS=<recommended> sbatch slurm/phase2_a100.sbatch c
   ```

6. **Freeze** the noise threshold, minimum detectable difference and repeat rule from `noise_threshold.json` in the
   analysis plan before any method comparison. `analyse_energy.py --noise` options: `--n-comparisons` (planned
   comparisons, sets the Holm worst-case alpha), `--target-ci-pct` (pre-set CI half-width), `--power`.

Every energy run row records duration, counter and sampled energy, idle-adjusted energy, ms/token, temperature,
SM clock range, throttle reasons, extra peak memory and a hash of the generated tokens (determinism and A = B
identity checks). Each session JSON records the device, driver, library versions, git commit and idle power.

## Smoke tests (any CUDA GPU)

```
python output_head.py
python energy.py
python eval_harness.py --check-ab --max-windows 20 --n-prompts-check 3
python run_energy.py --configs A B --prompts 3 --repeats 2 --idle-seconds 5 --idle-settle 5 --warmup-seconds 10 --tag smoke --allow-shared
python analyse_energy.py artifacts/runs/<gpu>/energy_smoke
python finetune.py --max-steps 20 --eval-every 10 --eval-blocks 16 --batch-size 4 --grad-accum 2 --grad-checkpointing --out checkpoints/smoke_c
```
