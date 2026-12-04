"""constants and helpers for the pipeline

everything that more than one script needs (paths, seeds, the planned sweep values)
lives here so the values are only defined once.
"""
import datetime
import json
import os
import platform
import random
import re
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

# paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
FIG_DIR = ROOT / "figures"
TOK_DIR = DATA_DIR / "wikitext103_gpt2_tokens"     
BLOCK_DIR = DATA_DIR / "wikitext103_gpt2_blocks"
RUNS_DIR = ART_DIR / "runs"                          # per-hardware result folders (laptop and A100 never mixed)
CKPT_DIR = ROOT / "checkpoints"                      # fine-tuned models (gitignored)
PROMPTS_PATH = ART_DIR / "prompts.json"              # frozen generation prompt set (committed)

# fixed choices
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
MODEL_NAME = "gpt2"
BLOCK_SIZE = 1024
SEED = 1234
VOCAB_SIZE = 50257
D_MODEL = 768
SPLITS = ("train", "validation", "test")
EOS_ID = 50256                # <|endoftext|>, masked during generation

# evaluation protocol (proposal Sections 4.1 and 4.6)
PPL_WINDOW = 1024             # sliding-window perplexity: context length
PPL_STRIDE = 512              # ... and stride
N_PROMPTS = 50                # generation workload: 50 prompts
PROMPT_LEN = 16               # of 16 tokens, from the validation split
GEN_TOKENS = 1000             # 1,000 new tokens each, greedy, batch size 1

# planned sweeps
PLANNED = {
    "fixed_k": [16, 32, 64, 128],         # fixed clustering
    "multiprobe_clusters": 512,           # multi-probe
    "probes": [1, 2, 4, 8, 16],           # number of clusters probed
    "vq_K": [1024, 2048, 4096],           # VQ-Logit codebook size
    "coverage_c": [0.95, 0.99, 0.999],    # fixed clustering
}


def ensure_dirs():
    for d in (DATA_DIR, ART_DIR, FIG_DIR, ART_DIR / "kmeans"):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_np_default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def gpu_slug() -> str:
    """Short hardware tag used to keep result folders for different GPUs apart (e.g. 'nvidia-a100-sxm4-40gb')."""
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def run_metadata() -> dict:
    """Everything the run log needs to reproduce a run: code version, libraries, hardware, time."""
    import datasets
    import transformers
    meta = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "seed": SEED,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    try:
        import pynvml
        pynvml.nvmlInit()
        meta["nvidia_driver"] = pynvml.nvmlSystemGetDriverVersion()
    except Exception:
        meta["nvidia_driver"] = None
    return meta