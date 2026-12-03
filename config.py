"""constants and helpers for the pipeline

everything that more than one script needs (paths, seeds, the planned sweep values)
lives here so the values are only defined once.
"""
import json
import random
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

# fixed choices
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
MODEL_NAME = "gpt2"
BLOCK_SIZE = 1024
SEED = 1234
VOCAB_SIZE = 50257
D_MODEL = 768
SPLITS = ("train", "validation", "test")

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