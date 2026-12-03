"""
Run:  python prep_data.py

Caching:
  data/wikitext103_gpt2_tokens/  one row per non-empty source line, int32 token ids
  data/wikitext103_gpt2_blocks/  the same stream packed into 1024-token blocks
Delete those folders to force a rebuild.

Outputs:
  artifacts/splits.json, artifacts/SPLITS.md   split documentation
  artifacts/token_counts_train.npy             unigram counts over the train split
  artifacts/zipf.json, figures/zipf.png        Zipf analysis
"""
import hashlib
import itertools
import platform
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import datasets
import transformers
from datasets import Features, Sequence, Value, load_dataset, load_from_disk
from transformers import GPT2TokenizerFast

from config import (ART_DIR, BLOCK_DIR, BLOCK_SIZE, DATA_DIR, DATASET_CONFIG, DATASET_ID,
                    FIG_DIR, MODEL_NAME, SEED, SPLITS, TOK_DIR, VOCAB_SIZE, ensure_dirs,
                    load_json, save_json, set_seed)

NUM_PROC = 4          # set to None if multiprocessing misbehaves on Windows
TOK_BATCH = 2000
PACK_BATCH = 50_000   # lines per packing batch; the <1024-token tail of each batch is dropped
FEATURES = Features({"input_ids": Sequence(Value("int32"))})


# load and cache dataset
def _keep_nonempty(batch):
    return [len(t.strip()) > 0 for t in batch["text"]]


def _make_tok_fn(tok):
    def _tok(batch):
        # add_special_tokens=False: no BOS/EOS is injected; the stream is the raw text.
        return {"input_ids": tok(batch["text"], add_special_tokens=False)["input_ids"]}
    return _tok


def _group(batch):
    flat = list(itertools.chain.from_iterable(batch["input_ids"]))
    n = (len(flat) // BLOCK_SIZE) * BLOCK_SIZE
    return {"input_ids": [flat[i:i + BLOCK_SIZE] for i in range(0, n, BLOCK_SIZE)]}


def tokenise_stage(tok):
    meta_path = DATA_DIR / "stage1_meta.json"
    if TOK_DIR.exists() and meta_path.exists():
        print("[stage 1] cached tokenised lines found, loading from disk")
        return load_from_disk(str(TOK_DIR)), load_json(meta_path)

    print("[stage 1] loading raw WikiText-103 and tokenising (one-off)")
    raw = load_dataset(DATASET_ID, DATASET_CONFIG)
    meta = {
        "dataset_id": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "dataset_version": str(raw["train"].info.version),
        "raw_rows": {s: len(raw[s]) for s in SPLITS},
    }
    raw = raw.filter(_keep_nonempty, batched=True, num_proc=NUM_PROC, desc="Dropping empty rows")
    tokenised = raw.map(_make_tok_fn(tok), batched=True, batch_size=TOK_BATCH, num_proc=NUM_PROC,
                        remove_columns=["text"], features=FEATURES, desc="Tokenising")
    tokenised.save_to_disk(str(TOK_DIR))
    save_json(meta, meta_path)              
    return load_from_disk(str(TOK_DIR)), meta


def pack_stage(tokenised):
    if (BLOCK_DIR / "dataset_dict.json").exists():
        print("[stage 2] cached packed blocks found, loading from disk")
        return load_from_disk(str(BLOCK_DIR))
    print("[stage 2] packing into blocks of", BLOCK_SIZE)
    blocks = tokenised.map(_group, batched=True, batch_size=PACK_BATCH,
                           remove_columns=["input_ids"], features=FEATURES, desc="Packing")
    blocks.save_to_disk(str(BLOCK_DIR))
    return load_from_disk(str(BLOCK_DIR))


# fix the train and validation splits, and document the splits in artifacts/SPLITS.md and artifacts/splits.json
def scan_split(ds):
    """One pass over a tokenised split: unigram counts, token total, sha256 of the token stream."""
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    sha = hashlib.sha256()
    total = 0
    for batch in ds.iter(batch_size=100_000):
        flat = np.fromiter(itertools.chain.from_iterable(batch["input_ids"]), dtype=np.int32)
        counts += np.bincount(flat, minlength=VOCAB_SIZE)
        sha.update(flat.tobytes())
        total += flat.size
    return counts, total, sha.hexdigest()


def document_splits(tokenised, blocks, meta, tok):
    stats, counts_by_split = {}, {}
    for s in SPLITS:
        counts, n_tok, digest = scan_split(tokenised[s])
        counts_by_split[s] = counts
        n_blocks = len(blocks[s])
        stats[s] = {
            "raw_rows": meta["raw_rows"][s],
            "nonempty_rows": len(tokenised[s]),
            "tokens": n_tok,
            "unique_tokens": int((counts > 0).sum()),
            "blocks": n_blocks,
            "tokens_in_blocks": n_blocks * BLOCK_SIZE,
            "tokens_dropped_in_packing": n_tok - n_blocks * BLOCK_SIZE,
            "sha256_token_stream": digest,
        }
        print(f"  {s:<10s} tokens={n_tok:>12,d} blocks={n_blocks:>7,d} unique={stats[s]['unique_tokens']:>6,d}")

    provenance = {
        "dataset_id": meta["dataset_id"], "dataset_config": meta["dataset_config"],
        "dataset_version": meta["dataset_version"],
        "tokeniser": MODEL_NAME, "tokeniser_vocab_size": len(tok), "add_special_tokens": False,
        "block_size": BLOCK_SIZE, "seed": SEED,
        "versions": {"python": sys.version.split()[0], "datasets": datasets.__version__,
                     "transformers": transformers.__version__, "numpy": np.__version__,
                     "platform": platform.platform()},
    }
    save_json({"provenance": provenance, "splits": stats}, ART_DIR / "splits.json")

    md = f"""# Data splits

**Dataset:** `{DATASET_ID}` / `{DATASET_CONFIG}` (version {meta['dataset_version']}).
**Tokeniser:** `{MODEL_NAME}` (vocab {len(tok):,}), no special tokens added.
**Packing:** the token stream of each split is cut into non-overlapping blocks of {BLOCK_SIZE} tokens
(the < {BLOCK_SIZE}-token tail of each {PACK_BATCH:,}-line packing batch is dropped; see table).

## Splits
The **official WikiText-103 train / validation / test splits are used unchanged.** They are split by
article (Merity et al., 2016), so no article appears in more than one split. No re-splitting or shuffling is done.

| split | raw rows | non-empty rows | tokens | unique tokens | blocks | tokens dropped in packing |
|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| {s} | {v['raw_rows']:,} | {v['nonempty_rows']:,} | {v['tokens']:,} | {v['unique_tokens']:,} | "
        f"{v['blocks']:,} | {v['tokens_dropped_in_packing']:,} |" for s, v in stats.items()) + """

## Usage protocol
- **train**: unigram statistics (Zipf analysis, any frequency-based method) and any data-dependent fitting.
- **validation**: all analysis and hyper-parameter sweeps (including the sweep-confirmation step).
- **test**: final headline numbers only, run once after all sweep values are frozen.

## Integrity
SHA-256 of each split's int32 token stream is stored in `splits.json`. If it changes, the data or tokeniser changed.
"""
    (ART_DIR / "SPLITS.md").write_text(md, encoding="utf-8")
    return counts_by_split["train"]


# analysis of token frequency
COVERAGE_LEVELS = (0.5, 0.9, 0.95, 0.99, 0.999)


def zipf_analysis(counts, tok):
    total = int(counts.sum())
    order = np.argsort(-counts, kind="stable")
    freq_all = counts[order]
    seen = int((freq_all > 0).sum())
    f = freq_all[:seen].astype(np.float64)
    ranks = np.arange(1, seen + 1)

    lo, hi = 10, min(10_000, seen)          # fit the straight part, skip the head and the noisy tail
    x, y = np.log10(ranks[lo - 1:hi]), np.log10(f[lo - 1:hi])
    slope, intercept = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)

    cum = np.cumsum(f) / total
    needed = {str(c): int(np.searchsorted(cum, c) + 1) for c in COVERAGE_LEVELS}
    p = f / total
    h_bits = float(-(p * np.log2(p)).sum())

    res = {
        "train_tokens": total, "vocab_seen": seen, "vocab_unseen": VOCAB_SIZE - seen,
        "hapax_tokens": int((counts == 1).sum()),
        "zipf_exponent_s": float(-slope), "fit_rank_range": [lo, hi], "fit_r2": r2,
        "top_tokens_for_unigram_coverage": needed,
        "unigram_entropy_bits": h_bits, "unigram_perplexity": float(2 ** h_bits),
        "top20_tokens": [(tok.convert_ids_to_tokens(int(i)), int(counts[i])) for i in order[:20]],
    }
    return res, f, ranks, slope, intercept, cum


def plot_zipf(f, ranks, slope, intercept, cum, res, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].loglog(ranks, f, ".", ms=2, label="train counts")
    lo, hi = res["fit_rank_range"]
    xs = np.array([lo, hi])
    ax[0].loglog(xs, 10 ** (intercept + slope * np.log10(xs)), "r-", lw=2,
                 label=f"fit ranks {lo}-{hi}: s = {res['zipf_exponent_s']:.2f} (R2 = {res['fit_r2']:.3f})")
    ax[0].set_xlabel("rank"); ax[0].set_ylabel("count"); ax[0].set_title("Rank-frequency (GPT-2 tokens, WikiText-103 train)")
    ax[0].legend()

    ax[1].semilogx(ranks, cum)
    for c, n in res["top_tokens_for_unigram_coverage"].items():
        ax[1].axhline(float(c), color="gray", ls=":", lw=0.8)
        ax[1].plot([n], [float(c)], "ro")
        ax[1].annotate(f"{float(c):g}: top {n:,}", (n, float(c)), textcoords="offset points", xytext=(6, -12), fontsize=8)
    ax[1].set_xlabel("number of most frequent tokens kept"); ax[1].set_ylabel("fraction of train tokens covered")
    ax[1].set_title("Cumulative unigram coverage")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ensure_dirs()
    set_seed()
    tok = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    assert len(tok) == VOCAB_SIZE, len(tok)

    tokenised, meta = tokenise_stage(tok)
    blocks = pack_stage(tokenised)

    print("[step 2] documenting splits (one pass over each split)")
    counts_train = document_splits(tokenised, blocks, meta, tok)
    np.save(ART_DIR / "token_counts_train.npy", counts_train)

    print("[step 3] Zipf analysis")
    res, f, ranks, slope, intercept, cum = zipf_analysis(counts_train, tok)
    save_json(res, ART_DIR / "zipf.json")
    plot_zipf(f, ranks, slope, intercept, cum, res, FIG_DIR / "zipf.png")
    print(f"  Zipf exponent s = {res['zipf_exponent_s']:.3f} (R2 {res['fit_r2']:.3f}); "
          f"unseen vocab = {res['vocab_unseen']:,}; hapax = {res['hapax_tokens']:,}")
    print("  tokens needed for unigram coverage:", res["top_tokens_for_unigram_coverage"])
    print("  unigram perplexity:", round(res["unigram_perplexity"], 1))
    print("Done. See artifacts/ and figures/.")


if __name__ == "__main__":     
    main()