"""Evaluation harness (O2 / guide Phase 2): configurations, sliding-window perplexity, prompt set, greedy generation,
and the Baseline A vs B equivalence check.

Configurations (backbone + output head):
  A  unmodified pretrained GPT-2 Small; logits from the model's own lm_head (stock forward)
  B  pretrained GPT-2 Small; full softmax through the custom OutputHead path (FullSoftmaxHead on post-ln_f states)
  C  GPT-2 Small fine-tuned on WikiText-103 (finetune.py), stock forward
Sparse methods (O3-O5) register further configurations in CONFIG_BUILDERS.

Run:
  python eval_harness.py --make-prompts                         # once; the prompt set is frozen and committed
  python eval_harness.py --check-ab                             # A vs B: logits, perplexity, generated tokens
  python eval_harness.py --ppl --configs A B --split validation [--max-windows 20]
  python eval_harness.py --ppl --configs C --split validation
  python eval_harness.py --ppl --configs A B C --split test --final   # test split: once, at the very end
"""
from __future__ import annotations

import argparse
import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from datasets import load_from_disk
from transformers import GPT2LMHeadModel

from config import (ART_DIR, CKPT_DIR, DATA_DIR, EOS_ID, GEN_TOKENS, MODEL_NAME, N_PROMPTS, PPL_STRIDE, PPL_WINDOW,
                    PROMPT_LEN, PROMPTS_PATH, RUNS_DIR, SEED, TOK_DIR, VOCAB_SIZE, gpu_slug, load_json,
                    run_metadata, save_json, set_seed)
from output_head import FullSoftmaxHead, OutputHead, head_log_probs

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
BASELINE_C_PATH = CKPT_DIR / "baseline_c" / "best"


# data
def load_stream(split: str) -> np.ndarray:
    """The split's line-by-line token stream as one int32 array (cached as data/stream_<split>.npy).
    Checked against the SHA-256 in artifacts/splits.json, so a changed dataset/tokeniser is caught."""
    path = DATA_DIR / f"stream_{split}.npy"
    if path.exists():
        arr = np.load(path)
    else:
        ds = load_from_disk(str(TOK_DIR))[split]
        parts = [np.asarray(x, dtype=np.int32) for b in ds.iter(batch_size=100_000) for x in b["input_ids"]]
        arr = np.concatenate(parts)
        np.save(path, arr)
    want = load_json(ART_DIR / "splits.json")
    want = want.get("splits", want).get(split, {}).get("sha256_token_stream") if isinstance(want, dict) else None
    got = hashlib.sha256(arr.astype(np.int32).tobytes()).hexdigest()
    if want and want != got:
        raise RuntimeError(f"{split} stream hash {got[:12]} != splits.json {want[:12]}: data or tokeniser changed")
    return arr


# configurations
@dataclass
class EvalConfig:
    name: str
    model: GPT2LMHeadModel
    head: Optional[OutputHead]     # None -> stock forward through model.lm_head
    eps: float = 0.0               # eps-mixture for restricted heads
    backbone: str = MODEL_NAME

    @property
    def restricted(self) -> bool:
        return self.head is not None and self.head.restricted


_MODEL_CACHE: Dict[tuple, GPT2LMHeadModel] = {}


def load_backbone(path: str, device, dtype) -> GPT2LMHeadModel:
    key = (str(path), str(device), dtype)
    if key not in _MODEL_CACHE:
        if str(path) != MODEL_NAME and not Path(path).exists():
            raise FileNotFoundError(f"backbone {path} not found (Baseline C: run finetune.py first)")
        m = GPT2LMHeadModel.from_pretrained(str(path), dtype=dtype).to(device).eval()
        assert m.lm_head.weight.data_ptr() == m.transformer.wte.weight.data_ptr(), "expected tied embeddings"
        _MODEL_CACHE[key] = m
    return _MODEL_CACHE[key]


def _cfg_A(device, dtype):
    return EvalConfig("A", load_backbone(MODEL_NAME, device, dtype), None)


def _cfg_B(device, dtype):
    m = load_backbone(MODEL_NAME, device, dtype)
    head = FullSoftmaxHead().fit(m.lm_head.weight).to(device)   # shares storage with lm_head: no extra memory
    return EvalConfig("B", m, head)


def _cfg_C(device, dtype):
    return EvalConfig("C", load_backbone(BASELINE_C_PATH, device, dtype), None, backbone=str(BASELINE_C_PATH))


CONFIG_BUILDERS: Dict[str, Callable] = {"A": _cfg_A, "B": _cfg_B, "C": _cfg_C}


def build_config(name: str, device="cuda", dtype=torch.float16) -> EvalConfig:
    if name not in CONFIG_BUILDERS:
        raise KeyError(f"unknown configuration {name}; known: {sorted(CONFIG_BUILDERS)}")
    return CONFIG_BUILDERS[name](device, dtype)


# one forward step: hidden states -> logits
def head_logits(cfg: EvalConfig, h: torch.Tensor) -> torch.Tensor:
    """Logits (N, V) for post-ln_f hidden states h (N, d)."""
    if cfg.head is None:
        return cfg.model.lm_head(h)
    return cfg.head(h).logits


# perplexity
@torch.no_grad()
def perplexity(cfg: EvalConfig, stream: np.ndarray, window: int = PPL_WINDOW, stride: int = PPL_STRIDE,
               max_windows: Optional[int] = None, device="cuda") -> dict:
    """Sliding-window perplexity per GPT-2 token. Each token is scored once; after the first window every scored
    token has >= window - stride tokens of context. Restricted heads get the eps-mixture ("mixture perplexity").
    Also returns agreement with the backbone's own full softmax (top-1, KL, gold recall, dot products)."""
    model = cfg.model
    ids_all = torch.from_numpy(stream.astype(np.int64))
    n_tok = len(ids_all)
    nll_sum, n_scored, agree, kl_sum, gold_in, dots = 0.0, 0, 0, 0.0, 0, 0.0
    max_abs_diff = 0.0
    prev_end, n_win = 0, 0
    for begin in range(0, n_tok, stride):
        end = min(begin + window, n_tok)
        trg_len = end - prev_end                     # new tokens to score in this window
        ids = ids_all[begin:end].to(device)[None]
        h = model.transformer(input_ids=ids).last_hidden_state[0]          # (L, d), post ln_f
        # position j predicts token j+1; score targets in [max(prev_end, begin+1), end)
        first = max(prev_end, begin + 1) - begin - 1
        hs, tgt = h[first:end - begin - 1], ids[0, first + 1:]
        ref = model.lm_head(hs).float()
        lp_ref = torch.log_softmax(ref, -1)
        if cfg.head is None:
            lp, logits = lp_ref, ref
        else:
            out = cfg.head(hs)
            logits = out.logits.float()
            lp = head_log_probs(logits, cfg.restricted, cfg.eps)
            dots += out.dot_products.float().sum().item()
            fin = torch.isfinite(logits)
            max_abs_diff = max(max_abs_diff, (logits - ref).abs()[fin].max().item())
            if cfg.restricted:
                gold_in += torch.isfinite(logits.gather(1, tgt[:, None])).sum().item()
        nll_sum += -lp.gather(1, tgt[:, None]).sum().item()
        agree += (logits.argmax(-1) == ref.argmax(-1)).sum().item()
        kl_sum += (lp_ref.exp() * (lp_ref - lp)).sum().item() if cfg.head is not None else 0.0
        n_scored += len(tgt)
        prev_end, n_win = end, n_win + 1
        if end == n_tok or (max_windows and n_win >= max_windows):
            break
    nll = nll_sum / n_scored
    res = {"config": cfg.name, "backbone": cfg.backbone, "window": window, "stride": stride, "windows": n_win,
           "tokens_scored": n_scored, "stream_tokens": n_tok, "complete": prev_end == n_tok, "nll": nll,
           ("mixture_perplexity" if cfg.restricted else "perplexity"): math.exp(nll),
           "top1_agreement_vs_own_full": agree / n_scored, "kl_to_own_full_mean": kl_sum / n_scored}
    if cfg.head is not None:
        res["dot_product_fraction_of_full"] = dots / n_scored / VOCAB_SIZE
        res["max_abs_logit_diff_vs_lm_head"] = max_abs_diff
    if cfg.restricted:
        res["eps"] = cfg.eps
        res["gold_recall"] = gold_in / n_scored
    return res


# prompts
def make_prompts(force: bool = False) -> dict:
    """50 prompts of 16 tokens from the validation split, fixed seed. Taken from the start of body-text lines
    (headings ' = ... = ' skipped) with at least 16 tokens. Frozen: refuses to overwrite unless force=True."""
    if PROMPTS_PATH.exists() and not force:
        raise FileExistsError(f"{PROMPTS_PATH} exists and is frozen; pass --force only if you mean to replace it")
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    ds = load_from_disk(str(TOK_DIR))["validation"]
    rows = ds["input_ids"]
    eligible = [i for i, r in enumerate(rows)
                if len(r) >= PROMPT_LEN and not tok.decode(r[:3]).lstrip().startswith("=") and EOS_ID not in r[:PROMPT_LEN]]
    rng = np.random.default_rng(SEED)
    chosen = sorted(rng.choice(eligible, size=N_PROMPTS, replace=False).tolist())
    prompts = [{"id": j, "validation_row": int(i), "token_ids": [int(t) for t in rows[i][:PROMPT_LEN]],
                "text": tok.decode(rows[i][:PROMPT_LEN])} for j, i in enumerate(chosen)]
    flat = np.array([p["token_ids"] for p in prompts], dtype=np.int32)
    out = {"split": "validation", "seed": SEED, "n_prompts": N_PROMPTS, "prompt_len": PROMPT_LEN,
           "new_tokens": GEN_TOKENS, "decoding": "greedy, batch size 1, <|endoftext|> masked",
           "selection": "start of non-heading validation lines with >= 16 tokens, sampled without replacement",
           "sha256_token_ids": hashlib.sha256(flat.tobytes()).hexdigest(), "prompts": prompts}
    save_json(out, PROMPTS_PATH)
    return out


def load_prompts() -> dict:
    if not PROMPTS_PATH.exists():
        raise FileNotFoundError("no prompt set; run: python eval_harness.py --make-prompts")
    p = load_json(PROMPTS_PATH)
    flat = np.array([q["token_ids"] for q in p["prompts"]], dtype=np.int32)
    if hashlib.sha256(flat.tobytes()).hexdigest() != p["sha256_token_ids"]:
        raise RuntimeError("prompts.json was edited: token hash does not match")
    return p


# generation
@torch.no_grad()
def generate(cfg: EvalConfig, prompt_ids: List[int], n_new: int = GEN_TOKENS, device="cuda") -> torch.Tensor:
    """Greedy decoding with a KV cache, batch size 1, <|endoftext|> masked. Returns the n_new token ids (on GPU;
    no host synchronisation inside the loop, so the measured time is the GPU work).
    A uses the stock model forward (lm_head inside the model); every other configuration runs the transformer and
    then its OutputHead, so A vs B isolates the custom head path."""
    assert len(prompt_ids) + n_new <= cfg.model.config.n_positions, "prompt + new tokens exceed GPT-2's context"
    model = cfg.model
    ids = torch.tensor([prompt_ids], device=device)
    out_tokens = torch.empty(n_new, dtype=torch.long, device=device)
    past = None
    for i in range(n_new):
        if cfg.head is None:
            o = model(input_ids=ids, past_key_values=past, use_cache=True, logits_to_keep=1)
            logits = o.logits[:, -1]
        else:
            o = model.transformer(input_ids=ids, past_key_values=past, use_cache=True)
            logits = cfg.head(o.last_hidden_state[:, -1]).logits
        past = o.past_key_values
        logits[:, EOS_ID] = float("-inf")
        nxt = logits.argmax(-1)
        out_tokens[i] = nxt[0]
        ids = nxt[:, None]
    return out_tokens


def tokens_sha(tokens: torch.Tensor) -> str:
    return hashlib.sha1(tokens.cpu().numpy().astype(np.int32).tobytes()).hexdigest()


# Baseline A vs B check (guide Phase 2 step 5)
def check_ab(dtype=torch.float16, n_prompts: int = 5, max_windows: Optional[int] = 50, device="cuda") -> dict:
    A, B = build_config("A", device, dtype), build_config("B", device, dtype)
    B.head.check_outputs = False
    stream = load_stream("validation")
    ppl_a = perplexity(A, stream, max_windows=max_windows, device=device)
    ppl_b = perplexity(B, stream, max_windows=max_windows, device=device)
    prompts = load_prompts()["prompts"][:n_prompts]
    gen = []
    for p in prompts:
        ta, tb = generate(A, p["token_ids"], device=device), generate(B, p["token_ids"], device=device)
        same = (ta == tb)
        first_diff = None if bool(same.all()) else int((~same).nonzero()[0, 0])
        gen.append({"prompt": p["id"], "identical": first_diff is None, "first_divergence": first_diff})
    res = {
        "dtype": str(dtype), "windows": max_windows, "ppl_A": ppl_a["perplexity"], "ppl_B": ppl_b["perplexity"],
        "ppl_rel_diff": ppl_b["perplexity"] / ppl_a["perplexity"] - 1,
        "top1_agreement_B_vs_A": ppl_b["top1_agreement_vs_own_full"],
        "kl_B_to_A": ppl_b["kl_to_own_full_mean"],
        "max_abs_logit_diff": ppl_b["max_abs_logit_diff_vs_lm_head"],
        "generation": gen, "all_generations_identical": all(g["identical"] for g in gen),
    }
    res["pass"] = res["all_generations_identical"] and abs(res["ppl_rel_diff"]) < 1e-3 and res["top1_agreement_B_vs_A"] > 0.999
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-prompts", action="store_true")
    ap.add_argument("--force", action="store_true", help="with --make-prompts: overwrite the frozen prompt set")
    ap.add_argument("--check-ab", action="store_true")
    ap.add_argument("--ppl", action="store_true")
    ap.add_argument("--configs", nargs="+", default=["A", "B"])
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test (test is used once)")
    ap.add_argument("--dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--max-windows", type=int, default=None, help="smoke test: stop after this many windows")
    ap.add_argument("--n-prompts-check", type=int, default=5)
    args = ap.parse_args()
    set_seed()
    dtype = DTYPES[args.dtype]
    out_dir = RUNS_DIR / gpu_slug()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.make_prompts:
        p = make_prompts(force=args.force)
        print(f"wrote {PROMPTS_PATH} ({p['n_prompts']} prompts, sha256 {p['sha256_token_ids'][:12]})")
        for q in p["prompts"][:3]:
            print("  ", repr(q["text"]))

    if args.check_ab:
        t0 = time.time()
        res = check_ab(dtype, n_prompts=args.n_prompts_check, max_windows=args.max_windows or 50)
        res["meta"] = run_metadata()
        path = out_dir / f"check_ab_{args.dtype}.json"
        save_json(res, path)
        print({k: v for k, v in res.items() if k not in ("generation", "meta")})
        print(f"A vs B check {'PASSED' if res['pass'] else 'FAILED'} ({time.time() - t0:.0f}s) -> {path}")
        if not res["pass"]:
            raise SystemExit("A and B differ: fix the custom head path before building anything else")

    if args.ppl:
        if args.split == "test" and not args.final:
            raise SystemExit("the test split is used once for final numbers; pass --final if this is that run")
        stream = load_stream(args.split)
        for name in args.configs:
            cfg = build_config(name, dtype=dtype)
            t0 = time.time()
            res = perplexity(cfg, stream, max_windows=args.max_windows)
            res.update({"split": args.split, "dtype": args.dtype, "seconds": time.time() - t0, "meta": run_metadata()})
            tag = "smoke" if args.max_windows else "full"
            path = out_dir / f"ppl_{name}_{args.split}_{args.dtype}_{tag}.json"
            save_json(res, path)
            key = "mixture_perplexity" if cfg.restricted else "perplexity"
            print(f"{name}: {key} = {res[key]:.3f} over {res['tokens_scored']:,} tokens "
                  f"({res['windows']} windows, {res['seconds']:.0f}s) -> {path}")


if __name__ == "__main__":
    main()
