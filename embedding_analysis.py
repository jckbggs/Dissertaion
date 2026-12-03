"""Steps 4-5 (O1): geometry of the GPT-2 output embedding and confirmation of the planned sweep values.

Run (after prep_data.py):  python embedding_analysis.py
Options: --n-blocks 32        validation blocks used for hidden-state experiments
         --n-train-blocks 200 train blocks used to FIT the hidden-state centroids (fixed clustering)
         --n-stream-blocks 10000  train blocks streamed through GPT-2 to build the per-cluster next-token counts
                              (the full train split is ~100k blocks; counts are cached by block count)
         --skip-baseline      skip the random-matrix k-means baseline (faster)

Each planned sweep is checked in the representation its source method actually uses (proposal Section 4.2):
  Fixed clustering (Amer)   k-means on final-layer HIDDEN STATES from train; per-cluster active set = smallest set
                            of tokens covering a fraction c of that cluster's next-token occurrences (train).
                            Evaluated on validation: gold recall, active-set size.   k in {16,32,64,128}, c in {.95,.99,.999}
  Multi-probe (FlashHead)   equal-sized SPHERICAL k-means on output-matrix ROWS, 512 clusters, top-p probing.
                            Raw rows and mean-centred rows are compared (GPT-2 rows share a large mean component).
  VQ-Logits (Shao)          plain k-means on output-matrix ROWS as the codebook initialisation, K in {1024,2048,4096}
                            (measured BEFORE fine-tuning; fine-tuning should only improve on it).
Part A (matrix geometry) is descriptive and feeds the choice of sizes.

All validation/train data come from the base pretrained GPT-2 (Baseline A). Re-run on the fine-tuned Baseline C
backbone for the controlled comparison.
"""
import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import faiss
from datasets import load_from_disk
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from output_head import head_log_probs
from config import (ART_DIR, BLOCK_DIR, D_MODEL, FIG_DIR, MODEL_NAME, PLANNED, SEED, VOCAB_SIZE,
                    ensure_dirs, save_json, set_seed)

PROBES = PLANNED["probes"]
ANALYSIS_PROBES = PROBES + [32, 64, 128, 256, 512, 768, 1024]   # extra probe counts, analysis only, to see where recall crosses the quality gate
MP_K = PLANNED["multiprobe_clusters"]
VQ_KS = PLANNED["vq_K"]
FIXED_KS = list(PLANNED["fixed_k"])   # main() extends this in place when --extra-fixed-k is given
FIXED_CS = list(PLANNED["coverage_c"])   # main() extends this in place when --extra-c is given
GEOM_KS = sorted(set(PLANNED["fixed_k"] + [MP_K, 256] + VQ_KS))   # plain k-means on W rows (geometry + VQ init)
BASELINE_MAX_K = 4096
BLOCK_SIZE_TOK = 1024
EPS_LIST = (1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 6e-1, 9e-1)   # epsilon values for the mixture-normalised perplexity (proposal Section 4.2)
MIN_CTX = 32          # ignore the first positions of each block (little context)


# ============================================================================ loading
def load_model(device):
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device).eval()
    W = model.lm_head.weight.detach()
    assert tuple(W.shape) == (VOCAB_SIZE, D_MODEL), W.shape
    tied = W.data_ptr() == model.transformer.wte.weight.data_ptr()
    print(f"output matrix {tuple(W.shape)}, tied with input embeddings: {tied}, no output bias")
    return model, W


@torch.no_grad()
def collect_hidden(model, Wt, split, n_blocks, device, sanity=False):
    """Final-layer hidden states (after ln_f) and their next-token targets, from evenly spaced blocks of a split."""
    blocks = load_from_disk(str(BLOCK_DIR))[split]
    n_blocks = min(n_blocks, len(blocks))
    idx = np.unique(np.linspace(0, len(blocks) - 1, n_blocks).astype(int)).tolist()
    ids = torch.tensor(blocks.select(idx)["input_ids"], dtype=torch.long)
    Hs, ys = [], []
    for i in range(0, len(ids), 8):
        b = ids[i:i + 8].to(device)
        h = model.transformer(input_ids=b).last_hidden_state
        if sanity and i == 0:
            ref = model(input_ids=b[:1, :128]).logits
            print(f"sanity: max |logits diff| vs model.forward = {(ref - h[:1, :128] @ Wt.T).abs().max().item():.2e}")
        Hs.append(h[:, MIN_CTX:-1, :].reshape(-1, h.shape[-1]).cpu())     # position t predicts token t+1
        ys.append(b[:, MIN_CTX + 1:].reshape(-1).cpu())
    H, y = torch.cat(Hs), torch.cat(ys)
    print(f"{split}: {tuple(H.shape)} positions from {len(idx)} blocks")
    return H, y


# ============================================================================ Part A: geometry
def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def norm_analysis(W, counts, tok):
    norms = np.linalg.norm(W, axis=1)
    out = {"mean": norms.mean(), "std": norms.std(), "min": norms.min(), "median": np.median(norms),
           "max": norms.max(), "p1": np.percentile(norms, 1), "p99": np.percentile(norms, 99),
           "cv": norms.std() / norms.mean(),
           "largest_norm_tokens": [tok.convert_ids_to_tokens(int(i)) for i in np.argsort(-norms)[:15]],
           "smallest_norm_tokens": [tok.convert_ids_to_tokens(int(i)) for i in np.argsort(norms)[:15]]}
    if counts is not None:
        seen = counts > 0
        out["spearman_norm_vs_logfreq_seen"] = spearman(norms[seen], np.log(counts[seen]))
        if (~seen).any():
            out["mean_norm_unseen_tokens"] = norms[~seen].mean()
            out["mean_norm_seen_tokens"] = norms[seen].mean()
    return out, norms


def cosine_analysis(W, n=3000):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(W.shape[0], n, replace=False)
    mu = W.mean(0, keepdims=True)
    res, samples = {}, {}
    for name, M in (("raw", W), ("centred", W - mu)):
        X = F.normalize(torch.from_numpy(np.ascontiguousarray(M[idx])), dim=1)
        S = X @ X.T
        eye = torch.eye(n, dtype=torch.bool)
        off = S[~eye].numpy()
        nn = S.masked_fill(eye, -2).max(1).values.numpy()
        res[name] = {"mean": float(off.mean()), "std": float(off.std()),
                     "p1": float(np.percentile(off, 1)), "p50": float(np.percentile(off, 50)),
                     "p99": float(np.percentile(off, 99)),
                     "nearest_neighbour_mean": float(nn.mean()), "nearest_neighbour_median": float(np.median(nn))}
        samples[name] = np.random.default_rng(SEED).choice(off, 200_000, replace=False)
    res["mean_vector_norm_over_mean_row_norm"] = float(np.linalg.norm(mu) / np.linalg.norm(W, axis=1).mean())
    return res, samples


def spectrum_analysis(W):
    mu = W.mean(0, keepdims=True)
    _, S, Vh = torch.linalg.svd(torch.from_numpy(W - mu), full_matrices=False)
    ev = (S ** 2).numpy()
    evr = ev / ev.sum()
    cum = np.cumsum(evr)
    s_raw = torch.linalg.svdvals(torch.from_numpy(W)).numpy()
    res = {"effective_rank_participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()),
           "components_for_90pct": int(np.searchsorted(cum, 0.90) + 1),
           "components_for_99pct": int(np.searchsorted(cum, 0.99) + 1),
           "top1_component_share_centred": float(evr[0]),
           "top1_energy_share_uncentred": float(s_raw[0] ** 2 / (s_raw ** 2).sum())}
    return res, evr, S, Vh, mu


def random_matched_matrix(S, Vh, mu, n):
    """Gaussian matrix with the same mean and covariance as W: the 'no cluster structure' reference."""
    g = torch.Generator().manual_seed(SEED)
    Z = torch.randn(n, S.shape[0], generator=g)
    return ((Z * (S / np.sqrt(n - 1))) @ Vh).numpy() + mu


# ============================================================================ clustering helpers
def _fit_kmeans(X, k, niter=25, spherical=False):
    # max_points_per_centroid raised so faiss does NOT subsample (default 256/centroid would use only 4096 rows at k=16).
    km = faiss.Kmeans(X.shape[1], k, niter=niter, nredo=1, seed=SEED, verbose=False, spherical=spherical,
                      max_points_per_centroid=10 ** 7)
    km.train(X)
    return km


def get_kmeans(X, k):
    path = ART_DIR / "kmeans" / f"k{k}_seed{SEED}.npz"
    if path.exists():
        z = np.load(path)
        return z["centroids"], z["assign"]
    t = time.time()
    km = _fit_kmeans(X, k)
    C, a = km.centroids.copy(), km.index.search(X, 1)[1][:, 0].astype(np.int64)
    np.savez(path, centroids=C, assign=a)
    print(f"    k-means k={k}: {time.time() - t:.1f}s")
    return C, a


def cluster_stats(X, C, a, total_ss):
    diff = X - C[a]
    inertia = float(np.sum(diff * diff, dtype=np.float64))
    sizes = np.bincount(a, minlength=C.shape[0])
    return {"k": C.shape[0], "var_explained": 1 - inertia / total_ss, "mse_per_row": inertia / X.shape[0],
            "size_min": int(sizes.min()), "size_median": float(np.median(sizes)), "size_max": int(sizes.max()),
            "size_cv": float(sizes.std() / sizes.mean()), "max_size_frac_of_V": float(sizes.max() / X.shape[0]),
            "empty_clusters": int((sizes == 0).sum())}


def balanced_assign(S, cap, top_m=32):
    """Greedy capacity-constrained assignment: take (token, cluster) pairs by descending similarity, skip full
    clusters, then place leftovers in the best cluster with spare capacity. OWN APPROXIMATION of the 'balanced
    assignment step': check against the FlashHead paper before treating it as the reference method."""
    V, k = S.shape
    m = min(top_m, k)
    top = np.argpartition(-S, m - 1, axis=1)[:, :m]
    sc = np.take_along_axis(S, top, 1)
    order = np.argsort(-sc.ravel())
    tok_idx = np.repeat(np.arange(V), m)[order].tolist()
    cl_idx = top.ravel()[order].tolist()
    assign, load = [-1] * V, [0] * k
    for t, c in zip(tok_idx, cl_idx):
        if assign[t] < 0 and load[c] < cap:
            assign[t] = c
            load[c] += 1
    load_a = np.array(load)
    for t in [i for i, a in enumerate(assign) if a < 0]:
        c = int(np.where(load_a < cap, S[t], -np.inf).argmax())
        assign[t] = c
        load_a[c] += 1
    return np.array(assign, dtype=np.int64)


def balanced_spherical_kmeans(Xn, k, cap, init_C, iters=50, tol=1e-3):
    """Equal-capacity spherical k-means following the FlashHead description (Tranheden et al. 2026, Sec. 3.1).

    Each iteration: assign every token to its most similar centroid; for any cluster above capacity `cap`, evict its
    lowest-similarity members and reassign them greedily to the most similar centroid that still has a free slot; then
    recompute centroids as normalised means. The paper does not specify the initialisation (I warm-start from faiss
    spherical k-means) or the order in which evicted tokens are reassigned (I take the most confident first), and it
    runs up to 1000 iterations (I cap at `iters`). Returns (centroids, assignment, history of mean cosine)."""
    V, d = Xn.shape
    C = (init_C / np.linalg.norm(init_C, axis=1, keepdims=True)).astype(np.float32)
    prev, hist = None, []
    for _ in range(iters):
        S = Xn @ C.T
        a = S.argmax(1)
        best = S[np.arange(V), a]
        order = np.lexsort((-best, a))                      # by cluster, then most similar first
        sa = a[order]
        starts = np.searchsorted(sa, np.arange(k))
        rank = np.arange(V) - starts[sa]
        evicted = order[rank >= cap]
        a = a.copy()
        a[evicted] = -1
        free = cap - np.bincount(a[a >= 0], minlength=k)
        for t in evicted[np.argsort(-best[evicted])].tolist():
            c = int(np.where(free > 0, S[t], -np.inf).argmax())
            a[t] = c
            free[c] -= 1
        Csum = np.stack([np.bincount(a, weights=Xn[:, j], minlength=k) for j in range(d)], 1)
        nrm = np.linalg.norm(Csum, axis=1, keepdims=True)
        C = np.where(nrm > 1e-9, Csum / np.maximum(nrm, 1e-12), C).astype(np.float32)
        hist.append(float((Xn * C[a]).sum(1).mean()))
        changed = 1.0 if prev is None else float((a != prev).mean())
        prev = a
        if changed < tol:
            break
    return C, a, hist


def get_multiprobe_clustering(W, k, centre, method="post", iters=50):
    """Equal-capacity spherical clustering of the output-matrix rows for multi-probe retrieval.

    method="post":  faiss spherical k-means, then ONE greedy balancing pass (my first approximation).
    method="paper": balancing inside every k-means iteration, as described in the FlashHead paper.
    centre=True first subtracts the mean row mu. Token logits are h.w = h.mu + h.(w-mu) and h.mu is the same for
    every token, so removing mu changes no softmax but removes the shared anisotropic component from the geometry.
    (The paper does not centre; GPT-2's rows share a large mean component, so this is a documented adaptation.)
    Returns dict: normalised centroids (C_norm), mean-of-rows centroids (C_mean), balanced assignment, and the
    unbalanced assignment of the warm start for comparison."""
    tag = "centred" if centre else "raw"
    fname = (f"multiprobe_{tag}_spherical_balanced_k{k}_seed{SEED}.npz" if method == "post"
             else f"multiprobe_{tag}_paper_it{iters}_k{k}_seed{SEED}.npz")
    path = ART_DIR / "kmeans" / fname
    if path.exists():
        z = np.load(path)
        return {key: z[key] for key in z.files}
    t = time.time()
    base = (W - W.mean(0, keepdims=True) if centre else W).astype(np.float32)
    Xn = np.ascontiguousarray(base / np.linalg.norm(base, axis=1, keepdims=True), dtype=np.float32)
    km = _fit_kmeans(Xn, k, spherical=True)
    C0 = km.centroids / np.linalg.norm(km.centroids, axis=1, keepdims=True)
    S = Xn @ C0.T
    a_unbal = S.argmax(1).astype(np.int64)
    cap = int(np.ceil(W.shape[0] / k))
    if method == "post":
        a = balanced_assign(S, cap=cap)
        Cn = torch.zeros(k, W.shape[1]).index_add_(0, torch.from_numpy(a), torch.from_numpy(Xn)).numpy()
        C_norm = (Cn / np.maximum(np.linalg.norm(Cn, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    else:
        del S
        C_norm, a, hist = balanced_spherical_kmeans(Xn, k, cap, C0, iters=iters)
        a = a.astype(np.int64)
        print(f"    balanced spherical k-means: {len(hist)} iterations, mean cosine {hist[0]:.4f} -> {hist[-1]:.4f}")
    at = torch.from_numpy(a)
    cnt = np.bincount(a, minlength=k).clip(min=1)[:, None]
    C_mean = (torch.zeros(k, W.shape[1]).index_add_(0, at, torch.from_numpy(base)).numpy() / cnt).astype(np.float32)
    out = {"C_norm": C_norm, "C_mean": C_mean, "assign": a, "assign_unbalanced": a_unbal}
    np.savez(path, **out)
    print(f"    multi-probe clustering ({tag}, {method}) k={k}, capacity {cap}: {time.time() - t:.1f}s")
    return out


# ============================================================================ Part B: sweeps on real hidden states
def _mix_nll_sums(logits, mask, y):
    """Summed NLL of the gold tokens under the proposal's epsilon-mixture over active set `mask` (B,V bool),
    for each eps in EPS_LIST. Uses output_head.head_log_probs so analysis and heads share one definition."""
    masked = logits.masked_fill(~mask, float("-inf"))
    return {e: -head_log_probs(masked, True, e).gather(1, y[:, None]).sum() for e in EPS_LIST}


def _ppl_cols(mix_sums, full_sum, n):
    """Relative perplexity increase over the full softmax for each eps, plus the best eps."""
    full_mean = float(full_sum) / n
    inc = {e: math.exp(float(v) / n - full_mean) - 1.0 for e, v in mix_sums.items()}
    best = min(inc, key=inc.get)
    cols = {f"ppl_increase_eps{e:g}": v for e, v in inc.items()}
    cols.update({"ppl_increase_best": inc[best], "best_eps": best, "full_ppl": math.exp(full_mean)})
    return cols


@torch.no_grad()
def multiprobe_vq_eval(H, y, Wt, variants, vq_cl, bs=256):
    """Multi-probe variants (name -> (centroid scoring matrix, assignment, sizes)) and VQ-Logits on validation states."""
    dev, V = H.device, Wt.shape[0]
    kk = {n: v[0].shape[0] for n, v in variants.items()}
    caps = {n: v[3] for n, v in variants.items()}
    plists = {n: [p for p in ANALYSIS_PROBES if p < kk[n]] for n in variants}
    rec = {(n, p): {"hit": [], "mass": [], "scanned": [], "gold": []} for n in variants for p in plists[n]}
    vq = {K: {"r": [], "rmse": [], "kl": [], "hit": []} for K in VQ_KS}
    ent = []
    mix = {key: {e: torch.zeros((), device=dev) for e in EPS_LIST} for key in rec}
    full_sum = torch.zeros((), device=dev)
    for i in range(0, H.shape[0], bs):
        h = H[i:i + bs]
        yb = y[i:i + bs].to(dev)
        B = h.shape[0]
        logits = h @ Wt.T
        lp = torch.log_softmax(logits, -1)
        probs = lp.exp()
        top1 = logits.argmax(-1)
        ent.append(-(probs * lp).sum(-1).cpu())
        full_sum += -lp.gather(1, yb[:, None]).sum()

        for name, (Cs, am, sizes, cap) in variants.items():
            k, plist = kk[name], plists[name]
            top_c = (h @ Cs.T).topk(max(plist), -1).indices
            cmass = torch.zeros(B, k, device=dev).index_add_(1, am, probs)
            t_cl = am[top1].unsqueeze(1)
            for p in plist:
                sel = top_c[:, :p]
                rec[(name, p)]["hit"].append((sel == t_cl).any(-1).cpu())
                rec[(name, p)]["mass"].append(cmass.gather(1, sel).sum(-1).cpu())
                rec[(name, p)]["scanned"].append(sizes[sel].sum(-1).cpu())
                sel_mask = torch.zeros(B, k, dtype=torch.bool, device=dev).scatter_(1, sel, True)
                mask = sel_mask[:, am]
                rec[(name, p)]["gold"].append(mask.gather(1, yb[:, None]).squeeze(1).cpu())
                for e, v in _mix_nll_sums(logits, mask, yb).items():
                    mix[(name, p)][e] += v

        for K in VQ_KS:
            C, assign = vq_cl[K]
            cscore = h @ C.T
            approx = cscore[:, assign]
            lt, la = logits - logits.mean(-1, keepdim=True), approx - approx.mean(-1, keepdim=True)
            vq[K]["r"].append(((lt * la).sum(-1) / (lt.norm(dim=-1) * la.norm(dim=-1) + 1e-12)).cpu())
            vq[K]["rmse"].append(((approx - logits).pow(2).mean(-1).sqrt() / logits.std(-1)).cpu())
            vq[K]["kl"].append((probs * (lp - torch.log_softmax(approx, -1))).sum(-1).cpu())
            vq[K]["hit"].append((cscore.argmax(-1) == assign[top1]).cpu())

    cat = lambda xs: torch.cat(xs).float().numpy()
    mp_rows = []
    for (name, p), d in rec.items():
        sc = cat(d["scanned"])
        k, cap = kk[name], caps[name]
        recall = float(cat(d["hit"]).mean())
        mp_rows.append({"variant": name, "k": k, "cap": cap, "p": p, "chance_recall": p / k, "top1_recall": recall,
                        "gold_recall": cat(d["gold"]).mean(),
                        "lift_over_chance": recall / (p / k), "mass_mean": cat(d["mass"]).mean(),
                        "mass_p5": np.percentile(cat(d["mass"]), 5), "scanned_mean": sc.mean(),
                        # dense [k x cap] gather path: padded slots are computed too, so cost uses p * cap
                        "cost_frac": (k + p * cap) / V, "dot_product_reduction_x": V / (k + p * cap),
                        **_ppl_cols(mix[(name, p)], full_sum, H.shape[0])})
    vq_rows = []
    for K, d in vq.items():
        kl = cat(d["kl"])
        vq_rows.append({"K": K, "pearson_logits": cat(d["r"]).mean(), "rel_rmse": cat(d["rmse"]).mean(),
                        "kl_mean": kl.mean(), "kl_p95": np.percentile(kl, 95),
                        "top1_cluster_hit": cat(d["hit"]).mean(), "cost_frac": K / V})
    return pd.DataFrame(mp_rows), pd.DataFrame(vq_rows), {"entropy_nats_mean": float(cat(ent).mean()), "n_positions": int(H.shape[0])}


# ---- fixed clustering: centroids from a sample, counts from many more train blocks
def get_fixed_centroids(load_htr, n_fit):
    d = ART_DIR / "fixed_counts"
    d.mkdir(parents=True, exist_ok=True)
    cents, X = {}, None
    for k in FIXED_KS:
        path = d / f"centroids_k{k}_fit{n_fit}_seed{SEED}.npy"
        if path.exists():
            cents[k] = np.load(path)
            continue
        if X is None:
            X = np.ascontiguousarray(load_htr().numpy(), dtype=np.float32)
        cents[k] = _fit_kmeans(X, k).centroids.copy()
        np.save(path, cents[k])
        for stale in d.glob(f"counts_k{k}_stream*_fit{n_fit}_seed{SEED}.npy"):
            stale.unlink()                       # counts must match the centroids they were built with
    return cents


@torch.no_grad()
def get_fixed_counts(model, Wt, cents, n_stream, n_fit, dev, bs=8):
    """Per-cluster next-token counts over n_stream evenly spaced TRAIN blocks (proposal: the train split)."""
    d = ART_DIR / "fixed_counts"
    V = Wt.shape[0]
    paths = {k: d / f"counts_k{k}_stream{n_stream}_fit{n_fit}_seed{SEED}.npy" for k in cents}
    counts = {k: np.load(p) for k, p in paths.items() if p.exists()}
    todo = [k for k in cents if k not in counts]
    if todo:
        blocks = load_from_disk(str(BLOCK_DIR))["train"]
        idx = np.unique(np.linspace(0, len(blocks) - 1, min(n_stream, len(blocks))).astype(int)).tolist()
        print(f"    streaming {len(idx)} train blocks (~{len(idx) * BLOCK_SIZE_TOK / 1e6:.1f}M tokens) for k={todo}")
        Ct = {k: torch.from_numpy(cents[k]).to(dev) for k in todo}
        acc = {k: torch.zeros(k * V, dtype=torch.int64, device=dev) for k in todo}
        t0 = time.time()
        for j in range(0, len(idx), bs):
            ids = torch.tensor(blocks[idx[j:j + bs]]["input_ids"], dtype=torch.long, device=dev)
            h = model.transformer(input_ids=ids).last_hidden_state[:, MIN_CTX:-1, :].reshape(-1, Wt.shape[1])
            y = ids[:, MIN_CTX + 1:].reshape(-1)
            for k in todo:
                acc[k] += torch.bincount(torch.cdist(h, Ct[k]).argmin(1) * V + y, minlength=k * V)
            if (j // bs) % 100 == 0:
                done = min(j + bs, len(idx))
                print(f"      {done}/{len(idx)} blocks, {time.time() - t0:.0f}s elapsed")
        for k in todo:
            counts[k] = acc[k].view(k, V).cpu().numpy()
            np.save(paths[k], counts[k])
    return counts


@torch.no_grad()
def fixed_clustering_eval(Hva, yva, Wt, cents, counts, bs=256):
    """Amer-style fixed clustering: coverage-c active sets from train counts, evaluated on validation."""
    dev, V = Hva.device, Wt.shape[0]
    cfgs, a_val, seen, per_cluster = {}, {}, {}, {}
    for k in FIXED_KS:
        cnt = counts[k]
        order = np.argsort(-cnt, axis=1)
        sc = np.take_along_axis(cnt, order, 1)
        cum = np.cumsum(sc, 1) / np.maximum(sc.sum(1, keepdims=True), 1)
        a_val[k] = torch.cdist(Hva, torch.from_numpy(cents[k]).to(dev)).argmin(1)
        seen[k] = torch.from_numpy(cnt > 0).to(dev)
        per_cluster[k] = float(cnt.sum() / k)
        for c in FIXED_CS:
            n_c = (cum < c).sum(1) + 1
            member = np.zeros((k, V), dtype=bool)
            for j in range(k):
                member[j, order[j, :n_c[j]]] = True
            cfgs[(k, c)] = (torch.from_numpy(member).to(dev), torch.from_numpy(n_c).to(dev))

    acc = {key: {"gold": [], "top1": [], "mass": [], "active": [], "seen": []} for key in cfgs}
    mix = {key: {e: torch.zeros((), device=dev) for e in EPS_LIST} for key in cfgs}
    full_sum = torch.zeros((), device=dev)
    for i in range(0, Hva.shape[0], bs):
        h, y = Hva[i:i + bs], yva[i:i + bs].to(dev)
        logits = h @ Wt.T
        lp_full = torch.log_softmax(logits, -1)
        probs = lp_full.exp()
        top1 = logits.argmax(-1)
        full_sum += -lp_full.gather(1, y[:, None]).sum()
        for (k, c), (mem, n_c) in cfgs.items():
            a = a_val[k][i:i + bs]
            m = mem[a]
            acc[(k, c)]["gold"].append(m.gather(1, y[:, None]).squeeze(1).cpu())
            acc[(k, c)]["top1"].append(m.gather(1, top1[:, None]).squeeze(1).cpu())
            acc[(k, c)]["mass"].append((probs * m).sum(-1).cpu())
            acc[(k, c)]["active"].append(n_c[a].cpu())
            acc[(k, c)]["seen"].append(seen[k][a].gather(1, y[:, None]).squeeze(1).cpu())
            for e, v in _mix_nll_sums(logits, m, y).items():
                mix[(k, c)][e] += v
    cat = lambda xs: torch.cat(xs).float().numpy()
    rows = []
    for (k, c), d in acc.items():
        act = cat(d["active"])
        rows.append({"k": k, "c": c, "train_positions_per_cluster": per_cluster[k],
                     "gold_recall": cat(d["gold"]).mean(), "gold_ever_seen_in_cluster": cat(d["seen"]).mean(),
                     "full_argmax_in_set": cat(d["top1"]).mean(), "mass_in_set": cat(d["mass"]).mean(),
                     "active_mean": act.mean(), "active_p95": np.percentile(act, 95),
                     "active_frac_of_V": act.mean() / V, "cost_frac": (k + act.mean()) / V,
                     **_ppl_cols(mix[(k, c)], full_sum, Hva.shape[0])})
    return pd.DataFrame(rows)


# ============================================================================ step 5: confirmation
def sweep_check(fixed_df, mp_df, vq_df):
    L = ["SWEEP CONFIRMATION (base GPT-2 / Baseline A, validation hidden states; heuristic flags, not verdicts)", ""]

    L.append("Fixed clustering: hidden-state k-means, coverage-c active sets built from streamed TRAIN counts (validation)")
    for _, r in fixed_df.iterrows():
        L.append(f"  k={int(r.k):<4d} c={r.c:<6g} gold recall {r.gold_recall:.3f} (ceiling: gold seen in cluster {r.gold_ever_seen_in_cluster:.3f}) | "
                 f"argmax in set {r.full_argmax_in_set:.3f} | mass {r.mass_in_set:.3f} | "
                 f"active {r.active_mean:.0f} ({100 * r.active_frac_of_V:.1f}% of V) | cost {r.cost_frac:.3f} | ppl +{100 * r.ppl_increase_best:.0f}% (eps {r.best_eps:g}) | train pos/cluster {r.train_positions_per_cluster:,.0f}")
    piv = fixed_df.pivot(index="k", columns="c", values="active_mean")
    lo, hi = PLANNED["coverage_c"][0], PLANNED["coverage_c"][-1]
    if (piv[hi] / piv[lo]).max() < 1.3:
        L.append(f"  FLAG: active-set size barely changes between c={lo} and c={hi}, the c values may not be discriminative")
    if piv.iloc[0, 0] / piv.iloc[-1, 0] < 1.3:
        L.append("  FLAG: active-set size barely shrinks from the smallest to the largest k, the k sweep may not be informative")
    if fixed_df[fixed_df.c == hi].active_frac_of_V.max() > 0.5:
        L.append(f"  FLAG: at c={hi} some k gives an active set >50% of V, little saving expected there")
    gap = (fixed_df.c - fixed_df.gold_recall).max()
    if gap > 0.05:
        L.append(f"  FLAG: gold recall is up to {gap:.2f} below c. If the 'ceiling' column is also well below c, the train counts are too sparse: raise --n-stream-blocks")
    L.append("")

    L.append("Multi-probe variants (name encodes k, clustering method, rows, scoring; lift = recall / chance, chance = p/k; cost uses the padded dense [k x cap] gather)")
    for name in mp_df.variant.unique():
        L.append(f"  variant: {name}")
        g = mp_df[mp_df.variant == name]
        for _, r in g.iterrows():
            L.append(f"    p={int(r.p):<3d} top-1 recall {r.top1_recall:.3f} (lift {r.lift_over_chance:.1f}x) | gold recall {r.gold_recall:.3f} | mass {r.mass_mean:.3f} (p5 {r.mass_p5:.3f}) | "
                     f"cost {r.cost_frac:.3f} ({r.dot_product_reduction_x:.1f}x fewer dot products) | ppl +{100 * r.ppl_increase_best:.0f}% (eps {r.best_eps:g})")
        for tgt in (0.95, 0.99):
            ok = g[g.top1_recall >= tgt]
            L.append(f"    smallest p reaching top-1 recall >= {tgt}: {int(ok.p.min()) if len(ok) else 'not reached by the largest p tested'}")
    best = max(g.sort_values("p").top1_recall.iloc[-1] for _, g in mp_df.groupby("variant"))
    if best < 0.5:
        L.append("  FLAG: no variant exceeds 0.5 recall at the largest p tested. Centroid scoring is not recovering the argmax; check embedding_geometry.json "
                 "(mean cosine, mean-vector share) and the FlashHead paper's retrieval/scoring rule before concluding anything about multi-probe")
    L.append("")
    L.append("Quality gate (proposal Section 4.8): top-1 agreement = full argmax inside the active set; perplexity = mixture proxy at its best eps")
    cands = [(f"fixed k={int(r.k)} c={r.c:g}", r.full_argmax_in_set, r.ppl_increase_best, r.cost_frac) for _, r in fixed_df.iterrows()]
    cands += [(f"multi-probe {r.variant} p={int(r.p)}", r.top1_recall, r.ppl_increase_best, r.cost_frac) for _, r in mp_df.iterrows()]
    for label, thr_a, thr_p in (("Q (agreement >= 0.95, ppl increase <= 5%)", 0.95, 0.05), ("Q-strict (agreement >= 0.98, ppl increase <= 2%)", 0.98, 0.02)):
        ok = [c for c in cands if c[1] >= thr_a and c[2] <= thr_p]
        L.append(f"  {label}: " + (", ".join(f"{c[0]} (cost {c[3]:.3f})" for c in ok) if ok else "NO configuration passes"))
    for thr in (0.95, 0.98):
        ok1 = sorted([c for c in cands if c[1] >= thr], key=lambda c: c[3])[:6]
        L.append(f"  eps-free: configurations with top-1 agreement >= {thr}, cheapest first: " + (", ".join(f"{c[0]} (cost {c[3]:.3f}, ppl +{100 * c[2]:.0f}%)" for c in ok1) if ok1 else "none"))
    L.append(f"  best top-1 agreement seen {max(c[1] for c in cands):.3f}; lowest ppl increase seen {100 * min(c[2] for c in cands):.1f}%")
    L.append("  If the ppl gate fails everywhere while agreement passes somewhere, the mixture proxy is dominating: see the Section 7 fallback (gate on top-1 agreement and KL).")
    L.append("")

    L.append("VQ-Logits codebook initialisation (before fine-tuning)")
    for _, r in vq_df.iterrows():
        L.append(f"  K={int(r.K):<5d} logit Pearson r {r.pearson_logits:.4f} | rel. RMSE {r.rel_rmse:.3f} | "
                 f"KL(true||approx) mean {r.kl_mean:.4f} (p95 {r.kl_p95:.4f})")
    kl = vq_df.set_index("K").kl_mean
    ratio = kl.loc[VQ_KS[0]] / kl.loc[VQ_KS[-1]]
    L.append(f"  KL(K={VQ_KS[0]}) / KL(K={VQ_KS[-1]}) = {ratio:.2f}")
    if ratio < 1.15:
        L.append("  FLAG: K barely changes initialisation quality across the sweep (fine-tuning may still separate them)")
    return "\n".join(L)


# ============================================================================ plots
def plot_geometry(norms, counts, cos_samples, evr, path):
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    ax[0, 0].hist(norms, bins=100)
    ax[0, 0].set(xlabel="row norm ||w||", ylabel="tokens", title="Output embedding norms")
    if counts is not None:
        seen = counts > 0
        hb = ax[0, 1].hexbin(np.log10(counts[seen]), norms[seen], gridsize=60, bins="log", mincnt=1)
        fig.colorbar(hb, ax=ax[0, 1], label="log10 tokens")
    ax[0, 1].set(xlabel="log10 train count", ylabel="row norm", title="Norm vs token frequency (seen tokens)")
    ax[1, 0].hist(cos_samples["raw"], bins=200, histtype="step", density=True, label="raw rows")
    ax[1, 0].hist(cos_samples["centred"], bins=200, histtype="step", density=True, label="mean-centred rows")
    ax[1, 0].set(xlabel="pairwise cosine similarity", ylabel="density", title="Cosine structure (random pairs)")
    ax[1, 0].legend()
    cum = np.cumsum(evr)
    ax[1, 1].plot(np.arange(1, len(cum) + 1), cum)
    for q in (0.9, 0.99):
        ax[1, 1].axhline(q, color="gray", ls=":")
    ax[1, 1].set(xlabel="principal components (mean-centred)", ylabel="cumulative variance", title="Spectrum")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_clustering(km_df, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].semilogx(km_df.k, km_df.var_explained, "o-", label="GPT-2 output matrix")
    if "var_explained_random" in km_df:
        ax[0].semilogx(km_df.k, km_df.var_explained_random, "s--", label="covariance-matched random")
    for k in GEOM_KS:
        ax[0].axvline(k, color="gray", ls=":", lw=0.6)
    ax[0].set(xlabel="k (clusters)", ylabel="variance explained (1 - SSE/SST)", title="k-means (L2) on output-matrix rows")
    ax[0].set_xticks(km_df.k); ax[0].set_xticklabels(km_df.k, rotation=60); ax[0].legend()
    ax[1].loglog(km_df.k, km_df.max_size_frac_of_V, "o-", label="largest cluster / V")
    ax[1].loglog(km_df.k, 1 / km_df.k, "k--", label="perfectly balanced (1/k)")
    ax[1].set(xlabel="k", ylabel="fraction of vocabulary", title="Cluster balance (plain k-means)")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_sweeps(fixed_df, mp_df, vq_df, path):
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    for name, g in mp_df.groupby("variant", sort=False):
        ax[0, 0].plot(g.p, g.top1_recall, "o-", label=name)
        ax[0, 1].plot(g.cost_frac, g.mass_mean, "o-", label=f"multi-probe {name}")
    g0 = mp_df[mp_df.variant == mp_df.variant.iloc[0]]
    ax[0, 0].plot(g0.p, g0.chance_recall, "k--", label="chance (p/k)")
    ax[0, 0].set(xscale="log", xlabel="clusters probed p", ylabel="top-1 recall", title="Multi-probe: does the true argmax survive?")
    ax[0, 0].set_xticks(ANALYSIS_PROBES); ax[0, 0].set_xticklabels(ANALYSIS_PROBES); ax[0, 0].legend(fontsize=8)
    for k, g in fixed_df.groupby("k"):
        ax[0, 1].plot(g.cost_frac, g.mass_in_set, "s", label=f"fixed k={k} (c=.95/.99/.999)")
    ax[0, 1].set(xscale="log", xlabel="cost (dot products / V)", ylabel="mean softmax mass in active set", title="Mass captured vs cost")
    ax[0, 1].legend(fontsize=7)
    ax[1, 0].bar([str(k) for k in vq_df.K], vq_df.kl_mean)
    ax[1, 0].set(xlabel="codebook size K", ylabel="mean KL(true || approx)", title="VQ-Logits init quality (pre fine-tuning)")
    t = ax[1, 0].twinx(); t.plot([str(k) for k in vq_df.K], vq_df.pearson_logits, "ro-"); t.set_ylabel("logit Pearson r", color="r")
    for k, g in fixed_df.groupby("k"):
        ax[1, 1].plot(g.active_mean, g.gold_recall, "o-", label=f"k={k}")
        for _, r in g.iterrows():
            ax[1, 1].annotate(f"{r.c:g}", (r.active_mean, r.gold_recall), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[1, 1].set(xscale="log", xlabel="mean active-set size (tokens)", ylabel="gold-token recall",
                 title="Fixed clustering: recall vs active-set size (labels = c)"); ax[1, 1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-blocks", type=int, default=32)
    ap.add_argument("--n-train-blocks", type=int, default=200, help="train blocks used to FIT hidden-state centroids")
    ap.add_argument("--n-stream-blocks", type=int, default=10000,
                    help="train blocks streamed to build per-cluster counts (full train split is ~100k blocks)")
    ap.add_argument("--extra-fixed-k", type=int, nargs="*", default=[],
                    help="extra cluster counts for fixed clustering, analysis only (e.g. 256 512); each needs its own streaming pass")
    ap.add_argument("--extra-c", type=float, nargs="*", default=[],
                    help="extra coverage levels for fixed clustering, analysis only (e.g. 0.995); reuses cached counts, no new streaming")
    ap.add_argument("--mp-k", type=int, nargs="*", default=[MP_K],
                    help="multi-probe cluster counts. FlashHead-style small equal clusters for GPT-2: 1571 (b=32) 3142 (b=16) 6283 (b=8)")
    ap.add_argument("--mp-method", choices=["post", "paper"], default="post",
                    help="post = one balancing pass after k-means (first approximation); paper = balancing inside every iteration")
    ap.add_argument("--mp-iters", type=int, default=50, help="max iterations of the paper-style balanced k-means")
    ap.add_argument("--mp-raw", action="store_true", help="also evaluate un-centred rows when --mp-method paper")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ensure_dirs(); set_seed()
    FIXED_KS.extend(k for k in args.extra_fixed_k if k not in FIXED_KS)
    FIXED_CS.extend(c for c in args.extra_c if c not in FIXED_CS)
    FIXED_CS.sort()
    dev = args.device
    tok = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    model, Wt = load_model(dev)
    W = np.ascontiguousarray(Wt.cpu().numpy().astype(np.float32))
    cpath = ART_DIR / "token_counts_train.npy"
    counts = np.load(cpath) if cpath.exists() else None
    if counts is None:
        print("note: token_counts_train.npy missing, run prep_data.py first for frequency-related analysis")

    # ---- Part A: geometry of the output matrix rows
    print("\n[A1] norms"); norm_res, norms = norm_analysis(W, counts, tok); print(norm_res)
    print("\n[A2] cosine structure"); cos_res, cos_samples = cosine_analysis(W); print(cos_res)
    print("\n[A3] spectrum"); spec_res, evr, S, Vh, mu = spectrum_analysis(W); print(spec_res)
    save_json({"norms": norm_res, "cosine": cos_res, "spectrum": spec_res}, ART_DIR / "embedding_geometry.json")
    plot_geometry(norms, counts, cos_samples, evr, FIG_DIR / "embedding_geometry.png")

    print("\n[A4] plain k-means on output-matrix rows, k =", GEOM_KS, "(geometry; also the VQ-Logits initialisation)")
    total_ss = float(np.sum((W - mu) ** 2, dtype=np.float64))
    Wr = None if args.skip_baseline else random_matched_matrix(S, Vh, mu, W.shape[0]).astype(np.float32)
    rows, clusterings = [], {}
    for k in GEOM_KS:
        C, a = get_kmeans(W, k)
        clusterings[k] = (C, a)
        row = cluster_stats(W, C, a, total_ss)
        if Wr is not None and k <= BASELINE_MAX_K:
            km = _fit_kmeans(Wr, k)
            ar = km.index.search(Wr, 1)[1][:, 0].astype(np.int64)
            row["var_explained_random"] = cluster_stats(Wr, km.centroids, ar, float(np.sum((Wr - Wr.mean(0)) ** 2, dtype=np.float64)))["var_explained"]
        rows.append(row)
    km_df = pd.DataFrame(rows)
    km_df["gain_per_doubling"] = km_df.var_explained.diff()
    km_df.to_csv(ART_DIR / "kmeans_summary.csv", index=False)
    print(km_df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    plot_clustering(km_df, FIG_DIR / "kmeans_quality.png")

    # ---- Part B: planned sweeps on real hidden states
    print(f"\n[B1] multi-probe clusterings: k={args.mp_k}, method={args.mp_method}")
    variants = {}
    for k_mp in args.mp_k:
        cap = int(np.ceil(VOCAB_SIZE / k_mp))
        for centre in (False, True):
            if not centre and not (args.mp_method == "post" or args.mp_raw):
                continue
            d_ = get_multiprobe_clustering(W, k_mp, centre, args.mp_method, args.mp_iters)
            tag = "centred" if centre else "raw"
            sz, sz_u = np.bincount(d_["assign"], minlength=k_mp), np.bincount(d_["assign_unbalanced"], minlength=k_mp)
            print(f"  k={k_mp} {tag}: balanced sizes min {sz.min()} max {sz.max()} (capacity {cap}) | unbalanced spherical min {sz_u.min()} max {sz_u.max()}")
            a_t = torch.from_numpy(d_["assign"]).to(dev)
            sizes_t = torch.bincount(a_t, minlength=k_mp)
            scorings = {"norm": d_["C_norm"]} if not centre else {"norm": d_["C_norm"], "mean": d_["C_mean"]}
            for sname, C in scorings.items():
                variants[f"k{k_mp}_{args.mp_method}_{tag}_rows/{sname}_centroid"] = (torch.from_numpy(C).to(dev), a_t, sizes_t, cap)

    print("\n[B2] validation hidden states")
    Hva, yva = collect_hidden(model, Wt, "validation", args.n_blocks, dev, sanity=True)
    Hva = Hva.to(dev); Wd = Wt.to(dev)

    print("\n[B3] multi-probe variants and VQ-Logits")
    vq_cl = {K: (torch.from_numpy(clusterings[K][0]).to(dev), torch.from_numpy(clusterings[K][1]).to(dev)) for K in VQ_KS}
    mp_df, vq_df, ctx = multiprobe_vq_eval(Hva, yva, Wd, variants, vq_cl)

    print("\n[B4] fixed clustering (hidden-state centroids, counts streamed from train)")
    cents = get_fixed_centroids(lambda: collect_hidden(model, Wt, "train", args.n_train_blocks, dev)[0], args.n_train_blocks)
    counts_k = get_fixed_counts(model, Wt, cents, args.n_stream_blocks, args.n_train_blocks, dev)
    fixed_df = fixed_clustering_eval(Hva, yva, Wd, cents, counts_k)

    mp_df.to_csv(ART_DIR / "sweep_multiprobe.csv", index=False)
    mp_tag = f"{args.mp_method}_k{'-'.join(map(str, args.mp_k))}"
    mp_df.to_csv(ART_DIR / f"sweep_multiprobe_{mp_tag}.csv", index=False)
    vq_df.to_csv(ART_DIR / "sweep_vq.csv", index=False)
    fixed_df.to_csv(ART_DIR / "sweep_fixed_clustering.csv", index=False)
    save_json(ctx, ART_DIR / "sweep_context.json")
    plot_sweeps(fixed_df, mp_df, vq_df, FIG_DIR / "sweeps.png")

    report = sweep_check(fixed_df, mp_df, vq_df)
    (ART_DIR / "sweep_confirmation.txt").write_text(report, encoding="utf-8")
    (ART_DIR / f"sweep_confirmation_{mp_tag}.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print("\ncontext:", ctx)
    print("Done. See artifacts/ and figures/.")


if __name__ == "__main__":
    main()