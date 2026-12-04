"""Analyse an energy session folder written by run_energy.py (proposal Sections 4.6-4.7, guide Phase 2 steps 6-7).

Summary (always):
  per configuration: repeats averaged per prompt first (prompt = unit of analysis), then mean, SD, 95% CI over
  prompts; J/token, J per 1,000 tokens, kWh per 1,000 tokens, ms/token, peak extra memory, determinism.
  paired comparison with the reference configuration (default A): mean difference, %, 95% CI, Cohen's dz,
  paired t and Wilcoxon signed-rank p-values, Holm-corrected across the comparisons in this folder.

Noise check (--noise; run the reference configuration alone with >= 6 repeats, the guide says 10):
  within-prompt run-to-run SD (pooled), noise threshold, drift over the session, and for r = 1..R repeats:
  CI half-width of the reference mean and the minimum detectable paired difference (MDD) at the Holm-worst-case
  alpha (0.05 / --n-comparisons) and --power. Recommends the repeat count (repeat rule) and writes
  noise_threshold.json, which is the pre-set value to freeze in the analysis plan.

  python analyse_energy.py artifacts/runs/<gpu>/energy_noise --noise --n-comparisons 28
  python analyse_energy.py artifacts/runs/<gpu>/energy_baselines
"""
from __future__ import annotations

import argparse
import datetime
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import save_json

METRICS = {"raw": "energy_counter_J", "idle_adj": "energy_idle_adjusted_J", "sampled": "energy_sampled_J"}


def t_ci(x: np.ndarray, conf=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, float("nan"), float("nan")
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return m, m - h, m + h


class _Fit:
    def __init__(self, slope, pvalue):
        self.slope, self.pvalue = slope, pvalue


def _ols(x, y) -> _Fit:
    """Least-squares slope and its two-sided p-value (scipy.stats.linregress crashes in the Windows env)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    xc = x - x.mean()
    b = (xc * (y - y.mean())).sum() / (xc ** 2).sum()
    resid = y - y.mean() - b * xc
    se = math.sqrt((resid ** 2).sum() / (n - 2) / (xc ** 2).sum()) if n > 2 else float("nan")
    p = 2 * stats.t.sf(abs(b / se), n - 2) if se > 0 else float("nan")
    return _Fit(b, p)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def per_prompt(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """prompt x config table of per-prompt means (repeats averaged first), in J per 1,000 tokens."""
    d = df.assign(v=df[col] * 1000.0 / df["n_new_tokens"])
    return d.pivot_table(index="prompt", columns="config", values="v", aggfunc="mean")


def summarise(df: pd.DataFrame, reference: str, metric: str) -> dict:
    col = METRICS[metric]
    if df[col].isna().all():
        return {}
    pp = per_prompt(df, col)
    rows = {}
    for c in pp.columns:
        x = pp[c].dropna().values
        m, lo, hi = t_ci(x)
        sub = df[df.config == c]
        rows[c] = {"prompts": len(x), "repeats": int(sub.groupby("prompt").size().max()),
                   "J_per_1000_tokens_mean": m, "sd": float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"),
                   "ci95_low": lo, "ci95_high": hi, "J_per_token_mean": m / 1000.0, "kWh_per_1000_tokens": m / 3.6e6,
                   "ms_per_token_mean": float(sub["ms_per_token"].mean()),
                   "peak_mem_extra_MB_max": float(sub["peak_mem_extra_MB"].max()),
                   "deterministic": bool((sub.groupby("prompt")["tokens_sha1"].nunique() == 1).all())}
    comps = []
    if reference in pp.columns:
        for c in pp.columns:
            if c == reference:
                continue
            both = pp[[reference, c]].dropna()
            d = (both[c] - both[reference]).values
            if len(d) < 3:
                continue
            m, lo, hi = t_ci(d)
            ref_mean = both[reference].mean()
            sd = d.std(ddof=1)
            p_t = stats.ttest_rel(both[c], both[reference]).pvalue
            p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            p_norm = stats.shapiro(d).pvalue if len(d) >= 3 else float("nan")
            comps.append({"config": c, "vs": reference, "n_prompts": len(d), "mean_diff_J_per_1000": m,
                          "ci95_low": lo, "ci95_high": hi, "pct_diff": 100 * m / ref_mean,
                          "pct_ci95_low": 100 * lo / ref_mean, "pct_ci95_high": 100 * hi / ref_mean,
                          "cohens_dz": m / sd if sd > 0 else float("nan"), "p_paired_t": p_t, "p_wilcoxon": p_w,
                          "shapiro_p_of_diffs": p_norm,
                          "test_used": "wilcoxon" if p_norm < 0.05 else "paired_t"})
        if comps:
            chosen = [c["p_wilcoxon"] if c["test_used"] == "wilcoxon" else c["p_paired_t"] for c in comps]
            for c, p in zip(comps, holm(chosen)):
                c["p_holm"] = p
    return {"per_config": rows, "paired_vs_reference": comps}


def noise_check(df: pd.DataFrame, reference: str, metric: str, n_comparisons: int, power: float,
                target_ci_pct: float, min_repeats: int) -> dict:
    col = METRICS[metric]
    d = df[df.config == reference].copy()
    d["v"] = d[col] * 1000.0 / d["n_new_tokens"]                      # J per 1,000 tokens
    E = d.pivot_table(index="prompt", columns="repeat", values="v", aggfunc="mean").dropna()
    n, R = E.shape
    if R < 2:
        raise SystemExit("noise check needs >= 2 repeats per prompt (the guide uses 10)")
    grand = E.values.mean()
    s_w = math.sqrt(E.var(axis=1, ddof=1).mean())                      # pooled within-prompt SD
    s_b = E.mean(axis=1).std(ddof=1)                                   # between-prompt SD of prompt means
    cv_w = s_w / grand
    # drift: residual (run - its prompt mean) against run order
    d = d.merge(E.mean(axis=1).rename("pm"), left_on="prompt", right_index=True)
    resid = (d["v"] - d["pm"]) / grand
    slope = _ols(d["order"].values, resid.values) if d["order"].nunique() > 2 else None
    span = d["order"].max() - d["order"].min()
    alpha = 0.05 / max(1, n_comparisons)
    tq = stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)
    table = []
    for r in range(1, R + 1):
        pm = E.iloc[:, :r].mean(axis=1).values
        m, lo, hi = t_ci(pm)
        sd_diff = math.sqrt(2.0 * s_w ** 2 / r)                        # paired diff SD between two configs, r repeats each
        mdd = tq * sd_diff / math.sqrt(n)
        table.append({"repeats": r, "ci95_halfwidth_pct": 100 * (hi - m) / m, "mdd_J_per_1000": mdd,
                      "mdd_pct": 100 * mdd / grand})
    # empirical split-half check of the paired-difference SD (two halves of the same config: true difference 0)
    split = None
    if R >= 4:
        h = R // 2
        diff = E.iloc[:, :h].mean(axis=1) - E.iloc[:, h:2 * h].mean(axis=1)
        split = {"repeats_per_half": h, "sd_diff_observed": float(diff.std(ddof=1)),
                 "sd_diff_predicted": math.sqrt(2 * s_w ** 2 / h), "mean_diff_pct": float(100 * diff.mean() / grand)}
    ok = [t["repeats"] for t in table if t["ci95_halfwidth_pct"] <= target_ci_pct and t["repeats"] >= min_repeats]
    rec = ok[0] if ok else None
    chosen = next(t for t in table if t["repeats"] == (rec or R))
    return {
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "reference_config": reference, "metric": col, "prompts": n, "repeats": R,
        "mean_J_per_1000_tokens": grand, "within_prompt_sd": s_w, "between_prompt_sd": float(s_b),
        "within_prompt_cv_pct": 100 * cv_w,
        "noise_threshold_pct": 100 * 1.96 * cv_w,
        "noise_threshold_definition": "1.96 x pooled within-prompt CV: 95% band of a single run around its prompt mean",
        "drift_pct_over_session": None if slope is None else 100 * slope.slope * span,
        "session_minutes": float(d["duration_s"].sum() / 60),
        "drift_p": None if slope is None else slope.pvalue,
        "alpha_per_comparison": alpha, "n_comparisons": n_comparisons, "power": power,
        "target_ci_halfwidth_pct": target_ci_pct, "min_repeats": min_repeats,
        "by_repeats": table, "split_half_check": split,
        "recommended_repeats": rec,
        "repeat_rule": (f"use {rec} repeats per prompt and configuration" if rec else
                        f"target CI half-width {target_ci_pct}% not reached with {R} repeats: use the run budget "
                        f"maximum and report the achieved width"),
        "mdd_pct_at_recommended": chosen["mdd_pct"],
        "tie_rule": "differences smaller than the MDD (or not significant after Holm) are reported as ties",
    }


def fmt(x, nd=2):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--reference", default="A")
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--metric", default="raw", choices=list(METRICS),
                    help="raw counter energy (default), idle-adjusted, or sampled-power energy")
    ap.add_argument("--n-comparisons", type=int, default=28, help="planned comparisons (sets the Holm worst-case alpha)")
    ap.add_argument("--power", type=float, default=0.8)
    ap.add_argument("--target-ci-pct", type=float, default=1.0, help="pre-set CI half-width for the repeat rule (%%)")
    ap.add_argument("--min-repeats", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.folder / "runs.csv")
    out = {"folder": str(args.folder), "runs": len(df), "sessions": sorted(df["session"].astype(str).unique())}
    for metric in ("raw", "idle_adj", "sampled"):
        out[metric] = summarise(df, args.reference, metric)
    save_json(out, args.folder / "summary.json")

    s = out[args.metric]
    print(f"{len(df)} runs | metric {METRICS[args.metric]} | J per 1,000 generated tokens (prompt = unit)")
    for c, r in s.get("per_config", {}).items():
        print(f"  {c:>4}: {fmt(r['J_per_1000_tokens_mean'], 1)} J  (SD {fmt(r['sd'], 1)}, 95% CI "
              f"{fmt(r['ci95_low'], 1)}-{fmt(r['ci95_high'], 1)})  {fmt(r['ms_per_token_mean'])} ms/token  "
              f"n={r['prompts']}x{r['repeats']}  deterministic={r['deterministic']}")
    for c in s.get("paired_vs_reference", []):
        print(f"  {c['config']} vs {c['vs']}: {fmt(c['pct_diff'])}% (95% CI {fmt(c['pct_ci95_low'])} to "
              f"{fmt(c['pct_ci95_high'])}%), dz {fmt(c['cohens_dz'])}, {c['test_used']} p_holm {fmt(c.get('p_holm'), 4)}")

    if args.noise:
        nz = noise_check(df, args.reference, args.metric, args.n_comparisons, args.power, args.target_ci_pct,
                         args.min_repeats)
        save_json(nz, args.folder / "noise_threshold.json")
        print(f"\nnoise check ({nz['prompts']} prompts x {nz['repeats']} repeats of {args.reference}):")
        print(f"  mean {fmt(nz['mean_J_per_1000_tokens'], 1)} J/1000 tok, within-prompt CV {fmt(nz['within_prompt_cv_pct'])}%"
              f" -> noise threshold {fmt(nz['noise_threshold_pct'])}%")
        print(f"  drift {fmt(nz['drift_pct_over_session'])}% from first to last run over {fmt(nz['session_minutes'], 0)} min"
              f" (p={fmt(nz['drift_p'], 3)})")
        for t in nz["by_repeats"]:
            print(f"  r={t['repeats']:>2}: CI half-width {fmt(t['ci95_halfwidth_pct'])}%, MDD {fmt(t['mdd_pct'])}%")
        if nz["split_half_check"]:
            sh = nz["split_half_check"]
            print(f"  split-half SD of paired diff: observed {fmt(sh['sd_diff_observed'], 2)}, "
                  f"predicted {fmt(sh['sd_diff_predicted'], 2)} J/1000 tok")
        print(f"  repeat rule: {nz['repeat_rule']} (MDD {fmt(nz['mdd_pct_at_recommended'])}%)")
        print(f"  -> {args.folder / 'noise_threshold.json'}")


if __name__ == "__main__":
    main()
