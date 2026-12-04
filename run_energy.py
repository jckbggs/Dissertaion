"""End-to-end GPU energy benchmark for the generation workload (proposal Section 4.6, guide Phase 2 steps 3, 6, 7).

One measurement = one prompt, one configuration: 16-token prompt -> 1,000 greedy new tokens, batch size 1, measured
with the NVML energy counter (primary) and integrated power samples (secondary).

Session protocol:
  1. record device info and run metadata; refuse to start if other processes are on the GPU (unless --allow-shared)
  2. idle power measured before any work (--idle-seconds), and again at the end as a drift check
  3. warm-up: --warmup-seconds of generation (every configuration) so clocks/temperature settle; not recorded
  4. measured runs, interleaved: for each repeat, the prompt order is shuffled, and for each prompt the
     configuration order is shuffled (seeded), so drift is spread across configurations
  5. every run is appended to runs.csv immediately, so an interrupted session can be resumed (--resume)

Results go to artifacts/runs/<gpu>/energy_<tag>/ so different hardware is never mixed.

Examples:
  python run_energy.py --configs A --repeats 10 --tag noise          # noise check (Phase 2 step 6)
  python run_energy.py --configs A B --repeats 5 --tag baselines     # baselines (step 4)
  python run_energy.py --configs A B --prompts 2 --repeats 1 --new-tokens 100 --idle-seconds 5 \
         --warmup-seconds 5 --tag smoke                              # smoke test
Then: python analyse_energy.py artifacts/runs/<gpu>/energy_<tag> [--noise]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import time

import numpy as np
import torch

from config import GEN_TOKENS, RUNS_DIR, SEED, gpu_slug, run_metadata, save_json, set_seed
from energy import GpuEnergyMeter
from eval_harness import DTYPES, build_config, generate, load_prompts, tokens_sha

FIELDS = ["session", "order", "repeat", "prompt", "config", "n_new_tokens", "duration_s", "energy_counter_J",
          "energy_sampled_J", "idle_power_W", "energy_idle_adjusted_J", "J_per_token", "J_per_token_idle_adj",
          "ms_per_token", "mean_sampled_power_W", "n_power_samples", "temp_start_C", "temp_end_C",
          "sm_clock_min_MHz", "sm_clock_max_MHz", "throttle_reasons_seen", "peak_mem_extra_MB", "tokens_sha1"]


def static_bytes(cfg) -> int:
    """Parameter bytes of the backbone plus any head buffers not shared with it (memory overhead column)."""
    n = sum(p.numel() * p.element_size() for p in cfg.model.parameters())
    if cfg.head is not None:
        shared = {cfg.model.lm_head.weight.data_ptr()}
        for t in vars(cfg.head).values():
            if torch.is_tensor(t) and t.data_ptr() not in shared:
                n += t.numel() * t.element_size()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--prompts", type=int, default=None, help="use only the first N prompts (smoke tests)")
    ap.add_argument("--new-tokens", type=int, default=GEN_TOKENS)
    ap.add_argument("--dtype", default="fp16", choices=list(DTYPES))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--idle-seconds", type=float, default=60)
    ap.add_argument("--idle-settle", type=float, default=20, help="wait before measuring idle (s)")
    ap.add_argument("--warmup-seconds", type=float, default=120)
    ap.add_argument("--sample-interval", type=float, default=0.02, help="power sampling period (s)")
    ap.add_argument("--lock-sm-clock", type=int, default=None,
                    help="try to lock the SM clock (MHz) via NVML; needs root. Prefer nvidia-smi -lgc in the job")
    ap.add_argument("--allow-shared", action="store_true", help="run even if other processes use the GPU")
    ap.add_argument("--resume", action="store_true", help="skip runs already in runs.csv")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    set_seed(args.seed)

    out = RUNS_DIR / gpu_slug() / f"energy_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "runs.csv"
    if csv_path.exists() and not args.resume:
        raise SystemExit(f"{csv_path} exists; use --resume to continue it or a new --tag")

    dtype = DTYPES[args.dtype]
    meter = GpuEnergyMeter(sample_interval_s=args.sample_interval)
    dev_info = meter.device_info()
    print("GPU:", dev_info["name"], "| energy counter:", dev_info["energy_counter_supported"],
          "| instant power:", dev_info["instant_power_field_supported"])
    if not dev_info["energy_counter_supported"]:
        print("WARNING: no cumulative energy counter; only the sampled-power (secondary) energy will be recorded")
    if dev_info["other_processes_on_gpu"] and not args.allow_shared:
        print(f"WARNING: {dev_info['other_processes_on_gpu']} other process(es) on the GPU. Reported numbers need an "
              f"isolated GPU; continuing only because this may be a desktop session. Use --allow-shared to silence.")
    clocks_locked = meter.try_lock_clocks(args.lock_sm_clock) if args.lock_sm_clock else False

    prompts = load_prompts()
    plist = prompts["prompts"][: args.prompts] if args.prompts else prompts["prompts"]
    cfgs = {name: build_config(name, dtype=dtype) for name in args.configs}
    for c in cfgs.values():
        if c.head is not None:
            c.head.check_outputs = False             # validation adds host syncs; not part of the method

    done = set()
    if args.resume and csv_path.exists():
        with open(csv_path, newline="") as f:
            done = {(int(r["repeat"]), int(r["prompt"]), r["config"]) for r in csv.DictReader(f)}
        print(f"resuming: {len(done)} runs already recorded")

    # schedule: seeded, interleaved
    rng = np.random.default_rng(args.seed)
    schedule = []
    for r in range(args.repeats):
        for pi in rng.permutation(len(plist)):
            for name in rng.permutation(list(cfgs)):
                schedule.append((r, int(plist[pi]["id"]), str(name), int(pi)))
    todo = [s for s in schedule if (s[0], s[1], s[2]) not in done]

    session = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {"session": session, "args": vars(args), "device": dev_info, "run": run_metadata(),
            "clocks_locked_by_script": clocks_locked, "prompts_sha256": prompts["sha256_token_ids"],
            "configs": {n: {"backbone": c.backbone, "head": None if c.head is None else c.head.describe(),
                            "eps": c.eps, "static_MB": static_bytes(c) / 2**20} for n, c in cfgs.items()},
            "schedule_len": len(schedule), "todo": len(todo)}

    # 1. idle
    print(f"measuring idle power for {args.idle_seconds:.0f}s ...")
    torch.cuda.empty_cache()
    idle = meter.measure_idle(args.idle_seconds, settle_s=args.idle_settle)
    meta["idle_start"] = idle
    print(f"  idle {idle['idle_power_W']:.1f} W at {idle['temperature_C']} C")

    # 2. warm-up (all configurations, rotating prompts)
    t_end, k = time.time() + args.warmup_seconds, 0
    warm_tokens = min(args.new_tokens, 200)
    while time.time() < t_end or k < len(cfgs):
        name = list(cfgs)[k % len(cfgs)]
        generate(cfgs[name], plist[k % len(plist)]["token_ids"], n_new=warm_tokens)
        k += 1
    torch.cuda.synchronize()
    meta["warmup_generations"] = k
    print(f"warm-up done ({k} generations of {warm_tokens} tokens)")
    save_json(meta, out / f"session_{session}.json")

    # 3. measured runs
    new_file = not csv_path.exists()
    shas = {}
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        t_start = time.time()
        for i, (r, pid, name, pi) in enumerate(todo):
            cfg = cfgs[name]
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            with meter.measure() as m:
                toks = generate(cfg, plist[pi]["token_ids"], n_new=args.new_tokens)
            peak_extra = (torch.cuda.max_memory_allocated() - base_mem) / 2**20
            sha = tokens_sha(toks)
            shas.setdefault((name, pid), set()).add(sha)
            e_adj = m.idle_adjusted(idle["idle_power_W"])
            n = args.new_tokens
            w.writerow({
                "session": session, "order": i, "repeat": r, "prompt": pid, "config": name, "n_new_tokens": n,
                "duration_s": m.duration_s, "energy_counter_J": m.energy_counter_J,
                "energy_sampled_J": m.energy_sampled_J, "idle_power_W": idle["idle_power_W"],
                "energy_idle_adjusted_J": e_adj,
                "J_per_token": None if m.energy_counter_J is None else m.energy_counter_J / n,
                "J_per_token_idle_adj": None if e_adj is None else e_adj / n,
                "ms_per_token": 1000 * m.duration_s / n, "mean_sampled_power_W": m.mean_sampled_power_W,
                "n_power_samples": m.n_power_samples, "temp_start_C": m.start.get("temperature_C"),
                "temp_end_C": m.end.get("temperature_C"), "sm_clock_min_MHz": m.sm_clock_min_MHz,
                "sm_clock_max_MHz": m.sm_clock_max_MHz, "throttle_reasons_seen": m.throttle_reasons_seen,
                "peak_mem_extra_MB": peak_extra, "tokens_sha1": sha})
            f.flush()
            if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(todo):
                el = time.time() - t_start
                eta = el / (i + 1) * (len(todo) - i - 1)
                print(f"  [{i + 1}/{len(todo)}] {name} prompt {pid} rep {r}: {m.energy_counter_J or float('nan'):.1f} J, "
                      f"{1000 * m.duration_s / n:.2f} ms/token, {m.end.get('temperature_C')} C | ETA {eta / 60:.0f} min")

    # 4. end-of-session idle (drift check) and determinism check
    meta["idle_end"] = meter.measure_idle(min(args.idle_seconds, 30), settle_s=args.idle_settle)
    meta["nondeterministic_outputs"] = [f"{n}/prompt{p}" for (n, p), s in shas.items() if len(s) > 1]
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    if clocks_locked:
        meter.try_reset_clocks()
    save_json(meta, out / f"session_{session}.json")
    print(f"idle at end {meta['idle_end']['idle_power_W']:.1f} W (start {idle['idle_power_W']:.1f} W)")
    if meta["nondeterministic_outputs"]:
        print("WARNING: generated tokens differed between repeats for", meta["nondeterministic_outputs"][:10])
    print(f"done -> {csv_path}")


if __name__ == "__main__":
    main()
