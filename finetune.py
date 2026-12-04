"""Baseline C: GPT-2 Small fine-tuned on the WikiText-103 train split, full softmax (guide Phase 2 step 4).

Baseline C is a control, not a competitor: it separates the effect of fine-tuning (domain adaptation) from the effect
of the VQ-Logits codebook, and it is the backbone for the controlled comparison. Embeddings stay tied.

Training: non-overlapping 1,024-token train blocks, shuffled each epoch (seeded); AdamW, linear warm-up then linear
decay; bf16 autocast where supported (A100, RTX 30xx), else fp16 with loss scaling. Validation loss on all validation
blocks every --eval-every optimiser steps; the best checkpoint (lowest validation loss) is kept in
checkpoints/baseline_c/best, and training stops early after --patience evaluations without improvement.
Deployment cost (RQ2): wall-clock time and GPU energy (NVML counter) are logged in train_log.json.
--resume continues from checkpoints/baseline_c/last after an interrupted job.

  python finetune.py                                    # A100 defaults: batch 16 x accum 2 = 32 sequences/step
  python finetune.py --batch-size 4 --grad-accum 8 --grad-checkpointing   # 6 GB GPU
  python finetune.py --max-steps 20 --eval-every 10 --eval-blocks 16 --out checkpoints/smoke_c   # smoke test
Then evaluate: python eval_harness.py --ppl --configs C
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup

from config import BLOCK_DIR, CKPT_DIR, MODEL_NAME, SEED, run_metadata, save_json, set_seed
from energy import GpuEnergyMeter


def load_blocks(split: str) -> torch.Tensor:
    ds = load_from_disk(str(BLOCK_DIR))[split].with_format("numpy")
    arr = np.stack(ds["input_ids"]).astype(np.int32) if ds.num_rows else np.zeros((0, 1024), np.int32)
    return torch.from_numpy(arr)


@torch.no_grad()
def evaluate(model, blocks, batch_size, amp_dtype, device) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(blocks), batch_size):
        b = blocks[i:i + batch_size].long().to(device)
        with torch.autocast("cuda", dtype=amp_dtype):
            loss = model(input_ids=b, labels=b).loss
        k = b.numel() - b.shape[0]                       # predicted positions
        tot += loss.float().item() * k
        n += k
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=CKPT_DIR / "baseline_c")
    ap.add_argument("--epochs", type=float, default=2.0, help="upper bound (proposal: up to 2 epochs)")
    ap.add_argument("--max-steps", type=int, default=None, help="cap optimiser steps (smoke tests)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500, help="optimiser steps between validation evaluations")
    ap.add_argument("--eval-blocks", type=int, default=None, help="limit validation blocks (smoke tests)")
    ap.add_argument("--patience", type=int, default=4, help="evaluations without improvement before stopping")
    ap.add_argument("--grad-checkpointing", action="store_true", help="saves memory on small GPUs")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    set_seed(args.seed)
    device = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train_log.json"

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    train, val = load_blocks("train"), load_blocks("validation")
    if args.eval_blocks:
        val = val[: args.eval_blocks]
    seqs_per_step = args.batch_size * args.grad_accum
    steps_per_epoch = len(train) // seqs_per_step
    total_steps = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME, dtype=torch.float32).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
                            fused=True)
    sched = get_linear_schedule_with_warmup(opt, args.warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    meter = GpuEnergyMeter(sample_interval_s=0.5)
    log = {"args": {k: str(v) for k, v in vars(args).items()}, "meta": run_metadata(), "device": meter.device_info(),
           "amp_dtype": str(amp_dtype), "train_blocks": len(train), "val_blocks": len(val),
           "steps_per_epoch": steps_per_epoch, "total_steps_planned": total_steps, "evals": []}
    step, best, bad, energy_J_before, seconds_before = 0, float("inf"), 0, 0.0, 0.0
    if args.resume and (args.out / "last" / "state.pt").exists():
        st = torch.load(args.out / "last" / "state.pt", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); torch.set_rng_state(st["rng"])
        step, best, bad = st["step"], st["best"], st["bad"]
        energy_J_before, seconds_before = st["energy_J"], st["seconds"]
        log = json.loads(log_path.read_text()) if log_path.exists() else log
        log.setdefault("resumed_at_steps", []).append(step)
        print(f"resumed at step {step} (best val loss {best:.4f})")
    else:
        v0 = evaluate(model, val, args.batch_size, amp_dtype, device)
        log["val_loss_before"] = v0
        print(f"validation loss before fine-tuning {v0:.4f} (block ppl {math.exp(v0):.2f})")

    # deterministic epoch orders; step -> (epoch, position) so resuming continues the same order
    def order(epoch):
        g = torch.Generator().manual_seed(args.seed + epoch)
        return torch.randperm(len(train), generator=g)

    t0, e0 = time.time(), meter.counter_mJ()

    def spent():
        e = meter.counter_mJ()
        return seconds_before + time.time() - t0, energy_J_before + ((e - e0) / 1000.0 if e is not None and e0 is not None else 0.0)

    stop = False
    cur_epoch, perm = -1, None
    running = 0.0
    while step < total_steps and not stop:
        epoch, pos = divmod(step * seqs_per_step, steps_per_epoch * seqs_per_step)
        if epoch != cur_epoch:
            cur_epoch, perm = epoch, order(epoch)
        for micro in range(args.grad_accum):
            idx = perm[pos + micro * args.batch_size: pos + (micro + 1) * args.batch_size]
            b = train[idx].long().to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype):
                loss = model(input_ids=b, labels=b).loss / args.grad_accum
            scaler.scale(loss).backward()
            running += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        step += 1
        if step % 50 == 0:
            secs, ej = spent()
            print(f"step {step}/{total_steps} epoch {step / steps_per_epoch:.2f} train loss {running / 50:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} | {secs / 60:.1f} min, {ej / 3.6e6:.4f} kWh")
            running = 0.0
        if step % args.eval_every == 0 or step == total_steps:
            vl = evaluate(model, val, args.batch_size, amp_dtype, device)
            secs, ej = spent()
            improved = vl < best
            log["evals"].append({"step": step, "epoch": step / steps_per_epoch, "val_loss": vl,
                                 "val_block_ppl": math.exp(vl), "seconds": secs, "energy_J": ej, "improved": improved})
            print(f"  eval step {step}: val loss {vl:.4f} (block ppl {math.exp(vl):.2f}){' *best*' if improved else ''}")
            if improved:
                best, bad = vl, 0
                model.save_pretrained(args.out / "best")
                log["best"] = log["evals"][-1]
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"early stop: {bad} evaluations without improvement")
                    log["early_stopped_at_step"] = step
                    stop = True
            (args.out / "last").mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "rng": torch.get_rng_state(), "step": step, "best": best,
                        "bad": bad, "energy_J": ej, "seconds": secs}, args.out / "last" / "state.pt")
            save_json(log, log_path)

    secs, ej = spent()
    log.update({"finished_step": step, "deployment_cost": {
        "wall_clock_hours": secs / 3600, "gpu_energy_J": ej, "gpu_energy_kWh": ej / 3.6e6,
        "energy_source": "NVML cumulative counter" if meter.counter_supported else "unavailable",
        "note": "GPU only; evaluation passes included; idle not subtracted"}})
    save_json(log, log_path)
    print(f"done: best val loss {best:.4f} -> {args.out / 'best'} | {secs / 3600:.2f} h, {ej / 3.6e6:.3f} kWh")


if __name__ == "__main__":
    main()
