"""E000097 training entry point: training-set size x (dense vs ternary CNN), CIFAR-10, AdamW, equal optimizer steps for every size.

python -m src.main --stage tune  [--arm A] [--size N]   # per (arm, size): 12 independent random-search trials (seed 1000), then the top 3 re-run with seeds 1001, 1002
python -m src.main --stage final [--arm A] [--size N]   # per (arm, size): 10 seeds with the best tuned config, evaluated on the 10k test set
python -m src.main --stage smoke                         # 60 steps per arm and size, only to measure speed
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import Net
from . import optim

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"
ARMS = list(SPACE["arms"])


def space_of(arm):
    return SPACE["space"]["muon" if arm.endswith("muon") else "adamw"]


def sample_trials(arm, size):
    """INDEPENDENT draws: every (arm, size) cell has its own random stream (r2; E000011 shared the draws across arms)."""
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(arm.encode()), size])
    trials = []
    for _ in range(SPACE["n_trials"]):
        t = {}
        for k, (lo, hi) in space_of(arm).items():
            t[k] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        trials.append(t)
    return trials


def lr_factor(t, total, pct=0.15):
    """OneCycle-shaped schedule (as torch OneCycleLR with cosine annealing): start max/25, peak at pct, anneal to start/1e4."""
    start, end = 1 / 25, 1 / 25 / 1e4
    up = pct * total
    if t < up:
        return start + (1 - start) * 0.5 * (1 - math.cos(math.pi * t / up))
    return end + (1 - end) * 0.5 * (1 + math.cos(math.pi * (t - up) / (total - up)))


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    correct = 0
    for k in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x[k:k + 1000])
        correct += (out.argmax(1) == y[k:k + 1000]).sum().item()
    return 100.0 * correct / len(x)


def subset(n, seed, pool_perm=None):
    """Random subset of n training images. Final runs (pool_perm None): drawn from all 50k with a seed-and-size-dependent generator; tuning runs: drawn from the 45k pool.
    The draw depends on (seed, n) only, so both arms see the same images at the same seed."""
    g = torch.Generator().manual_seed(7919 * seed + n)
    if pool_perm is None:
        return torch.randperm(50000, generator=g)[:n]
    return pool_perm[torch.randperm(len(pool_perm), generator=g)[:n]]


def train_one(arm, cfg, seed, n, d, eval_on, split_seed=12345):
    """Train one model for SPACE['steps'] optimizer steps on n training images. eval_on: 'val' (n drawn from the 45k pool, fixed clean 5k validation split)
    or 'test' (n drawn from all 50k, evaluated on the 10k test set)."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    xall, yall = d["train"]
    if eval_on == "val":
        perm = torch.randperm(50000, generator=torch.Generator().manual_seed(split_seed)).to(DEV)  # fixed split
        xva, yva = xall[perm[45000:]], yall[perm[45000:]]
        idx = subset(n, seed, perm[:45000].cpu()).to(DEV)
    else:
        xva, yva = d["test"]
        idx = subset(n, seed).to(DEV)
    xtr, ytr = xall[idx], yall[idx]
    model = Net(arm.split("_")[0], cfg["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
    opts = optim.make(arm, model, cfg)
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    bs = SPACE["batch_size"]
    steps = SPACE["steps"]
    it = 0
    t0 = time.monotonic()
    diverged = False
    train_loss = float("nan")
    while it < steps and not diverged:
        model.train()
        perm = torch.randperm(len(xtr), device=DEV, generator=gen)
        for k in range(len(xtr) // bs):
            sel = perm[k * bs:(k + 1) * bs]
            xb = data.augment(xtr[sel], gen).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), ytr[sel])
            f = lr_factor(it, steps); it += 1
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = g["base_lr"] * f
                o.zero_grad(set_to_none=True)
            loss.backward()
            for o in opts:
                o.step()
            if it >= steps:
                break
        train_loss = loss.item()
        if not math.isfinite(train_loss):
            diverged = True
    torch.cuda.synchronize()
    train_s = time.monotonic() - t0
    acc = 10.0 if diverged else evaluate(model, xva, yva)   # chance level if diverged
    tr_acc = None if diverged else evaluate(model, xtr, ytr)  # accuracy on the (unaugmented) training subset after the last step
    return {"acc": acc, "train_acc": tr_acc, "n": n, "train_seconds": train_s, "diverged": diverged, "final_loss": train_loss, "steps": it}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:   # failed runs are logged and count toward processing time
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("acc", "train_acc", "diverged", "error")}})
    return result


def tsize(n):
    return min(n, SPACE["tune_pool"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--size", type=int, choices=SPACE["sizes"])
    args = ap.parse_args()
    arms = [args.arm] if args.arm else list(ARMS)
    sizes = [args.size] if args.size else list(SPACE["sizes"])
    d = data.load(DEV)
    (RES / "tune").mkdir(parents=True, exist_ok=True)
    (RES / "final").mkdir(parents=True, exist_ok=True)

    if args.stage == "smoke":
        SPACE["steps"] = 60
        for arm in arms:
            for n in sizes:
                cfg = {"lr": 3e-3, "weight_decay": 1e-4, "head_init_mult": 1.0, "one_minus_beta2": 1e-3}
                r = run_logged(f"smoke-{arm}-n{n}", lambda: train_one(arm, cfg, 0, tsize(n), d, "val"))
                print(arm, n, r, flush=True)
    elif args.stage == "tune":
        for arm in arms:
            for n in sizes:
                tag = f"{arm}_n{n}"
                for i, cfg in enumerate(sample_trials(arm, n)):
                    out = RES / "tune" / f"{tag}_trial{i:02d}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"tune-{tag}-t{i}", lambda: train_one(arm, cfg, SPACE["tune_seeds"][0], tsize(n), d, "val", 12345))
                    out.write_text(json.dumps({"arm": arm, "n": n, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(tag, i, cfg, r, flush=True)
                # confirmation: the best trials of stage 1 are re-run with the other tuning seeds (each with its own validation split and its own subset)
                stage1 = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{tag}_trial*.json"))]
                for t in sorted(stage1, key=lambda t: -t["acc"])[:SPACE["confirm_top"]]:
                    for sd in SPACE["tune_seeds"][1:]:
                        out = RES / "tune" / f"{tag}_confirm{t['trial']:02d}_s{sd}.json"
                        if out.exists():
                            continue
                        r = run_logged(f"confirm-{tag}-t{t['trial']}-s{sd}", lambda: train_one(arm, t["cfg"], sd, tsize(n), d, "val", 12345 + sd - SPACE["tune_seeds"][0]))
                        out.write_text(json.dumps({"arm": arm, "n": n, "trial": t["trial"], "seed": sd, "cfg": t["cfg"], **r}, indent=1), encoding="utf-8")
                        print(tag, "confirm", t["trial"], sd, r["acc"], flush=True)
    else:
        for arm in arms:
            for n in sizes:
                tag = f"{arm}_n{n}"
                trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{tag}_trial*.json"))]
                for t in trials:        # mean validation accuracy over the tuning seeds (only the confirmed trials have all three)
                    cs = [json.loads(p.read_text(encoding="utf-8"))["acc"] for p in sorted((RES / "tune").glob(f"{tag}_confirm{t['trial']:02d}_s*.json"))]
                    t["score"] = float(np.mean([t["acc"]] + cs)) if len(cs) == len(SPACE["tune_seeds"]) - 1 else None
                best = max((t for t in trials if t["score"] is not None), key=lambda t: t["score"])
                cfg = best["cfg"]
                (ROOT / "configs" / f"best_{tag}.yaml").write_text(yaml.safe_dump({"arm": arm, "n": n, "val_acc_mean3": best["score"], "val_acc_seed1000": best["acc"], **cfg}), encoding="utf-8")
                for seed in SPACE["final_seeds"]:
                    out = RES / "final" / f"{tag}_seed{seed}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"final-{tag}-s{seed}", lambda: train_one(arm, cfg, seed, n, d, "test"))
                    out.write_text(json.dumps({"arm": arm, "n": n, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(tag, seed, r, flush=True)


if __name__ == "__main__":
    main()
