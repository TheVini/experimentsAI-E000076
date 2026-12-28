"""E000076 training entry point: catastrophic forgetting of ternary vs dense CNNs, Split CIFAR-10 (5 tasks of 2 classes, task-incremental, plain fine-tuning).

python -m src.main --stage smoke               # 1 epoch per task, one untuned configuration
python -m src.main --stage tune  [--arm A]     # random search per arm: own draws, mean final average accuracy over the tuning seeds
python -m src.main --stage final [--arm A]     # 20 seeds per arm: accuracy matrix on the test set
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import Net

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"
T = 5


def sample_trials(arm):
    """INDEPENDENT draws: every arm has its own random stream."""
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(arm.encode())])
    keys = list(SPACE["space"])
    u = rng.uniform(size=(SPACE["n_trials"], len(keys)))
    out = []
    for i in range(SPACE["n_trials"]):
        cfg = {}
        for j, k in enumerate(keys):
            lo, hi = SPACE["space"][k]
            cfg[k] = float(math.exp(math.log(lo) + u[i, j] * (math.log(hi) - math.log(lo))))
        out.append(cfg)
    return out


@torch.no_grad()
def task_acc(model, x, y, t):
    """Accuracy (%) on the images of task t (classes 2t, 2t+1) with the head of task t."""
    model.eval()
    m = (y // 2) == t
    xt, yt = x[m], y[m] - 2 * t
    correct = 0
    for k in range(0, len(xt), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            correct += (model(xt[k:k + 1000], t).argmax(1) == yt[k:k + 1000]).sum().item()
    return 100.0 * correct / len(xt)


def train_one(arm, cfg, seed, epochs, d, eval_on):
    """Train the 5 tasks in order with plain fine-tuning (no replay, no regularisation). eval_on: 'val' (45k train / balanced 5k hold-out) or 'test' (50k train / 10k test).
    Returns the accuracy matrix R[i][j] = accuracy on task j after training task i (percent)."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    x0, y0 = d["train"]
    if eval_on == "val":
        perm = torch.randperm(50000, generator=torch.Generator().manual_seed(12345)).to(DEV)
        xe, ye = x0[perm[45000:]], y0[perm[45000:]]
        xtr, ytr = x0[perm[:45000]], y0[perm[:45000]]
    else:
        xtr, ytr = x0, y0
        xe, ye = d["test"]
    model = Net(arm, cfg["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
    bs = SPACE["batch_size"]
    R = [[float("nan")] * T for _ in range(T)]
    t0 = time.monotonic()
    diverged = False
    for t in range(T):
        m = (ytr // 2) == t
        xt, yt = xtr[m], ytr[m] - 2 * t
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])   # fresh optimizer and one-cycle schedule per task
        steps = epochs * (len(xt) // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
        for ep in range(epochs):
            model.train()
            perm_e = torch.randperm(len(xt), device=DEV, generator=gen)
            for k in range(len(xt) // bs):
                idx = perm_e[k * bs:(k + 1) * bs]
                xb = data.augment(xt[idx], gen, "std").contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(xb, t)
                loss = F.cross_entropy(out.float(), yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step(); sched.step()
            if not math.isfinite(loss.item()):
                diverged = True
                break
        if diverged:
            break
        for j in range(t + 1):
            R[t][j] = task_acc(model, xe, ye, j)
    torch.cuda.synchronize()
    res = {"train_seconds": time.monotonic() - t0, "diverged": diverged}
    if diverged:
        R = [[50.0] * T for _ in range(T)]      # chance level for a 2-way task
    la = float(np.mean([R[j][j] for j in range(T)]))
    final = float(np.mean([R[T - 1][j] for j in range(T)]))
    forg = float(np.mean([R[j][j] - R[T - 1][j] for j in range(T - 1)]))
    res.update(R=R, learning_acc=la, final_acc=final, forgetting=forg, acc=final)
    return res


def tune_trial(arm, cfg, d):
    rs = [train_one(arm, cfg, sd, SPACE["epochs_per_task"], d, "val") for sd in SPACE["tune_seeds"]]
    return {"acc": float(np.mean([r["final_acc"] for r in rs])), "acc_by_seed": [r["final_acc"] for r in rs],
            "forgetting_by_seed": [r["forgetting"] for r in rs], "train_seconds": float(sum(r["train_seconds"] for r in rs)),
            "diverged": any(r["diverged"] for r in rs)}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("acc", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=SPACE["arms"])
    a = ap.parse_args()
    arms = [a.arm] if a.arm else SPACE["arms"]
    (RES / "tune").mkdir(parents=True, exist_ok=True); (RES / "final").mkdir(parents=True, exist_ok=True)
    d = data.load(DEV)
    for arm in arms:
        if a.stage == "smoke":
            cfg = {"lr": 3e-3, "weight_decay": 1e-3, "head_init_mult": 1.0}
            r = run_logged(f"smoke-{arm}", lambda: train_one(arm, cfg, 0, 1, d, "test"))
            print(arm, {k: v for k, v in r.items() if k != "R"}, flush=True)
            print(np.round(np.array(r["R"]), 1), flush=True)
        elif a.stage == "tune":
            for i, cfg in enumerate(sample_trials(arm)):
                out = RES / "tune" / f"{arm}_trial{i:02d}.json"
                if out.exists():
                    continue
                r = run_logged(f"tune-{arm}-t{i}", lambda: tune_trial(arm, cfg, d))
                out.write_text(json.dumps({"arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
            print("tuned", arm, flush=True)
        else:
            ts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{arm}_trial*.json"))]
            best = max(ts, key=lambda t: t["acc"])
            cfg = best["cfg"]
            (ROOT / "configs" / f"best_{arm}.yaml").write_text(yaml.safe_dump({"arm": arm, "val_acc": best["acc"],
                "median_val_acc": float(np.median([t["acc"] for t in ts])), **cfg}), encoding="utf-8")
            for seed in SPACE["final_seeds"]:
                out = RES / "final" / f"{arm}_seed{seed}.json"
                if out.exists():
                    continue
                r = run_logged(f"final-{arm}-s{seed}", lambda: train_one(arm, cfg, seed, SPACE["epochs_per_task"], d, "test"))
                out.write_text(json.dumps({"arm": arm, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
            print("final", arm, flush=True)


if __name__ == "__main__":
    main()
