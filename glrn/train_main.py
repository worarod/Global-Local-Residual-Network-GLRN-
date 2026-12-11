"""Train main (nature-only U-Net). Saves runs/<name>/main.pt (best mean PR-AUC on main_val).

  python -m glrn.train_main --data-dir glrn_data --run-dir runs/exp1 [--config cfg.json]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import PatchDataset, Store, role_days
from .model import GLRN, UNet
from .utils import device_of, evaluate_days, masked_loss, mean_pr, seed_everything


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--run-dir")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--patches-per-epoch", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--patch", type=int)
    ap.add_argument("--eval-days", type=int)
    ap.add_argument("--num-workers", type=int)
    a = ap.parse_args(argv)
    cfg = Config.load(a.config, data_dir=a.data_dir, run_dir=a.run_dir, epochs=a.epochs,
                      patches_per_epoch=a.patches_per_epoch, batch_size=a.batch_size,
                      patch=a.patch, eval_days=a.eval_days, num_workers=a.num_workers)
    seed_everything(cfg.seed)
    run = Path(cfg.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    cfg.save(run / "config.json")
    dev = device_of()
    store = Store(cfg.data_dir)
    if store.main_names != cfg.main_features:
        raise ValueError("data was prepared with a different main feature list")

    train_days, val_days = role_days(store, cfg, "main_train"), role_days(store, cfg, "main_val")
    if not train_days or not val_days:
        raise ValueError("main_train or main_val has no days; check cfg.roles and splits")
    rng = np.random.default_rng(cfg.seed)
    # Score on val days that have positives first (fire season), then fill with others.
    with_pos = [d for d in val_days if len(store.positives(d))]
    pick = list(rng.choice(with_pos, min(cfg.eval_days, len(with_pos)), replace=False)) if with_pos else []
    eval_days = sorted(int(d) for d in pick) or val_days[: cfg.eval_days]
    print(f"device={dev}  train days={len(train_days)}  val days={len(val_days)}  "
          f"scored val days={len(eval_days)}  in_ch={store.in_channels}")

    ds = PatchDataset(store, train_days, cfg.patch, cfg.patches_per_epoch, cfg.pos_patch_frac,
                      seed=cfg.seed)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                    pin_memory=dev.type == "cuda", drop_last=True,
                    persistent_workers=cfg.num_workers > 0)
    net = UNet(store.in_channels, store.T, cfg.base_channels, cfg.depth).to(dev)
    model = GLRN(net).to(dev)
    print(f"main parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=cfg.amp and dev.type == "cuda")

    best, history = -1.0, []
    for ep in range(cfg.epochs):
        ds.set_epoch(ep)
        net.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in dl:
            x, y, land = b["x"].to(dev, non_blocking=True), b["y"].to(dev), b["land"].to(dev)
            with torch.autocast(dev.type, enabled=cfg.amp and dev.type == "cuda"):
                z, _ = net(x)
            loss = masked_loss(z, y, land, cfg.loss, cfg.focal_gamma, cfg.pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item(); nb += 1
        res = evaluate_days(model, store, eval_days, tile=cfg.tile, device=dev, amp=cfg.amp)
        score = mean_pr(res["all"])
        rec = {"epoch": ep + 1, "loss": tot / max(nb, 1), "val_mean_pr_auc": score,
               "per_target": {r["target"]: r["pr_auc"] for r in res["all"]},
               "sec": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec))
        if score > best:
            best = score
            model.save_main(run / "main.pt", extra={
                "main_features": store.main_names, "local_features": store.local_names,
                "targets": store.targets, "epoch": ep + 1, "val": res["all"]})
        (run / "main_history.json").write_text(json.dumps(history, indent=1))
    print(f"best mean PR-AUC on main_val = {best:.4f} -> {run / 'main.pt'}")


if __name__ == "__main__":
    main()
