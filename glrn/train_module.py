"""Train the modules of ONE level, one module per group, on top of a frozen main
(and frozen modules of earlier levels).

Chain order is given by --levels; train them left to right:

  python -m glrn.train_module --run-dir runs/exp1 --levels forest region --level forest
  python -m glrn.train_module --run-dir runs/exp1 --levels forest region --level region

Each module is kept only if it raises PR-AUC inside its group on module_val days.
Saved as runs/exp1/modules/<level>/group_<g>.pt  plus a report json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import PatchDataset, Store, role_days
from .model import GLRN, ResidualModule
from .utils import (device_of, evaluate_days, load_group_maps, load_group_names, masked_loss,
                    mean_pr, seed_everything)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--levels", nargs="+", required=True, help="full chain order")
    ap.add_argument("--level", required=True, help="level to train now")
    ap.add_argument("--groups", type=int, nargs="*", help="only these groups (default: all)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--num-workers", type=int)
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    cfg = Config.load(a.config or run / "config.json", data_dir=a.data_dir,
                      module_epochs=a.epochs, num_workers=a.num_workers)
    seed_everything(cfg.seed)
    dev = device_of()
    store = Store(cfg.data_dir)
    if a.level not in a.levels:
        raise ValueError("--level must be one of --levels")
    k = a.levels.index(a.level)
    upto_levels = a.levels[: k + 1]

    model, ck = GLRN.load_main(run / "main.pt")
    mod_dir = run / "modules"
    model.load_modules(mod_dir, a.levels[:k])          # frozen upstream modules
    model.levels = upto_levels
    model.mods[a.level] = torch.nn.ModuleDict()
    model.to(dev)
    for p in model.parameters():
        p.requires_grad_(False)

    gmaps = load_group_maps(cfg.data_dir, upto_levels)
    names = load_group_names(cfg.data_dir, a.level)
    gm_cells = gmaps[a.level][store.rows, store.cols]
    groups = a.groups or sorted(int(g) for g in np.unique(gm_cells) if g != 0)
    train_days = role_days(store, cfg, "module_train")
    val_days = role_days(store, cfg, "module_val")
    if not train_days or not val_days:
        raise ValueError("module_train / module_val have no days; check cfg.roles")
    local_ch = store.local_channels if cfg.module_use_local else 0
    out_dir = mod_dir / a.level
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []

    for g in groups:
        in_g = gm_cells == g
        n_pos = sum(int(in_g[store.positives(d)].sum()) for d in train_days)
        name = names.get(g, str(g))
        print(f"\n=== {a.level} group {g} ({name}): {in_g.sum():,} cells, "
              f"{n_pos} positive cell-days in module_train")
        rec = {"level": a.level, "group": g, "name": name, "cells": int(in_g.sum()),
               "train_positives": n_pos}
        if n_pos < cfg.module_min_positives:
            rec["status"] = "skipped: too few positives"
            report.append(rec); print(rec["status"]); continue

        mod = ResidualModule(model.main.emb_channels, store.T, local_ch, cfg.module_hidden).to(dev)
        model.mods[a.level] = torch.nn.ModuleDict({str(g): mod})
        ds = PatchDataset(store, train_days, cfg.module_patch, cfg.module_patches_per_epoch,
                          cfg.pos_patch_frac, seed=cfg.seed + g, group_maps=gmaps,
                          group_level=a.level, group=g)
        dl = DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                        drop_last=True, pin_memory=dev.type == "cuda")
        opt = torch.optim.AdamW(mod.parameters(), lr=cfg.module_lr, weight_decay=1e-4)
        with_pos = [d for d in val_days if in_g[store.positives(d)].any()]
        rng = np.random.default_rng(cfg.seed)
        eval_days = sorted(int(d) for d in rng.choice(with_pos, min(cfg.eval_days, len(with_pos)),
                                                      replace=False)) if with_pos else []
        if not eval_days:
            rec["status"] = "skipped: no positives in module_val"
            report.append(rec); print(rec["status"]); continue

        def score():
            res = evaluate_days(model, store, eval_days, gmaps, cell_mask=in_g,
                                tile=cfg.tile, device=dev, amp=cfg.amp)["all"]
            before = mean_pr(res, "main" if k == 0 else f"+{a.levels[k - 1]}")
            return before, mean_pr(res, f"+{a.level}"), res

        best_after, best_state = -1.0, None
        before, _, _ = score()
        for ep in range(cfg.module_epochs):
            ds.set_epoch(ep)
            model.eval()          # keeps main's BatchNorm statistics frozen
            mod.train()
            tot, nb = 0.0, 0
            for b in dl:
                x, loc, y = b["x"].to(dev), b["local"].to(dev), b["y"].to(dev)
                gb = {lv: b["g_" + lv].to(dev) for lv in upto_levels}
                mask = b["land"].to(dev) & (gb[a.level] == g)
                with torch.autocast(dev.type, enabled=cfg.amp and dev.type == "cuda"):
                    zs = model(x, loc if local_ch else None, gb)
                dz = (zs[-1] - zs[-2]).float()
                loss = masked_loss(zs[-1], y, mask, cfg.loss, cfg.focal_gamma, cfg.pos_weight)
                m = mask.unsqueeze(1).expand_as(dz)
                loss = loss + cfg.module_delta_l2 * (dz[m] ** 2).mean() if m.any() else loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item(); nb += 1
            _, after, _ = score()
            print(f"  epoch {ep + 1}: loss={tot / max(nb, 1):.4f}  PR-AUC before={before:.4f} after={after:.4f}")
            if after > best_after:
                best_after = after
                best_state = {kk: v.detach().clone() for kk, v in mod.state_dict().items()}
        mod.load_state_dict(best_state)
        gain = best_after - before
        rec.update({"pr_auc_before": before, "pr_auc_after": best_after, "gain": gain,
                    "eval_days": len(eval_days)})
        path = out_dir / f"group_{g}.pt"
        if gain > cfg.module_min_gain:
            model.save_module(path, a.level, g, extra={"name": name, "metrics": rec})
            rec["status"] = "kept"
        else:
            rec["status"] = "rejected: no gain over upstream"
            if path.exists():
                path.rename(path.with_suffix(".pt.old"))
        print(f"  -> {rec['status']} (gain {gain:+.4f})")
        report.append(rec)
        (out_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

    (out_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\nreport -> {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
