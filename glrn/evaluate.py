"""Compare main alone vs main + each module level on the test days.

  python -m glrn.evaluate --run-dir runs/exp1 --levels forest region [--per-group region]

Writes runs/exp1/eval_<role>.csv with PR-AUC / ROC-AUC for each stage, target and group.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import Store, role_days
from .model import GLRN
from .utils import device_of, evaluate_days, load_group_maps


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--levels", nargs="*", default=[])
    ap.add_argument("--role", default="test")
    ap.add_argument("--max-days", type=int, default=60)
    ap.add_argument("--per-group")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    cfg = Config.load(a.config or run / "config.json", data_dir=a.data_dir)
    dev = device_of()
    store = Store(cfg.data_dir)
    model, _ = GLRN.load_main(run / "main.pt")
    model.load_modules(run / "modules", a.levels)
    model.to(dev)
    print("active modules:", model.active_groups())
    gmaps = load_group_maps(cfg.data_dir, a.levels) if a.levels else {}
    days = role_days(store, cfg, a.role)
    with_pos = [d for d in days if len(store.positives(d))]
    rng = np.random.default_rng(cfg.seed)
    days = sorted(int(d) for d in rng.choice(with_pos, min(a.max_days, len(with_pos)), replace=False))
    res = evaluate_days(model, store, days, gmaps, tile=cfg.tile, device=dev, amp=cfg.amp,
                        per_group=a.per_group)
    rows = [{"scope": scope, **r} for scope, rs in res.items() for r in rs]
    df = pd.DataFrame(rows)
    out = run / f"eval_{a.role}.csv"
    df.to_csv(out, index=False)
    piv = df[df.scope == "all"].pivot(index="stage", columns="target", values="pr_auc")
    print(f"\nPR-AUC on {len(days)} {a.role} days (all cells):")
    print(piv.loc[[s for s in ["main"] + [f"+{l}" for l in a.levels] if s in piv.index]].round(4).to_string())
    print(f"\nfull table -> {out}")


if __name__ == "__main__":
    main()
