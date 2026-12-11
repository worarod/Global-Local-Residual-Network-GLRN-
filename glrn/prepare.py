"""Convert wildfire_thailand_v3/table/daily (one parquet per day) into compact arrays.

Output (in cfg.data_dir):
  land_ids.npy      int64 [N]          cell_id of every land cell, sorted
  feats.f16         float16 [D, N, Cm] main features (transformed, NOT normalised; NaN kept)
  local.f16         float16 [D, N, Cl] module-only features
  labels.u8         uint8   [D, N, T]  0/1, 255 = missing
  positives.npz     land indices of cells positive in any target, per day
  meta.json         days, splits, feature names, normalisation stats, grid size

Resumable: days already written are skipped (done.npy).

Usage:
  python -m glrn.prepare --table-root /content/drive/MyDrive/wildfire_thailand_v3/table/daily \
                         --data-dir /content/glrn_data [--months 1 2 3 4 5] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import MISSING_FLAG_FEATURES, TRANSFORMS, Config


def _apply_transform(name: str, x: np.ndarray) -> np.ndarray:
    t = TRANSFORMS.get(name)
    if t is None:
        return x
    if t == "log1p":
        return np.log1p(np.clip(x, 0, None))
    if isinstance(t, (tuple, list)) and t[0] == "clip":
        return np.clip(x, t[1], t[2])
    raise ValueError(f"unknown transform {t} for {name}")


def scan_days(table_root: str) -> pd.DataFrame:
    files = sorted(Path(table_root).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {table_root}")
    rows = []
    for f in files:
        pf = pq.ParquetFile(f)
        head = pf.read_row_group(0, columns=["origin", "split"]).to_pandas()
        origins = pd.to_datetime(head["origin"]).dt.normalize().unique()
        splits = head["split"].unique()
        if len(origins) != 1 or len(splits) != 1:
            raise ValueError(f"{f} holds {len(origins)} origins / {len(splits)} splits; "
                             "expected exactly one day per file")
        rows.append({"file": str(f), "date": pd.Timestamp(origins[0]).date().isoformat(),
                     "split": str(splits[0]), "rows": pf.metadata.num_rows})
    days = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    if days["date"].duplicated().any():
        dup = days[days["date"].duplicated(keep=False)]
        raise ValueError(f"same date in several files:\n{dup}")
    return days


def _process_day(args):
    (d, file, data_dir, shape, main_cols, local_cols, targets, land_ids, stat_day) = args
    D, N, Cm, Cl, T = shape
    cols = ["cell_id", *main_cols, *local_cols, *targets]
    df = pq.read_table(file, columns=cols).to_pandas()
    ids = df["cell_id"].to_numpy(np.int64)
    pos = np.searchsorted(land_ids, ids)
    ok = (pos < N) & (land_ids[np.minimum(pos, N - 1)] == ids)
    if not ok.all():
        raise ValueError(f"{file}: {np.count_nonzero(~ok)} cell_ids not in land_ids")

    def block(names):
        out = np.full((N, len(names)), np.nan, np.float32)
        for j, c in enumerate(names):
            out[pos, j] = _apply_transform(c, df[c].to_numpy(np.float32))
        return out

    fm, fl = block(main_cols), block(local_cols)
    lab = np.full((N, T), 255, np.uint8)
    for j, c in enumerate(targets):
        v = df[c].to_numpy(np.float32)
        lab[pos[~np.isnan(v)], j] = (v[~np.isnan(v)] > 0).astype(np.uint8)

    feats = np.memmap(Path(data_dir, "feats.f16"), np.float16, "r+", shape=(D, N, Cm))
    local = np.memmap(Path(data_dir, "local.f16"), np.float16, "r+", shape=(D, N, Cl))
    labels = np.memmap(Path(data_dir, "labels.u8"), np.uint8, "r+", shape=(D, N, T))
    feats[d] = fm.astype(np.float16)
    local[d] = fl.astype(np.float16)
    labels[d] = lab
    feats.flush(); local.flush(); labels.flush()

    positives = np.flatnonzero((lab == 1).any(axis=1)).astype(np.int32)
    stats = None
    if stat_day:
        both = np.concatenate([fm, fl], axis=1).astype(np.float64)
        fin = np.isfinite(both)
        z = np.where(fin, both, 0.0)
        stats = (fin.sum(0), z.sum(0), (z * z).sum(0))
    return d, positives, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--table-root")
    ap.add_argument("--data-dir")
    ap.add_argument("--months", type=int, nargs="*")
    ap.add_argument("--grid-width", type=int)
    ap.add_argument("--grid-height", type=int)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    cfg = Config.load(a.config, table_root=a.table_root, data_dir=a.data_dir,
                      months=a.months or None, grid_width=a.grid_width, grid_height=a.grid_height)
    out = Path(cfg.data_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("scanning days ...")
    days = scan_days(cfg.table_root)
    if cfg.months:
        days = days[pd.to_datetime(days["date"]).dt.month.isin(cfg.months)].reset_index(drop=True)
    print(days.groupby("split").size().to_string())

    land_path = out / "land_ids.npy"
    if land_path.exists():
        land_ids = np.load(land_path)
    else:
        land_ids = np.sort(pq.read_table(days.loc[0, "file"], columns=["cell_id"])
                           ["cell_id"].to_numpy().astype(np.int64))
        if land_ids.max() >= cfg.grid_width * cfg.grid_height:
            raise ValueError("cell_id beyond grid_width*grid_height: check grid size")
        np.save(land_path, land_ids)
    if (days["rows"] != len(land_ids)).any():
        bad = days[days["rows"] != len(land_ids)]
        raise ValueError(f"days with a different cell count:\n{bad.head()}")

    D, N = len(days), len(land_ids)
    Cm, Cl, T = len(cfg.main_features), len(cfg.local_features), len(cfg.targets)
    shape = (D, N, Cm, Cl, T)
    meta_path = out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["dates"] != days["date"].tolist() or old["main_features"] != cfg.main_features:
            raise ValueError("data_dir holds a different build; use a new --data-dir")
    for name, dt, C in [("feats.f16", np.float16, Cm), ("local.f16", np.float16, Cl),
                        ("labels.u8", np.uint8, T)]:
        p = out / name
        if not p.exists():
            np.memmap(p, dt, "w+", shape=(D, N, C)).flush()
    est = D * N * (2 * (Cm + Cl) + T) / 1e9
    print(f"{D} days x {N:,} cells -> {est:.1f} GB on disk")

    done_path = out / "done.npy"
    done = np.load(done_path) if done_path.exists() else np.zeros(D, bool)
    stat_splits = set(cfg.roles["main_train"]["splits"])
    stats_path = out / "stats_partial.npz"
    if stats_path.exists():
        s = np.load(stats_path)
        cnt, sm, sq = s["cnt"], s["sum"], s["sq"]
    else:
        cnt, sm, sq = (np.zeros(Cm + Cl) for _ in range(3))
    pos_path = out / "positives_partial.npz"
    positives = dict(np.load(pos_path)) if pos_path.exists() else {}

    todo = [d for d in range(D) if not done[d]]
    jobs = [(d, days.loc[d, "file"], str(out), shape, cfg.main_features, cfg.local_features,
             cfg.targets, land_ids, days.loc[d, "split"] in stat_splits) for d in todo]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_process_day, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            d, pos, st = f.result()
            positives[str(d)] = pos
            if st is not None:
                cnt += st[0]; sm += st[1]; sq += st[2]
            done[d] = True
            if i % 25 == 0 or i == len(futs):
                np.save(done_path, done)
                np.savez(stats_path, cnt=cnt, sum=sm, sq=sq)
                np.savez(pos_path, **positives)
                print(f"  {i}/{len(futs)} days")

    if not done.all():
        raise RuntimeError("some days failed")
    mean = sm / np.maximum(cnt, 1)
    std = np.sqrt(np.maximum(sq / np.maximum(cnt, 1) - mean ** 2, 0)) + 1e-6
    flat = [positives[str(d)] for d in range(D)]
    np.savez(out / "positives.npz", idx=np.concatenate(flat),
             offsets=np.cumsum([0] + [len(p) for p in flat]))
    meta = {
        "dates": days["date"].tolist(), "splits": days["split"].tolist(),
        "n_land": N, "grid_width": cfg.grid_width, "grid_height": cfg.grid_height,
        "main_features": cfg.main_features, "local_features": cfg.local_features,
        "targets": cfg.targets, "missing_flags": [c for c in MISSING_FLAG_FEATURES
                                                  if c in cfg.main_features + cfg.local_features],
        "mean": mean.tolist(), "std": std.tolist(), "stat_count": cnt.tolist(),
        "transforms": {k: v for k, v in TRANSFORMS.items()},
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    pos_per_split = pd.Series([len(p) for p in flat]).groupby(days["split"]).sum()
    print("positive cell-days per split:\n" + pos_per_split.to_string())
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
