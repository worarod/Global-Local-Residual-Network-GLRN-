"""Risk map for one prepared day, with whatever modules exist.

  python -m glrn.predict --run-dir runs/exp1 --levels forest region --date 2026-03-15 \
      [--out risk_20260315.tif]

Output: probability per target (main+modules) as .npy [T,H,W], or a GeoTIFF if --out ends
with .tif (needs rasterio). Probabilities come from a model trained on oversampled
patches, so treat them as a ranking/risk score unless you calibrate them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import Config
from .data import Store
from .model import GLRN
from .utils import device_of, load_group_maps, predict_day


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--levels", nargs="*", default=[])
    ap.add_argument("--date", required=True)
    ap.add_argument("--out")
    ap.add_argument("--main-only", action="store_true")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    cfg = Config.load(a.config or run / "config.json", data_dir=a.data_dir)
    store = Store(cfg.data_dir)
    if a.date not in store.meta["dates"]:
        raise ValueError(f"{a.date} is not in the prepared data")
    d = store.meta["dates"].index(a.date)
    model, _ = GLRN.load_main(run / "main.pt")
    levels = [] if a.main_only else a.levels
    model.load_modules(run / "modules", levels)
    dev = device_of()
    model.to(dev)
    gmaps = load_group_maps(cfg.data_dir, levels) if levels else {}
    z = predict_day(model, store, d, gmaps, tile=cfg.tile, device=dev, amp=cfg.amp)[-1]
    prob = 1 / (1 + np.exp(-z))
    land = np.zeros((store.H, store.W), bool)
    land[store.rows, store.cols] = True
    prob[:, ~land] = np.nan
    out = Path(a.out or run / f"risk_{a.date}.npy")
    if out.suffix == ".tif":
        import rasterio
        from rasterio.transform import from_origin
        with rasterio.open(out, "w", driver="GTiff", height=store.H, width=store.W,
                           count=store.T, dtype="float32", crs=cfg.grid_crs, nodata=np.nan,
                           transform=from_origin(cfg.grid_x0, cfg.grid_y0, cfg.grid_res, cfg.grid_res),
                           compress="deflate") as dst:
            dst.write(prob.astype(np.float32))
            for i, t in enumerate(store.targets, 1):
                dst.set_band_description(i, t)
    else:
        np.save(out, prob.astype(np.float32))
    print(f"active modules: {model.active_groups()}\n-> {out}")


if __name__ == "__main__":
    main()
