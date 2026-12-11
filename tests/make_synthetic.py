"""Write a small fake table/daily in the same schema as wildfire_thailand_v3.

Fire risk = nature signal (dry, hot, low NDVI) + a regional human-burning signal that only
LOCAL features (fire history, day-of-year) can explain, in region 2 only. So main should
learn the first part and the region-2 module should add the second.

  python tests/make_synthetic.py OUT_DIR [--days 90] [--width 96] [--height 160]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glrn.config import LOCAL_FEATURES, MAIN_FEATURES  # noqa: E402


def smooth(rng, H, W, scale=16):
    h, w = H // scale + 2, W // scale + 2
    a = rng.normal(size=(h, w))
    a = np.kron(a, np.ones((scale, scale)))[:H, :W]
    k = scale // 2
    c = np.cumsum(np.cumsum(np.pad(a, k, mode="edge"), 0), 1)
    a = (c[2 * k:, 2 * k:] - c[:-2 * k, 2 * k:] - c[2 * k:, :-2 * k] + c[:-2 * k, :-2 * k])[:H, :W]
    return (a - a.mean()) / (a.std() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--height", type=int, default=160)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    H, W = a.height, a.width
    rr, cc = np.mgrid[:H, :W]
    land = ((rr - H / 2) / (H / 2.1)) ** 2 + ((cc - W / 2) / (W / 2.1)) ** 2 < 1
    land[: H // 3, : W // 4] = False                      # a "sea" bite out of the corner
    rows, cols = np.nonzero(land)
    cell_id = rows * W + cols
    region = np.where(cols < W // 2, 1, 2)                 # west = 1, east = 2
    forest = 1 + (rows * 3 // H)                           # three bands north->south
    pd.DataFrame({"cell_id": cell_id, "region": region}).to_csv(Path(a.out).parent / "syn_region.csv", index=False)
    pd.DataFrame({"cell_id": cell_id, "forest": forest}).to_csv(Path(a.out).parent / "syn_forest.csv", index=False)

    static_dry = smooth(rng, H, W, 24)[rows, cols]
    burn_habit = (smooth(rng, H, W, 12)[rows, cols] > 0.3) & (region == 2)
    dates = pd.date_range("2024-01-01", periods=a.days, freq="D")
    n = len(dates)
    split = np.array(["train"] * int(n * 0.55) + ["embargo"] * 3 +
                     ["validation"] * int(n * 0.25))
    split = np.concatenate([split, ["test"] * (n - len(split))])
    fire_hist = np.zeros(len(cell_id))
    out = Path(a.out)
    for i, dt in enumerate(dates):
        season = np.cos(2 * np.pi * (dt.dayofyear - 60) / 365)       # peak around March
        weather = smooth(rng, H, W, 16)[rows, cols]
        dry = 0.6 * static_dry + 0.6 * weather + 1.2 * season
        df = {"cell_id": cell_id, "origin": dt, "split": split[i], "province_code": 1}
        for c in MAIN_FEATURES:
            df[c] = (rng.normal(size=len(cell_id)) * 0.3).astype(np.float32)
        df["rain_sum_30d"] = np.exp(3 - dry + rng.normal(size=len(cell_id)) * 0.2).astype(np.float32)
        df["rh_7d"] = (70 - 10 * dry).astype(np.float32)
        df["ndvi"] = (0.6 - 0.1 * dry).astype(np.float32)
        df["lst_day_8d"] = (30 + 3 * dry).astype(np.float32)
        miss = rng.random(len(cell_id)) < 0.3
        df["lst_day_8d"][miss] = np.nan
        for c in LOCAL_FEATURES:
            df[c] = np.zeros(len(cell_id), np.float32)
        df["doy_sin"] = np.float32(np.sin(2 * np.pi * dt.dayofyear / 365))
        df["doy_cos"] = np.float32(np.cos(2 * np.pi * dt.dayofyear / 365))
        df["fire_n_nbhd_7d"] = fire_hist.astype(np.float32)
        # true risk
        logit = -9.0 + 1.6 * dry + 4.0 * burn_habit * (fire_hist > 0)
        p = 1 / (1 + np.exp(-logit))
        fire_today = rng.random(len(cell_id)) < p
        fire_hist = 0.7 * fire_hist + fire_today * 3 + burn_habit * (rng.random(len(cell_id)) < 0.3)
        h3 = rng.random(len(cell_id)) < 1 - (1 - p) ** 3
        h5 = h3 | (rng.random(len(cell_id)) < 1 - (1 - p) ** 2)
        h7 = h5 | (rng.random(len(cell_id)) < 1 - (1 - p) ** 2)
        for name, v in [("burned_h3", h3), ("burned_h5", h5), ("burned_h7", h7)]:
            col = v.astype(np.float32)
            col[rng.random(len(cell_id)) < 0.02] = np.nan
            df[name] = col
        df["hotspot_h3"] = np.full(len(cell_id), np.nan, np.float32)
        p_out = out / str(dt.year) / f"{dt:%Y%m%d}.parquet"
        p_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(df).to_parquet(p_out, index=False)
    print(f"{n} days, {len(cell_id)} land cells -> {out}")


if __name__ == "__main__":
    main()
