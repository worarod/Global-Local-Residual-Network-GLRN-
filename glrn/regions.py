"""Build a group map (one int per grid cell, 0 = no module) for one module level.

Examples
  # ภาค from a province polygon layer + a province -> region table
  python -m glrn.regions --data-dir glrn_data --level region \
      --vector provinces.gpkg --field PROV_NAMT --remap province_to_region.csv

  # forest type from a classified raster (any CRS; nearest-neighbour onto the grid)
  python -m glrn.regions --data-dir glrn_data --level forest --raster forest_type.tif \
      [--keep 1 2 3 4] [--names forest_names.csv]

  # one group covering every land cell (e.g. a country-level module)
  python -m glrn.regions --data-dir glrn_data --level country --constant TH

  # explicit table
  python -m glrn.regions --data-dir glrn_data --level custom --csv cell_groups.csv  # cell_id,group

--remap CSV has two columns: source value, group name. Output: groups/<level>.npy (int16
[H,W]) and groups/<level>.json ({id: name}).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import Store


def _transform(cfg: Config):
    from rasterio.transform import from_origin
    return from_origin(cfg.grid_x0, cfg.grid_y0, cfg.grid_res, cfg.grid_res)


def from_vector(cfg, path, field):
    import geopandas as gpd
    from rasterio.features import rasterize
    gdf = gpd.read_file(path).to_crs(cfg.grid_crs)
    values = gdf[field].astype(str)
    cats = sorted(values.unique())
    code = {v: i + 1 for i, v in enumerate(cats)}
    arr = rasterize(((geom, code[v]) for geom, v in zip(gdf.geometry, values)),
                    out_shape=(cfg.grid_height, cfg.grid_width), transform=_transform(cfg),
                    fill=0, dtype="int32", all_touched=False)
    return arr, {i: v for v, i in code.items()}


def from_raster(cfg, path):
    import rasterio
    from rasterio.warp import Resampling, reproject
    arr = np.zeros((cfg.grid_height, cfg.grid_width), np.int32)
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), arr, dst_transform=_transform(cfg),
                  dst_crs=cfg.grid_crs, resampling=Resampling.mode, dst_nodata=0)
    vals = sorted(int(v) for v in np.unique(arr) if v != 0)
    return arr, {v: str(v) for v in vals}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--level", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--vector")
    src.add_argument("--raster")
    src.add_argument("--csv")
    src.add_argument("--constant", metavar="NAME")
    ap.add_argument("--field", help="attribute holding the category (vector)")
    ap.add_argument("--remap", help="CSV: source value, group name (merge categories)")
    ap.add_argument("--keep", type=int, nargs="*", help="raster values to keep (others -> 0)")
    ap.add_argument("--names", help="CSV: value, name (raster)")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config, data_dir=a.data_dir)
    store = Store(cfg.data_dir)
    H, W = store.H, store.W

    if a.constant:
        arr, names = np.zeros((H, W), np.int32), {1: a.constant}
        arr[store.rows, store.cols] = 1
    elif a.csv:
        df = pd.read_csv(a.csv)
        arr = np.zeros((H, W), np.int32)
        cats = sorted(df.iloc[:, 1].astype(str).unique())
        code = {v: i + 1 for i, v in enumerate(cats)}
        r, c = np.divmod(df.iloc[:, 0].to_numpy(np.int64), W)
        arr[r, c] = df.iloc[:, 1].astype(str).map(code).to_numpy()
        names = {i: v for v, i in code.items()}
    elif a.vector:
        if not a.field:
            ap.error("--vector needs --field")
        arr, names = from_vector(cfg, a.vector, a.field)
    else:
        arr, names = from_raster(cfg, a.raster)
        if a.keep:
            arr = np.where(np.isin(arr, a.keep), arr, 0)
            names = {k: v for k, v in names.items() if k in a.keep}
        if a.names:
            nm = pd.read_csv(a.names)
            names.update({int(k): str(v) for k, v in zip(nm.iloc[:, 0], nm.iloc[:, 1])
                          if int(k) in names})

    if a.remap:   # merge categories, e.g. 77 provinces -> 6 regions
        rm = pd.read_csv(a.remap)
        src_to_group = dict(zip(rm.iloc[:, 0].astype(str), rm.iloc[:, 1].astype(str)))
        groups = sorted(set(src_to_group.values()))
        gid = {g: i + 1 for i, g in enumerate(groups)}
        lut = {k: gid.get(src_to_group.get(v, ""), 0) for k, v in names.items()}
        unmapped = [v for v in names.values() if v not in src_to_group]
        if unmapped:
            print(f"warning: {len(unmapped)} values not in --remap -> group 0: {unmapped[:10]}")
        arr = np.vectorize(lambda x: lut.get(int(x), 0))(arr) if arr.any() else arr
        names = {i: g for g, i in gid.items()}

    land = np.zeros((H, W), bool)
    land[store.rows, store.cols] = True
    arr = np.where(land, arr, 0).astype(np.int16)
    out = Path(cfg.data_dir, "groups")
    out.mkdir(exist_ok=True)
    np.save(out / f"{a.level}.npy", arr)
    (out / f"{a.level}.json").write_text(json.dumps({str(k): v for k, v in names.items()},
                                                   ensure_ascii=False, indent=1))
    counts = pd.Series(arr[land]).value_counts().sort_index()
    print(f"level '{a.level}': land cells per group")
    for g, n in counts.items():
        print(f"  {g:>3}  {names.get(int(g), '(none)'):<30} {n:>9,}")
    if counts.get(0, 0):
        print(f"  {counts.get(0, 0):,} land cells have no group (dz = 0 there)")


if __name__ == "__main__":
    main()
