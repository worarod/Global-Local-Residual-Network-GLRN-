# %% [markdown]
# # GLRN 1/2: กรองข้อมูลเป็น CSV
#
# อ่าน `wildfire_thailand_v3/table/daily` (1 ไฟล์ต่อวัน, ~515,000 cell/วัน, ทั้งปี) แล้วส่งออก CSV
# ที่เล็กพอจะเทรน U-Net ได้
#
# **วิธีลดขนาด**
# 1. แบ่งแผนที่เป็น tile ขนาด `TILE`×`TILE` cell ที่ไม่ทับกัน (U-Net ต้องการพื้นที่ต่อเนื่อง จึงสุ่มเป็น tile ไม่ใช่สุ่มทีละ cell)
# 2. **ตัดข้อมูลซ้ำ**: tile ไม่ทับกันจึงไม่มี cell ซ้ำข้าม tile และลบแถวที่ (origin, cell_id) ซ้ำ
# 3. **ใช้ไฟทุกเหตุการณ์**: tile-วัน แบ่งเป็นกลุ่ม
#    - `h3`  มีไฟภายใน 3 วัน, `h5` ภายใน 5 วันแต่ไม่ใน 3 วัน, `h7` ภายใน 7 วันแต่ไม่ใน 5 วัน, `neg` ไม่มีไฟ
#    - **เหตุการณ์ (episode)** = ช่วงที่ tile เดียวกันมีไฟติดกัน (ห่างไม่เกิน `EPISODE_GAP_DAYS` วัน)
#    - `train`: เก็บ**ทุกเหตุการณ์** แต่ไม่เกิน `MAX_PER_EPISODE` วันต่อ (tile, เหตุการณ์, กลุ่ม) ตัดวันที่เกือบซ้ำ (ข้อมูลวันติดกันแทบเหมือนกัน)
#    - `validation` / `test`: เก็บ tile ที่มีไฟ**ทุกวัน** เพื่อวัดผลได้ตรงที่สุด
#    - `neg`: สุ่มตามจำนวน `NEG_TILES` แบ่งเป็น 2 ชั้น (stratified)
#      - **hard**: tile เดียวกันมีไฟภายใน ±`HARD_NEG_WINDOW_DAYS` วัน หรือ tile ข้าง ๆ มีไฟวันเดียวกัน
#        (ไม่ไหม้ แต่สภาพคล้ายที่ไหม้ → ช่วยให้โมเดลแยกเคสยาก)
#      - **easy**: ที่เหลือ (ส่วนใหญ่ชื้น/ป่าดิบ/หน้าฝน แยกง่าย)
#      สัดส่วน hard ตั้งที่ `HARD_NEG_FRAC` และ weight คิดแยกชั้น จึงยังย้อนกลับไปหาสัดส่วนจริงได้ถูก
# 4. ทุกแถวมีคอลัมน์ `weight` = 1 / โอกาสที่ tile-วัน นั้นถูกเลือก ใช้ย้อนกลับไปหาสัดส่วนจริงตอนวัดผล
#
# **ผลลัพธ์** (ใน `OUT_DIR`)
# - `csv/<split>/<YYYY-MM-DD>.csv.gz`  ข้อมูลระดับ cell ของ tile ที่เลือก
# - `tile_index.csv`  tile-วัน ทั้งหมดที่เลือก, `summary.csv`  จำนวนต่อ split × กลุ่ม, `meta.json`
#
# **ทดสอบย้อนหลังหลายปี (rolling-origin)**: ตั้ง `SPLIT_BY_YEAR` เพื่อแบ่ง train/validation/test ตามปีเอง
# เช่น train 2021–2022, validation 2023, test 2024 แล้วใช้ `OUT_DIR` ใหม่ จะได้รู้ว่าผลที่ตกในปี 2026 เป็นเรื่องเฉพาะปีหรือไม่
#
# รันซ้ำได้: วันที่เขียนเสร็จแล้วจะถูกข้าม

# %%
# ---------------- ตั้งค่า ----------------
import os
TABLE_ROOT = os.environ.get("GLRN_TABLE_ROOT", "/content/drive/MyDrive/wildfire_thailand_v3/table/daily")
# ใช้โฟลเดอร์ใหม่ทุกครั้งที่เปลี่ยนจำนวน tile: ถ้าใช้โฟลเดอร์เดิม วันที่เขียนไว้แล้วจะถูกข้าม ข้อมูลจะปนกัน
OUT_DIR    = os.environ.get("GLRN_OUT_DIR", "/content/drive/MyDrive/glrn_csv_v3")
# ใช้ผลสแกนจากรอบก่อนได้ ไม่ต้องสแกน 2,152 ไฟล์ใหม่ (ไม่มีไฟล์นี้ก็สแกนใหม่เอง)
REUSE_SCAN_FROM = os.environ.get("GLRN_REUSE_SCAN", "/content/drive/MyDrive/glrn_csv_v2/tile_scan.parquet")
GRID_W, GRID_H = int(os.environ.get("GLRN_GRID_W", 831)), int(os.environ.get("GLRN_GRID_H", 1874))
TILE = int(os.environ.get("GLRN_TILE", 64))        # ขนาด tile (cell) ต้องหาร 8 ลงตัว
MONTHS = None                                      # None = ทั้งปี; หรือ [1,2,3,4,5]
MIN_LAND_FRAC = 0.25                               # ตัด tile ที่เป็นทะเล/นอกประเทศเกือบทั้งหมด
# tile-วัน ที่ไม่มีไฟ (neg) ที่สุ่มมาต่อ split
NEG_TILES = {"train": 8000, "validation": 3000, "test": 3000}
if os.environ.get("GLRN_NEG_TILES"):                # e.g. "train:200,validation:100,test:100"
    NEG_TILES = {k: int(v) for k, v in (kv.split(":") for kv in os.environ["GLRN_NEG_TILES"].split(","))}
# tile-วัน ที่มีไฟ: "per_episode" = ทุกเหตุการณ์แต่จำกัดวันซ้ำ, "all" = ทุกวัน
POS_MODE = {"train": "per_episode", "validation": "all", "test": "all"}
# สัดส่วน neg แบบ "hard" ในแต่ละ split (0 = สุ่มธรรมดาแบบเดิม) val/test คงแบบเดิมไว้เพื่อเทียบกับรอบก่อน ๆ ได้
HARD_NEG_FRAC = {"train": 0.5, "validation": 0.0, "test": 0.0}
HARD_NEG_WINDOW_DAYS = 30
# แบ่ง split ตามปีเอง (None = ใช้คอลัมน์ split ของข้อมูล) เช่น
#   {"train": [2021, 2022], "validation": [2023], "test": [2024]}
SPLIT_BY_YEAR = None
EMBARGO_DAYS = 7          # ตัดวันท้ายของ split ก่อนหน้า (label h7 มองไปข้างหน้า 7 วัน ไม่ให้ทับ split ถัดไป)
MAX_PER_EPISODE = int(os.environ.get("GLRN_MAX_PER_EPISODE", 2))   # ต่อ (tile, เหตุการณ์, กลุ่ม h3/h5/h7)
EPISODE_GAP_DAYS = 7
SPLITS = list(NEG_TILES)                           # ไม่เอา embargo
SEED = 42
WORKERS = int(os.environ.get("GLRN_WORKERS", min(8, os.cpu_count() or 2)))

# จังหวัด -> ภาค (ไม่บังคับ): ไฟล์ขอบเขตจังหวัด + ชื่อคอลัมน์ชื่อจังหวัด + ตาราง province_to_region_6.csv
PROVINCE_FILE  = os.environ.get("GLRN_PROVINCE_FILE") or None   # เช่น ".../provinces.gpkg"
PROVINCE_FIELD = os.environ.get("GLRN_PROVINCE_FIELD", "PROV_NAMT")
REGION_TABLE   = os.environ.get("GLRN_REGION_TABLE") or None    # province,region
GRID_CRS, GRID_X0, GRID_Y0, GRID_RES = "EPSG:6933", 9_378_000.0, 2_574_000.0, 1000.0

MAIN_FEATURES = [
    "rain_sum_1d", "rain_sum_3d", "rain_sum_7d", "rain_sum_30d", "dry_days_30d", "dry_spell_days",
    "rh_7d", "rh_last", "rh_min_7d", "rh_min_last", "tmax_7d", "tmax_last",
    "u_7d", "u_last", "v_7d", "v_last", "ws_7d", "ws_last",
    "swvl1_7d", "swvl1_last", "smap_sm_last", "smap_age",
    "lst_day_8d", "lst_day_last", "lst_day_age", "lst_night_8d", "lst_night_last", "lst_night_age",
    "ndvi", "ndvi_anom", "ndvi_z", "evi", "evi_anom", "evi_z", "ndmi_s2", "ndvi_s2", "s2_age_stamps",
]
LOCAL_FEATURES = [   # ใช้เฉพาะใน module (เวลา + ประวัติไฟ)
    "doy_sin", "doy_cos",
    "fire_n_cell_1d", "fire_n_cell_7d", "fire_n_cell_30d", "fire_n_cell_365d",
    "fire_n_nbhd_1d", "fire_n_nbhd_7d", "fire_n_nbhd_30d", "fire_n_nbhd_365d",
    "fire_frp_nbhd_1d", "fire_frp_nbhd_7d", "fire_frp_nbhd_30d", "fire_frp_nbhd_365d",
    "days_since_fire_cell", "days_since_fire_nbhd",
]
TARGETS = ["burned_h3", "burned_h5", "burned_h7"]
assert TILE % 8 == 0

# %%
# !pip -q install pyarrow geopandas rasterio   # (Colab มี pandas/pyarrow อยู่แล้ว)
# from google.colab import drive; drive.mount('/content/drive')
import json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)
NTX = -(-GRID_W // TILE)          # tiles across
files = sorted(Path(TABLE_ROOT).rglob("*.parquet"))
print(f"{len(files)} parquet files, grid {GRID_W}x{GRID_H}, tile {TILE} -> {NTX} x {-(-GRID_H // TILE)} tiles")

# %% [markdown]
# ## ขั้น 1: สแกน label ของทุกวัน → หมวดของแต่ละ tile-วัน
# อ่านแค่ `cell_id`, `origin`, `split` และ target จึงเร็วกว่าการอ่านทั้งไฟล์มาก

# %%
def scan_file(path):
    t = pq.read_table(path, columns=["cell_id", "origin", "split", *TARGETS]).to_pandas()
    origin = pd.Timestamp(t["origin"].iloc[0]).normalize()
    split = str(t["split"].iloc[0])
    if t["origin"].nunique() != 1 or t["split"].nunique() != 1:
        raise ValueError(f"{path}: more than one origin/split in a file")
    t = t.drop_duplicates("cell_id")
    r, c = np.divmod(t["cell_id"].to_numpy(np.int64), GRID_W)
    t["tile_id"] = (r // TILE) * NTX + (c // TILE)
    y = t[TARGETS]
    g = pd.DataFrame({
        "tile_id": t["tile_id"],
        "h3": y["burned_h3"].eq(1), "h5": y["burned_h5"].eq(1), "h7": y["burned_h7"].eq(1),
        "lab_ok": y.notna().all(axis=1),
    }).groupby("tile_id").agg(h3=("h3", "any"), h5=("h5", "any"), h7=("h7", "any"),
                              land=("lab_ok", "size"), labelled=("lab_ok", "sum"))
    g["category"] = np.select([g.h3, g.h5, g.h7], ["h3", "h5", "h7"], "neg")
    g = g.reset_index()
    g["date"], g["split"], g["file"] = origin.date().isoformat(), split, str(path)
    return g[["date", "split", "file", "tile_id", "category", "land", "labelled"]]

scan_path = out / "tile_scan.parquet"
if not scan_path.exists() and REUSE_SCAN_FROM and Path(REUSE_SCAN_FROM).exists():
    import shutil
    shutil.copy(REUSE_SCAN_FROM, scan_path)
    print("ใช้ผลสแกนเดิมจาก", REUSE_SCAN_FROM)
if scan_path.exists():
    scan = pd.read_parquet(scan_path)
else:
    t0, parts = time.time(), []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(scan_file, f) for f in files]
        for i, f in enumerate(as_completed(futs), 1):
            parts.append(f.result())
            if i % 200 == 0 or i == len(futs):
                print(f"  scanned {i}/{len(futs)}  ({time.time() - t0:.0f}s)")
    scan = pd.concat(parts, ignore_index=True)
    scan.to_parquet(scan_path, index=False)
if scan.duplicated(["date", "tile_id"]).any():
    raise ValueError("same date appears in more than one file")
if MONTHS:
    scan = scan[pd.to_datetime(scan["date"]).dt.month.isin(MONTHS)]
print(scan.groupby(["split", "category"]).size().unstack(fill_value=0))

# %% [markdown]
# ## ขั้น 2: เลือก tile-วัน (ไฟทุกเหตุการณ์ + neg ที่สุ่ม) และคำนวณ weight

# %%
rng = np.random.default_rng(SEED)
if SPLIT_BY_YEAR:
    yr = pd.to_datetime(scan["date"]).dt.year
    new_split = pd.Series(None, index=scan.index, dtype=object)
    for sp, years in SPLIT_BY_YEAR.items():
        new_split[yr.isin(years)] = sp
    scan = scan.assign(split=new_split).dropna(subset=["split"])
    starts = sorted((pd.to_datetime(scan.loc[scan["split"] == sp, "date"]).min(), sp) for sp in SPLIT_BY_YEAR)
    dd = pd.to_datetime(scan["date"])
    for (_, a), (b_start, _) in zip(starts[:-1], starts[1:]):
        scan = scan[~((scan["split"] == a) & (dd > b_start - pd.Timedelta(days=EMBARGO_DAYS + 1))
                      & (dd < b_start))]
        dd = pd.to_datetime(scan["date"])
    SPLITS = list(SPLIT_BY_YEAR)
    print("แบ่งตามปี:", SPLIT_BY_YEAR, f"(ตัด {EMBARGO_DAYS} วันท้ายก่อน split ถัดไป)")
    print(scan.groupby("split")["date"].agg(["min", "max", "nunique"]))
cand = scan[(scan["split"].isin(SPLITS)) &
            (scan["land"] >= MIN_LAND_FRAC * TILE * TILE) &
            (scan["labelled"] > 0)].copy()
cand["date_dt"] = pd.to_datetime(cand["date"])

# episode id: per tile, positive days separated by > EPISODE_GAP_DAYS start a new episode
pos = cand[cand["category"] != "neg"].sort_values(["split", "tile_id", "date_dt"]).copy()
gap = pos.groupby(["split", "tile_id"])["date_dt"].diff().dt.days
pos["episode"] = ((gap.isna()) | (gap > EPISODE_GAP_DAYS)).groupby([pos["split"], pos["tile_id"]]).cumsum()

# hard negatives: same tile has fire within ±window days, or a neighbouring tile has fire that day
neg_all = cand[cand["category"] == "neg"].copy()
neg_all["hard"] = False
if any(v > 0 for v in HARD_NEG_FRAC.values()) and len(pos):
    pd_ = pos[["tile_id", "date_dt"]].drop_duplicates().sort_values("date_dt")
    nq = neg_all[["tile_id", "date_dt"]].reset_index().sort_values("date_dt")
    near = []
    for direction in ["backward", "forward"]:
        m_ = pd.merge_asof(nq, pd_.rename(columns={"date_dt": "pos_dt"}), left_on="date_dt", right_on="pos_dt",
                           by="tile_id", direction=direction,
                           tolerance=pd.Timedelta(days=HARD_NEG_WINDOW_DAYS))
        near.append(m_.set_index("index")["pos_dt"].notna())
    hard_time = (near[0] | near[1]).reindex(neg_all.index, fill_value=False)
    day = (pos["date_dt"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy(np.int64)
    pos_keys = set((day * 1_000_000 + pos["tile_id"].to_numpy(np.int64)).tolist())
    nday = (neg_all["date_dt"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy(np.int64)
    tx, ty = neg_all["tile_id"].to_numpy(np.int64) % NTX, neg_all["tile_id"].to_numpy(np.int64) // NTX
    hard_nb = np.zeros(len(neg_all), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            nx, ny = tx + dx, ty + dy
            ok_ = (nx >= 0) & (nx < NTX) & (ny >= 0)
            keys = nday * 1_000_000 + ny * NTX + nx
            hard_nb |= ok_ & np.fromiter((k in pos_keys for k in keys.tolist()), bool, len(keys))
    neg_all["hard"] = hard_time.to_numpy() | hard_nb
    print("neg แบบ hard ต่อ split:", neg_all.groupby("split")["hard"].mean().round(3).to_dict())

picked, summary = [], []
for split in SPLITS:
    p = pos[pos["split"] == split]
    if POS_MODE[split] == "all":
        sel = p.copy(); sel["weight"] = 1.0
    else:   # keep every episode; at most MAX_PER_EPISODE days per (tile, episode, category)
        parts = []
        for _, g in p.groupby(["tile_id", "episode", "category"], sort=False):
            k = min(MAX_PER_EPISODE, len(g))
            s_ = g.iloc[rng.choice(len(g), k, replace=False)].copy()
            s_["weight"] = len(g) / k                 # inverse inclusion probability
            parts.append(s_)
        sel = pd.concat(parts) if parts else p.iloc[:0].assign(weight=1.0)
    picked.append(sel.drop(columns=["episode"]))
    for cat in ["h3", "h5", "h7"]:
        summary.append({"split": split, "category": cat, "available": int((p["category"] == cat).sum()),
                        "picked": int((sel["category"] == cat).sum()),
                        "episodes": int(p[p["category"] == cat].groupby(["tile_id", "episode"]).ngroups),
                        "weight_mean": float(sel.loc[sel["category"] == cat, "weight"].mean())})
    n = neg_all[neg_all["split"] == split]
    total = min(NEG_TILES[split], len(n))
    frac = HARD_NEG_FRAC.get(split, 0.0)
    if frac > 0:
        kh = min(round(total * frac), int(n["hard"].sum()))
        ke = min(total - kh, int((~n["hard"]).sum()))
        strata = [("hard", n[n["hard"]], kh), ("easy", n[~n["hard"]], ke)]
    else:
        strata = [("all", n, total)]
    for name_, nn, k in strata:
        s_ = nn.iloc[rng.choice(len(nn), k, replace=False)].copy()
        s_["weight"] = len(nn) / max(k, 1)              # inverse inclusion probability within the stratum
        s_["neg_stratum"] = name_
        picked.append(s_)
        summary.append({"split": split, "category": f"neg ({name_})", "available": len(nn), "picked": k,
                        "episodes": None, "weight_mean": len(nn) / max(k, 1)})
index = (pd.concat(picked, ignore_index=True).drop(columns=["date_dt", "hard"], errors="ignore")
         .sort_values(["date", "tile_id"]))
summary = pd.DataFrame(summary)
index.drop(columns=["file"]).to_csv(out / "tile_index.csv", index=False)
summary.to_csv(out / "summary.csv", index=False)
print(summary.to_string(index=False))
per_tile_mb = ((len(MAIN_FEATURES) + len(LOCAL_FEATURES)) * 2 + 6) * TILE * TILE / 1e6
print("\nRAM ที่ notebook 2 จะใช้โดยประมาณ:",
      {sp: f"{(index['split'] == sp).sum() * per_tile_mb / 1e3:.1f} GB" for sp in SPLITS},
      f"รวม {len(index) * per_tile_mb / 1e3:.1f} GB")
est_rows = int(index["land"].sum())
print(f"\n{len(index):,} tile-days, ~{est_rows:,} rows "
      f"(~{est_rows * (len(MAIN_FEATURES) + len(LOCAL_FEATURES) + 10) * 7 / 1e9:.1f} GB csv before gzip)")

# %% [markdown]
# ## ขั้น 3 (ไม่บังคับ): ภาค ของแต่ละ cell จากขอบเขตจังหวัด

# %%
region_of_cell, region_names = None, {}
if PROVINCE_FILE and REGION_TABLE:
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    gdf = gpd.read_file(PROVINCE_FILE).to_crs(GRID_CRS)
    p2r = pd.read_csv(REGION_TABLE)
    p2r = dict(zip(p2r.iloc[:, 0].astype(str).str.strip(), p2r.iloc[:, 1].astype(str)))
    regions = sorted(set(p2r.values()))
    rid = {r: i + 1 for i, r in enumerate(regions)}
    names = gdf[PROVINCE_FIELD].astype(str).str.strip()
    missing = sorted(set(names) - set(p2r))
    if missing:
        print("จังหวัดที่ไม่พบในตาราง (จะได้ภาค = 0):", missing)
    shapes = [(geom, rid.get(p2r.get(n, ""), 0)) for geom, n in zip(gdf.geometry, names)]
    raster = rasterize(shapes, out_shape=(GRID_H, GRID_W), dtype="int16", fill=0,
                       transform=from_origin(GRID_X0, GRID_Y0, GRID_RES, GRID_RES))
    region_of_cell = raster.ravel()                    # index by cell_id
    region_names = {i: r for r, i in rid.items()}
    print("ภาค:", region_names)
else:
    print("ข้าม: ไม่ได้ตั้ง PROVINCE_FILE/REGION_TABLE (notebook 2 จะมีแค่ module ระดับประเทศ)")

# %% [markdown]
# ## ขั้น 4: เขียน CSV (1 ไฟล์ต่อวัน แยกตาม split)

# %%
COLS = ["cell_id", *MAIN_FEATURES, *LOCAL_FEATURES, *TARGETS]

def write_day(file, date, split, tiles, weights, cats):
    dst = out / "csv" / split / f"{date}.csv.gz"
    if dst.exists():
        return date, -1
    t = pq.read_table(file, columns=COLS).to_pandas()
    t = t.drop_duplicates("cell_id")                                  # ตัดแถวซ้ำ
    r, c = np.divmod(t["cell_id"].to_numpy(np.int64), GRID_W)
    tid = (r // TILE) * NTX + (c // TILE)
    keep = np.isin(tid, tiles)
    t = t[keep]
    tid = tid[keep]
    lut_w, lut_c = dict(zip(tiles, weights)), dict(zip(tiles, cats))
    t.insert(0, "tile_id", tid)
    t.insert(0, "date", date)
    t["weight"] = [lut_w[x] for x in tid]
    t["category"] = [lut_c[x] for x in tid]
    if region_of_cell is not None:
        t["region"] = region_of_cell[t["cell_id"].to_numpy(np.int64)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    t.to_csv(tmp, index=False, float_format="%.5g", compression="gzip")
    os.replace(tmp, dst)
    return date, len(t)

jobs = [(g["file"].iloc[0], date, g["split"].iloc[0], g["tile_id"].to_numpy(),
         g["weight"].to_numpy(), g["category"].to_numpy())
        for date, g in index.groupby("date")]
t0, n_rows = time.time(), 0
with ProcessPoolExecutor(WORKERS) as ex:
    futs = [ex.submit(write_day, *j) for j in jobs]
    for i, f in enumerate(as_completed(futs), 1):
        _, n = f.result()
        n_rows += max(n, 0)
        if i % 100 == 0 or i == len(futs):
            print(f"  wrote {i}/{len(futs)} days  ({time.time() - t0:.0f}s)")

meta = {"grid_w": GRID_W, "grid_h": GRID_H, "tile": TILE, "ntx": NTX,
        "main_features": MAIN_FEATURES, "local_features": LOCAL_FEATURES, "targets": TARGETS,
        "neg_tiles": NEG_TILES, "pos_mode": POS_MODE, "max_per_episode": MAX_PER_EPISODE,
        "episode_gap_days": EPISODE_GAP_DAYS, "min_land_frac": MIN_LAND_FRAC, "months": MONTHS,
        "region_names": region_names, "seed": SEED, "hard_neg_frac": HARD_NEG_FRAC,
        "hard_neg_window_days": HARD_NEG_WINDOW_DAYS, "split_by_year": SPLIT_BY_YEAR, "embargo_days": EMBARGO_DAYS,
        "grid_geo": {"crs": GRID_CRS, "x0": GRID_X0, "y0": GRID_Y0, "res": GRID_RES}}
(out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
size = sum(p.stat().st_size for p in (out / "csv").rglob("*.csv.gz")) / 1e9
print(f"\nเสร็จ: {size:.2f} GB (gzip) ใน {out / 'csv'}")

# %% [markdown]
# ## แพ็กไฟล์ไว้ดาวน์โหลด (ใช้เมื่อ OUT_DIR อยู่บนดิสก์ของ Colab ไม่ใช่ Drive)
# แยกเป็น zip ละ split ละปี (แต่ละไฟล์ไม่ใหญ่เกินไป ดาวน์โหลดง่าย) + zip เล็กของ meta
# ดาวน์โหลด: แถบซ้าย ไอคอนโฟลเดอร์ → `/content/glrn_download/` → คลิกขวาแต่ละไฟล์ → Download
# บนเครื่อง: แตกทุก zip ไว้ในโฟลเดอร์เดียวกัน จะได้ `glrn_csv_v3/` ที่มี meta.json, tile_index.csv, csv/... ครบ
# **ดาวน์โหลดให้ครบก่อนปิด Colab** เพราะดิสก์ของ Colab จะหายเมื่อ runtime ถูกตัด

# %%
PACK_FOR_DOWNLOAD = not str(out).startswith("/content/drive")
if PACK_FOR_DOWNLOAD:
    import zipfile
    dl = Path("/content/glrn_download") if Path("/content").exists() else out.parent / "glrn_download"
    dl.mkdir(parents=True, exist_ok=True)
    root = out.name                                   # paths inside zip start with glrn_csv_v3/
    made = []
    with zipfile.ZipFile(dl / f"{root}__meta.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["meta.json", "tile_index.csv", "summary.csv"]:
            if (out / f).exists():
                z.write(out / f, f"{root}/{f}")
    made.append(dl / f"{root}__meta.zip")
    for split_dir in sorted((out / "csv").iterdir()):
        files_ = sorted(split_dir.glob("*.csv.gz"))
        for year in sorted({f.name[:4] for f in files_}):
            zp = dl / f"{root}__{split_dir.name}_{year}.zip"
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:   # csv.gz is already compressed
                for f in files_:
                    if f.name.startswith(year):
                        z.write(f, f"{root}/csv/{split_dir.name}/{f.name}")
            made.append(zp)
    for zp in made:
        print(f"{zp.stat().st_size / 1e9:6.2f} GB  {zp}")
    print(f"รวม {sum(z.stat().st_size for z in made) / 1e9:.2f} GB ใน {dl}")

# %% [markdown]
# ## ตรวจผล: สัดส่วน label ใน CSV เทียบกับของจริง

# %%
chk, cats = [], []
for split in SPLITS:
    fs = sorted((out / "csv" / split).glob("*.csv.gz"))
    if not fs:
        continue
    sample = pd.concat(pd.read_csv(f, usecols=[*TARGETS, "weight", "category"]) for f in
                       fs[:: max(1, len(fs) // 40)])
    for tgt in TARGETS:
        ok = sample[tgt].notna()
        y, w = sample.loc[ok, tgt], sample.loc[ok, "weight"]
        chk.append({"split": split, "target": tgt,
                    "positive_rate_in_csv": y.mean(),
                    "positive_rate_weighted(≈จริง)": (y * w).sum() / w.sum()})
    cats.append(sample["category"].value_counts().rename(split))
print(pd.DataFrame(chk).to_string(index=False))
print("\nแถวต่อกลุ่ม (จากไฟล์ที่สุ่มอ่าน):")
print(pd.concat(cats, axis=1).fillna(0).astype(int))
