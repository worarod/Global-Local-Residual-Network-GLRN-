# %% [markdown]
# # GLRN 2/2: เทรน main + module จาก CSV, แสดงผล และบันทึกโมเดล
#
# - **main**: U-Net หลาย head (h3/h5/h7) ใช้เฉพาะปัจจัยธรรมชาติ เทรนครั้งเดียวแล้ว freeze
# - **module**: residual net เล็ก ๆ ต่อท้าย main ทีละระดับ `country → region` (ภาค)
#   ใช้ embedding ของ main + logit เดิม + feature ท้องถิ่น (เวลา, ประวัติไฟ)
#   `z = z_main + Δz_country + Δz_region`  โดย module ไหนไม่มีก็ข้ามไป
# - เก็บ module ไว้เฉพาะเมื่อ PR-AUC ในพื้นที่ของมันดีขึ้นจริง
#
# **การแบ่งข้อมูล**
# | ใช้ทำอะไร | ข้อมูล |
# |---|---|
# | เทรน main | `train` |
# | เลือก epoch ที่ดีที่สุดของ main | `validation` ทั้งหมด |
# | เทรน module | `validation` สัปดาห์คู่ |
# | ตัดสินว่าเก็บ module ไหม | `validation` สัปดาห์คี่ |
# | ผลสุดท้าย | `test` |
#
# แบ่ง module แบบสลับสัปดาห์ เพื่อให้ทั้งสองฝั่งมีฤดูไฟเหมือนกัน (ถ้าแบ่งตามวันที่ ฝั่งหนึ่งจะเป็นหน้าฝนทั้งหมด)
#
# ค่า PR-AUC ทั้งหมดถ่วงด้วย `weight` จาก notebook 1 เพื่อให้ใกล้สัดส่วนไฟจริง และไม่นับ `EDGE` cell ริมขอบ tile
#
# **กัน overfit**: dropout, weight decay, กลับภาพ (flip) พร้อมกลับเครื่องหมายลม u/v, หยุดเทรนเองเมื่อ val ไม่ดีขึ้น
#
# **รันบนเครื่องตัวเอง (VS Code + Jupyter)**: ข้อมูลอยู่ใน RAM แล้วส่งขึ้น GPU ทีละ batch
# จึงใช้กับการ์ด 8–12 GB ได้ ถ้า GPU memory ไม่พอให้ลด `BATCH`
#
# ติดตั้งครั้งแรก (ใน terminal ของ VS Code):
# ```
# pip install torch --index-url https://download.pytorch.org/whl/cu124
# pip install pandas pyarrow scikit-learn matplotlib lightgbm ipykernel
# ```

# %%
# ---------------- ตั้งค่า ----------------
import os
# โฟลเดอร์ที่ได้จาก notebook 1 (มี meta.json, tile_index.csv, csv/...)
# Windows ใช้ r"..." เช่น r"D:\wildfire\glrn_csv" หรือ r"G:\My Drive\glrn_csv" (Google Drive for desktop)
# ค่าที่ตั้งไว้ในไฟล์ glrn_local_config.json (โฟลเดอร์เดียวกับ notebook) จะถูกใช้ก่อน
# notebook เวอร์ชันใหม่จึงไม่ต้องตั้ง path ซ้ำ ตัวอย่างไฟล์:
#   {"CSV_DIR": "D:/wildfire/glrn_csv_v2", "OUT_DIR": "D:/wildfire/glrn_runs/exp7",
#    "BATCH": 16, "BASE_CH": 24, "SEED": 42, "STATIC_FILE": "D:/wildfire/terrain_1km.parquet",
#    "MODULE_STATIC_FILE": "D:/wildfire/human_static_1km.parquet",
#    "DROP_FEATURE_GROUPS": ["rain/dryness"]}
import json as _json
from pathlib import Path as _P
_LOCAL_CFG = {}
if _P("glrn_local_config.json").exists():
    _LOCAL_CFG = _json.loads(_P("glrn_local_config.json").read_text(encoding="utf-8"))
    print("ใช้ค่าจาก glrn_local_config.json:", _LOCAL_CFG)
def _cfg(key, env, default):
    return os.environ.get(env) or _LOCAL_CFG.get(key) or default

def _find_csv_dir():
    """โฟลเดอร์ CSV ที่มี meta.json และครบ train/validation/test (เลือกเวอร์ชันใหม่สุดก่อน)."""
    for name in ["glrn_csv_v3", "glrn_csv_v2", "glrn_csv"]:
        d = _P(name)
        if (d / "meta.json").exists() and all(any((d / "csv" / sp).glob("*.csv.gz"))
                                              for sp in ["train", "validation", "test"]):
            return str(d)
    return "./glrn_csv"

CSV_DIR = _cfg("CSV_DIR", "GLRN_CSV_DIR", None) or _find_csv_dir()
OUT_DIR = _cfg("OUT_DIR", "GLRN_RUN_DIR", r"./glrn_runs/exp1")
EPOCHS        = int(os.environ.get("GLRN_EPOCHS", 60))      # สูงสุด; หยุดก่อนได้ด้วย PATIENCE
PATIENCE      = int(os.environ.get("GLRN_PATIENCE", 8))     # val ไม่ดีขึ้นกี่ epoch แล้วหยุด
BATCH         = int(_cfg("BATCH", "GLRN_BATCH", 32))   # GPU 12 GB: 32, ถ้า out of memory ลดเป็น 16
LR            = 3e-4
WEIGHT_DECAY  = 1e-2
DROPOUT       = 0.15
AUGMENT       = True        # flip ซ้าย-ขวา / บน-ล่าง พร้อมกลับเครื่องหมาย u / v
EDGE          = 4           # ไม่นับ loss และคะแนนใน 4 cell ริมขอบ tile
BASE_CH, DEPTH = int(_cfg("BASE_CH", "GLRN_BASE", 24)), 4   # exp6: 24 ดีกว่า 32 (overfit ช้ากว่า)
FOCAL_GAMMA   = 2.0
# เทรน main หลายแบบแล้วเลือกตัวที่ val ดีที่สุด (module จะต่อกับตัวที่ชนะ)
#   loss       : "focal" หรือ "bce"
#   pos_weight : "none" = ไม่มี class weight, "sqrt" = sqrt(neg/pos) แยกแต่ละ horizon, หรือใส่ตัวเลขเอง เช่น 3.0
EXPERIMENTS = [
    {"name": "focal_no_cw",   "loss": "focal", "pos_weight": "none"},
    # {"name": "focal_cw_sqrt", "loss": "focal", "pos_weight": "sqrt"},   # ลองแล้ว 2 รอบ ไม่ช่วย
    # {"name": "bce_cw_sqrt", "loss": "bce",   "pos_weight": "sqrt"},   # เปิดได้ถ้าอยากลองเพิ่ม
]
POS_WEIGHT_CAP = 50.0
MODULE_EPOCHS = int(os.environ.get("GLRN_MODULE_EPOCHS", 20))
MODULE_PATIENCE = 5
MODULE_LR, MODULE_HIDDEN, MODULE_DZ_L2 = 1e-3, 64, 1e-4
# ข้อมูลที่ใช้เทรน module:
#   "val_even"        = validation สัปดาห์คู่ (สะอาดที่สุด แต่ข้อมูลน้อย)
#   "train+val_even"  = เพิ่ม train ทั้งหมด (ข้อมูลมากขึ้น ~4 เท่า; main เคยเห็น train แต่ไม่เคยเห็น feature ท้องถิ่น)
MODULE_TRAIN_DATA = os.environ.get("GLRN_MODULE_DATA", "train+val_even")
MODULE_MIN_POS_PIXELS = int(os.environ.get("GLRN_MODULE_MIN_POS", 500))
MODULE_MIN_GAIN = 0.001          # เก็บ module เมื่อ PR-AUC ดีขึ้นเกินค่านี้
SEED = int(_cfg("SEED", "GLRN_SEED", 42))   # รันหลาย seed (OUT_DIR คนละโฟลเดอร์) แล้วรวมด้วย notebook 3
# EMA: เก็บค่าเฉลี่ยเคลื่อนที่ของ weight ไว้ใช้วัดผลและบันทึก (val แกว่งมาก ค่าเฉลี่ยนิ่งกว่าเลือก epoch เดียว)
USE_EMA   = bool(_LOCAL_CFG.get("USE_EMA", True))
EMA_DECAY = float(_LOCAL_CFG.get("EMA_DECAY", 0.999))
# ถ้า RAM เครื่องไม่พอ: โหลดแค่บางส่วนของแต่ละ split (สุ่มเท่า ๆ กันทุกกลุ่ม จึงไม่เสียสมดุล label)
# ข้อมูลใช้ RAM ราว 0.46 MB ต่อ tile (tile 64) ดูตัวเลขที่พิมพ์ออกมาก่อนโหลด
LOAD_FRACTION = {"train": 1.0, "validation": 1.0, "test": 1.0}
# ตัดวันที่เกือบซ้ำใน train ตอนโหลด (ใช้กับข้อมูลชุดเก่า เช่น glrn_csv_v2 ได้ ไม่ต้องรัน notebook 1 ใหม่)
# None = ไม่ตัด, 2 หรือ 3 = เก็บไม่เกินกี่วันต่อ (tile, เหตุการณ์ไฟ, กลุ่ม h3/h5/h7)
TRAIN_MAX_PER_EPISODE = 2
# ข้อมูลภูมิประเทศคงที่ (ไม่บังคับ): terrain_1km.parquet ของทีม (NASADEM: ความสูง, ความลาดชัน, ทิศลาด)
# อยู่ใน Drive: wildfire_thailand_v3/spread_preparation_v1_3_4/terrain/terrain_1km.parquet  (เว้นว่าง = ไม่ใช้)
STATIC_FILE = _cfg("STATIC_FILE", "GLRN_STATIC_FILE", r"")
# ข้อมูลคงที่ฝั่ง "คน" สำหรับ module เท่านั้น (ไม่เข้า main): จาก notebook 0 (land cover, ประชากร,
# ระยะถึงชุมชน, สถิติไฟรายเดือน 2001–2020) คอลัมน์ที่ลงท้าย _m01.._m12 จะเลือกเฉพาะเดือนของวันนั้น
MODULE_STATIC_FILE = _cfg("MODULE_STATIC_FILE", "GLRN_MODULE_STATIC_FILE", r"")
SAVE_PREDICTIONS = True     # เก็บ logit ของ val/test (pred_*.npz) ไว้รวมหลาย seed ใน notebook 3
TOLERANCE_CELLS = 1         # วัด recall แบบยอมให้คลาด 1 cell (label MCD64A1 คลาดเคลื่อนได้ ~500 m–1 km)
for _k in ["TRAIN_MAX_PER_EPISODE", "EPOCHS", "PATIENCE"]:
    if _k in _LOCAL_CFG:
        globals()[_k] = _LOCAL_CFG[_k]
if "DROP_FEATURE_GROUPS" in _LOCAL_CFG:
    pass   # (applied below)
# ตัดกลุ่ม feature ออกจาก main (ชื่อกลุ่มตาม FEATURE_GROUPS เช่น ["soil moisture"])
DROP_FEATURE_GROUPS = _LOCAL_CFG.get("DROP_FEATURE_GROUPS", [])
RUN_LIGHTGBM = True
print(f"CSV_DIR = {CSV_DIR}\nOUT_DIR = {OUT_DIR}\nSTATIC_FILE = {STATIC_FILE or '(ไม่ใช้)'}\n"
      f"MODULE_STATIC_FILE = {MODULE_STATIC_FILE or '(ไม่ใช้)'}\n"
      f"BATCH = {BATCH}, BASE_CH = {BASE_CH}, SEED = {SEED}, EMA = {USE_EMA}, DROP = {DROP_FEATURE_GROUPS}")
# RUN_LIGHTGBM: เทรน LightGBM ด้วย feature ชุดเดียวกันเพื่อเทียบบน test เดียวกัน
LGBM_MAX_NEG = 3_000_000     # จำนวน pixel ไม่มีไฟสูงสุดที่สุ่มมาเทรน LightGBM
# ผล LightGBM baseline ของทีม (validation, weighted) ไว้เทียบคร่าว ๆ
# การเลือก threshold สำหรับ confusion matrix (เลือกจาก validation เสมอ):
#   "recall" = threshold ที่ทำให้ recall บน validation ได้อย่างน้อย TARGET_RECALL (เน้นไม่ปล่อยไฟหลุด)
#   "f1"     = threshold ที่ F1 สูงสุด
THRESHOLD_MODE = "recall"
TARGET_RECALL  = 0.70
ALERT_BUDGETS  = [0.01, 0.05, 0.10, 0.20]   # สัดส่วนพื้นที่ที่ยอมให้แจ้งเตือนต่อวัน
RUN_PERM_IMPORTANCE = True                  # วัดความสำคัญของ feature แต่ละกลุ่ม (บน validation)
PERM_REPEATS = 2                            # สลับกี่รอบแล้วเฉลี่ย (มากขึ้น = นิ่งขึ้น แต่ช้าขึ้น)
BASELINE_PR_AUC = {"burned_h3": 0.0157, "burned_h5": 0.0243, "burned_h7": 0.0346}

# %%
import copy, json, math, re, time, uuid, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
_THAI_FONTS = ["Tahoma", "Leelawadee UI", "Leelawadee", "TH Sarabun New", "Noto Sans Thai",
               "Noto Sans Thai Looped", "Loma", "Garuda", "Sarabun"]
_have = {f.name for f in _fm.fontManager.ttflist}
_thai = next((f for f in _THAI_FONTS if f in _have), None)
if _thai:
    plt.rcParams["font.family"] = [_thai, "DejaVu Sans"]
    print("ฟอนต์ไทยในกราฟ:", _thai)
else:
    print("ไม่พบฟอนต์ไทย: ข้อความไทยในกราฟอาจเป็นสี่เหลี่ยม (pip install หรือติดตั้งฟอนต์ Noto Sans Thai)")
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

torch.manual_seed(SEED); np.random.seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else None
run = Path(OUT_DIR); (run / "figures").mkdir(parents=True, exist_ok=True)
meta = json.loads(Path(CSV_DIR, "meta.json").read_text())
MAIN, LOCAL, TARGETS, T = meta["main_features"], meta["local_features"], meta["targets"], meta["tile"]
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

# %% [markdown]
# ## โหลด CSV → tile tensor
# แต่ละ tile-วัน กลายเป็นภาพ `C × TILE × TILE` (ช่องที่ไม่ใช่แผ่นดิน = ว่าง)

# %%
LOG1P = {c for c in MAIN + LOCAL if c.startswith(("rain_sum", "fire_n_", "fire_frp_", "days_since"))}
CLIP = {"ndvi_z": (-10, 10), "evi_z": (-10, 10)}
MISSING_FLAGS = ["lst_day_8d", "lst_night_8d", "smap_sm_last", "ndmi_s2", "ndvi", "days_since_fire_cell"]

def transform(df):
    for c in MAIN + LOCAL:
        v = df[c].to_numpy(np.float32)
        if c in LOG1P:
            v = np.log1p(np.clip(v, 0, None))
        if c in CLIP:
            v = np.clip(v, *CLIP[c])
        df[c] = v
    return df

def tile_counts():
    """จำนวน tile ต่อ split จาก tile_index.csv (ไม่มีก็นับจากไฟล์ CSV)."""
    p = Path(CSV_DIR, "tile_index.csv")
    if p.exists():
        return pd.read_csv(p).groupby("split").size().to_dict()
    out = {}
    for split in ["train", "validation", "test"]:
        n = 0
        for f in Path(CSV_DIR, "csv", split).glob("*.csv.gz"):
            n += pd.read_csv(f, usecols=["tile_id"])["tile_id"].nunique()
        out[split] = n
    return out

COUNTS = tile_counts()
KEEP = {}                                   # split -> set of (date, tile_id) to load
_ti = Path(CSV_DIR, "tile_index.csv")
if _ti.exists():
    _idx = pd.read_csv(_ti)
    if TRAIN_MAX_PER_EPISODE:
        tr = _idx[_idx["split"] == "train"].copy()
        tr["d"] = pd.to_datetime(tr["date"])
        pos_ = tr[tr["category"] != "neg"].sort_values(["tile_id", "d"])
        gap_ = pos_.groupby("tile_id")["d"].diff().dt.days
        pos_["ep"] = ((gap_.isna()) | (gap_ > 7)).groupby(pos_["tile_id"]).cumsum()
        kept = (pos_.sample(frac=1.0, random_state=SEED)
                    .groupby(["tile_id", "ep", "category"]).head(TRAIN_MAX_PER_EPISODE))
        tr_keep = pd.concat([kept, tr[tr["category"] == "neg"]])
        print(f"train: เก็บ {len(kept):,} จาก {len(pos_):,} tile-วัน ที่มีไฟ "
              f"({pos_.groupby(['tile_id', 'ep']).ngroups:,} เหตุการณ์), neg {int((tr['category'] == 'neg').sum()):,}")
        _idx = pd.concat([_idx[_idx["split"] != "train"], tr_keep.drop(columns=["d", "ep"], errors="ignore")])
        KEEP["train"] = set(zip(tr_keep["date"].astype(str), tr_keep["tile_id"].astype(int)))
        COUNTS["train"] = len(tr_keep)
    for sp, g in _idx.groupby("split"):
        frac = LOAD_FRACTION.get(sp, 1.0)
        if frac < 1.0:
            g = g.sample(frac=frac, random_state=SEED)
            KEEP[sp] = set(zip(g["date"].astype(str), g["tile_id"].astype(int)))
            COUNTS[sp] = len(g)
per_tile_mb = (len(MAIN) + len(LOCAL)) * T * T * 2 / 1e6 + (len(TARGETS) + 1 + 2) * T * T / 1e6
need = sum(COUNTS.get(sp, 0) for sp in ["train", "validation", "test"]) * per_tile_mb / 1e3
print("tiles to load:", {sp: COUNTS.get(sp, 0) for sp in ["train", "validation", "test"]},
      f"-> ~{need:.1f} GB RAM")
try:
    import psutil
    avail = psutil.virtual_memory().available / 1e9
    print(f"RAM ว่างตอนนี้: {avail:.1f} GB")
    if need > 0.8 * avail:
        print("⚠ RAM อาจไม่พอ: ลด LOAD_FRACTION (เช่น train 0.5) แล้วรัน cell นี้ใหม่")
except ImportError:
    pass

def load_split(split):
    """อ่าน CSV ของ split แล้วเติมลง array ที่จองไว้ล่วงหน้า (ไม่ใช้ RAM ซ้อนสองเท่า)."""
    files = sorted(Path(CSV_DIR, "csv", split).glob("*.csv.gz"))
    n = COUNTS.get(split, 0)
    if not files or n == 0:
        raise FileNotFoundError(f"ไม่พบ CSV ของ {split} ใน {Path(CSV_DIR, 'csv', split)}")
    X = np.full((n, len(MAIN), T, T), np.nan, np.float16)
    L = np.full((n, len(LOCAL), T, T), np.nan, np.float16)
    Y = np.full((n, len(TARGETS), T, T), 255, np.uint8)
    LAND = np.zeros((n, T, T), bool)
    REG = np.zeros((n, T, T), np.int16)
    info, k, has_region, t0 = [], 0, False, time.time()
    for i, f in enumerate(files):
        df = transform(pd.read_csv(f))
        has_region = has_region or "region" in df.columns
        r, c = np.divmod(df["cell_id"].to_numpy(np.int64), meta["grid_w"])
        df["lr"], df["lc"] = r % T, c % T
        keep = KEEP.get(split)
        for tid, g in df.groupby("tile_id", sort=True):
            if keep is not None and (str(g["date"].iloc[0]), int(tid)) not in keep:
                continue
            if k >= n:
                raise ValueError("CSV มี tile มากกว่าใน tile_index.csv: ลบ tile_index.csv แล้วรันใหม่")
            lr, lc = g["lr"].to_numpy(), g["lc"].to_numpy()
            X[k][:, lr, lc] = g[MAIN].to_numpy(np.float32).T
            L[k][:, lr, lc] = g[LOCAL].to_numpy(np.float32).T
            yy = g[TARGETS].to_numpy(np.float32).T
            Y[k][:, lr, lc] = np.where(np.isnan(yy), 255, yy > 0).astype(np.uint8)
            LAND[k][lr, lc] = True
            if "region" in g:
                REG[k][lr, lc] = g["region"].to_numpy()
            info.append((g["date"].iloc[0], tid, float(g["weight"].iloc[0]), g["category"].iloc[0]))
            k += 1
        if (i + 1) % 200 == 0:
            print(f"  {split}: {i + 1}/{len(files)} files ({time.time() - t0:.0f}s)")
    info = pd.DataFrame(info, columns=["date", "tile_id", "weight", "category"])
    print(f"{split}: {k:,} tiles from {len(files)} days ({time.time() - t0:.0f}s)")
    return {"x": torch.from_numpy(X[:k]), "l": torch.from_numpy(L[:k]), "y": torch.from_numpy(Y[:k]),
            "land": torch.from_numpy(LAND[:k]), "region": torch.from_numpy(REG[:k]),
            "w": torch.tensor(info["weight"].to_numpy(), dtype=torch.float32),
            "info": info, "has_region": has_region}

data = {s: load_split(s) for s in ["train", "validation", "test"]}
HAS_REGION = data["train"]["has_region"]
REGION_NAMES = {int(k): v for k, v in meta.get("region_names", {}).items()}
LEVELS = ["country"] + (["region"] if HAS_REGION else [])
print("module levels:", LEVELS)

# %%
# สถิติ normalise จาก train เท่านั้น
def channel_stats(x, chunk=512):
    C = x.shape[1]
    n, s1, s2 = torch.zeros(C, dtype=torch.float64), torch.zeros(C, dtype=torch.float64), torch.zeros(C, dtype=torch.float64)
    for i in range(0, len(x), chunk):                     # ทีละก้อน กัน RAM เต็ม
        v = x[i:i + chunk].double().permute(1, 0, 2, 3).reshape(C, -1)
        fin = torch.isfinite(v)
        z = torch.where(fin, v, torch.zeros_like(v))
        n += fin.sum(1); s1 += z.sum(1); s2 += (z * z).sum(1)
    n = n.clamp(min=1)
    mean = s1 / n
    std = (s2 / n - mean ** 2).clamp(min=0).sqrt() + 1e-6
    return mean.float(), std.float()

mean_m, std_m = channel_stats(data["train"]["x"])
mean_l, std_l = channel_stats(data["train"]["l"])
flag_m = [MAIN.index(c) for c in MISSING_FLAGS if c in MAIN]
flag_l = [LOCAL.index(c) for c in MISSING_FLAGS if c in LOCAL]
norm = {"main": MAIN, "local": LOCAL, "mean_main": mean_m.tolist(), "std_main": std_m.tolist(),
        "mean_local": mean_l.tolist(), "std_local": std_l.tolist(), "log1p": sorted(LOG1P),
        "clip": CLIP, "missing_flags": MISSING_FLAGS, "targets": TARGETS, "tile": T}
(run / "normalization.json").write_text(json.dumps(norm, indent=1))
# ข้อมูลอยู่ใน RAM (CPU) ส่งขึ้น GPU ทีละ batch
ram_gb = sum(t.numel() * t.element_size() for d in data.values()
             for t in [d["x"], d["l"], d["y"], d["land"], d["region"]]) / 1e9
print(f"ข้อมูลใน RAM: {ram_gb:.1f} GB")
mm, sm = mean_m.to(dev)[None, :, None, None], std_m.to(dev)[None, :, None, None]
ml, sl = mean_l.to(dev)[None, :, None, None], std_l.to(dev)[None, :, None, None]

FEATURE_GROUPS = {
    "rain/dryness": [c for c in MAIN if c.startswith(("rain_sum", "dry_"))],
    "humidity": [c for c in MAIN if c.startswith("rh_")],
    "temperature": [c for c in MAIN if c.startswith("tmax_")],
    "wind": [c for c in MAIN if c.startswith(("u_", "v_", "ws_"))],
    "soil moisture": [c for c in MAIN if c.startswith(("swvl1", "smap"))],
    "LST day": [c for c in MAIN if c.startswith("lst_day")],
    "LST night": [c for c in MAIN if c.startswith("lst_night")],
    "MODIS vegetation": [c for c in MAIN if c.startswith(("ndvi", "evi")) and not c.endswith("_s2")],
    "Sentinel-2": [c for c in MAIN if c.endswith("_s2") or c.startswith("s2_")],
}
unknown = [g for g in DROP_FEATURE_GROUPS if g not in FEATURE_GROUPS]
if unknown:
    raise ValueError(f"ไม่รู้จักกลุ่ม {unknown}; มีแค่ {list(FEATURE_GROUPS)}")
DROP_IDX = sorted(MAIN.index(c) for g in DROP_FEATURE_GROUPS for c in FEATURE_GROUPS[g])
DROP_FLAG_POS = [k for k, j in enumerate(flag_m) if j in DROP_IDX]
KEEP_MAIN = [j for j in range(len(MAIN)) if j not in DROP_IDX]
if DROP_IDX:
    print("ตัดออกจาก main:", [MAIN[j] for j in DROP_IDX])

# ---- static rasters on the grid (normalised), cropped per tile in get_batch ----
NTX = meta.get("ntx", -(-meta["grid_w"] // T))
NTY = -(-meta["grid_h"] // T)
MONTHLY = re.compile(r"^(.*)_m(0[1-9]|1[0-2])$")

def load_static_raster(path):
    """parquet (cell_id + numeric columns) -> normalised raster [C, NTY*T, NTX*T], names, stats.
    Columns <prefix>_m01..m12 share one mean/std so the month picked later is comparable."""
    df = pd.read_parquet(path)
    names = [c for c in df.columns if c != "cell_id" and "valid" not in c
             and pd.api.types.is_numeric_dtype(df[c])]
    R = np.full((len(names), NTY * T, NTX * T), np.nan, np.float32)
    r_, c_ = np.divmod(df["cell_id"].to_numpy(np.int64), meta["grid_w"])
    ok_ = (r_ < NTY * T) & (c_ < NTX * T)
    vals = {}
    for c in names:
        v = np.array(df[c], dtype=np.float32)          # own copy (pandas copy-on-write)
        v[v <= -9999] = np.nan
        vals[c] = v
    stats = {}
    for c in names:
        m = MONTHLY.match(c)
        key = m.group(1) if m else c
        if key not in stats:
            pool = np.concatenate([vals[k] for k in names if (MONTHLY.match(k) or [None, k])[1] == key])
            stats[key] = (float(np.nanmean(pool)), float(np.nanstd(pool)) + 1e-6)
    for k_, c in enumerate(names):
        m = MONTHLY.match(c)
        mu, sd = stats[m.group(1) if m else c]
        R[k_, r_[ok_], c_[ok_]] = (vals[c][ok_] - mu) / sd
    return torch.from_numpy(np.nan_to_num(R, nan=0.0)), names, stats

STATIC, STATIC_CPU, ST_NAMES, ST_EAST, ST_NORTH = None, None, [], [], []
if STATIC_FILE:
    STATIC_CPU, ST_NAMES, st_stats = load_static_raster(STATIC_FILE)
    STATIC = STATIC_CPU.to(dev)
    ST_EAST = [i for i, c in enumerate(ST_NAMES) if "east" in c]
    ST_NORTH = [i for i, c in enumerate(ST_NAMES) if "north" in c]
    norm["static"] = {"file": str(STATIC_FILE), "names": ST_NAMES, "stats": st_stats}
    FEATURE_GROUPS["terrain (static)"] = "static"
    print(f"ภูมิประเทศ {len(ST_NAMES)} ช่อง:", ST_NAMES)

# module-only static (human factors, fire climatology): plain columns + one channel per monthly prefix
MSTATIC, MSTATIC_CPU, MS_NAMES, MS_PLAIN, MS_MONTHLY, MS_CH_NAMES = None, None, [], [], {}, []
if MODULE_STATIC_FILE:
    MSTATIC_CPU, MS_NAMES, ms_stats = load_static_raster(MODULE_STATIC_FILE)
    MSTATIC = MSTATIC_CPU.to(dev)
    for i, c in enumerate(MS_NAMES):
        m = MONTHLY.match(c)
        if m:
            MS_MONTHLY.setdefault(m.group(1), [None] * 12)[int(m.group(2)) - 1] = i
        else:
            MS_PLAIN.append(i)
    bad = [k for k, v in MS_MONTHLY.items() if None in v]
    if bad:
        raise ValueError(f"คอลัมน์รายเดือนไม่ครบ 12 เดือน: {bad}")
    MS_CH_NAMES = [MS_NAMES[i] for i in MS_PLAIN] + [f"{k}_month" for k in MS_MONTHLY]
    norm["module_static"] = {"file": str(MODULE_STATIC_FILE), "names": MS_NAMES, "stats": ms_stats,
                             "channels": MS_CH_NAMES}
    print(f"module static {len(MS_CH_NAMES)} ช่อง:", MS_CH_NAMES)
(run / "normalization.json").write_text(json.dumps(norm, indent=1))

for s_ in data:                                  # tile origin (row, col) on the grid, and month
    tid_ = data[s_]["info"]["tile_id"].to_numpy(np.int64)
    data[s_]["r0"] = torch.from_numpy((tid_ // NTX) * T)
    data[s_]["c0"] = torch.from_numpy((tid_ % NTX) * T)
    data[s_]["month"] = torch.from_numpy(pd.to_datetime(data[s_]["info"]["date"]).dt.month.to_numpy(np.int64))

def static_crop(d, idx):
    r0, c0 = d["r0"][idx].tolist(), d["c0"][idx].tolist()
    return torch.stack([STATIC[:, a:a + T, b:b + T] for a, b in zip(r0, c0)])

def ms_channels(month):
    """raster channel indices for a tile in this month (1..12)."""
    return MS_PLAIN + [v[month - 1] for v in MS_MONTHLY.values()]

def mstatic_crop(d, idx):
    r0, c0, mo = d["r0"][idx].tolist(), d["c0"][idx].tolist(), d["month"][idx].tolist()
    return torch.stack([MSTATIC[:, a:a + T, b:b + T][ms_channels(m)] for a, b, m in zip(r0, c0, mo)])

IN_CH = len(MAIN) + len(flag_m) + len(ST_NAMES) + 1
LOCAL_CH = len(LOCAL) + len(flag_l) + len(MS_CH_NAMES)
for s in data:
    i = data[s]["info"]
    print(f"{s:>10}: {len(i):6,} tiles | " + " ".join(f"{c}={n}" for c, n in i["category"].value_counts().items()))

U_IDX = [i for i, c in enumerate(MAIN) if c.startswith("u_")]   # ลมตะวันออก-ตะวันตก
V_IDX = [i for i, c in enumerate(MAIN) if c.startswith("v_")]   # ลมเหนือ-ใต้
INTERIOR = torch.zeros(T, T, dtype=torch.bool)
INTERIOR[EDGE:T - EDGE, EDGE:T - EDGE] = True
print("u channels:", [MAIN[i] for i in U_IDX], " v channels:", [MAIN[i] for i in V_IDX])

# %% [markdown]
# ## ตรวจ label ก่อนเทรน: สัดส่วนไฟรายเดือน
# ถ้าเดือนท้าย ๆ ของ test เป็น 0 หรือต่ำผิดปกติ แปลว่า burned area (MCD64A1) ยังออกไม่ครบ
# ผลบน test ช่วงนั้นจะต่ำเพราะ label ไม่ใช่เพราะโมเดล

# %%
rows = []
for s_, d in data.items():
    info = d["info"]
    y7 = d["y"][:, -1]
    ok = (y7 != 255) & d["land"]
    pos = ((y7 == 1) & ok).flatten(1).sum(1).double().numpy()
    tot = ok.flatten(1).sum(1).double().numpy()
    miss = ((y7 == 255) & d["land"]).flatten(1).sum(1).double().numpy()
    land_n = d["land"].flatten(1).sum(1).double().numpy()
    w = info["weight"].to_numpy()
    df_ = pd.DataFrame({"month": pd.to_datetime(info["date"]).dt.to_period("M").astype(str),
                        "wpos": pos * w, "wtot": tot * w, "miss": miss, "land": land_n, "tiles": 1})
    g = df_.groupby("month").sum()
    g["split"] = s_
    g["fire_rate_h7_weighted"] = g["wpos"] / g["wtot"].clip(lower=1)
    g["label_missing_frac"] = g["miss"] / g["land"].clip(lower=1)
    rows.append(g[["split", "tiles", "fire_rate_h7_weighted", "label_missing_frac"]])
label_month = pd.concat(rows)
label_month.to_csv(run / "label_by_month.csv")
print(label_month.to_string(float_format=lambda v: f"{v:.5f}"))
fig, ax = plt.subplots(figsize=(13, 3.5))
for s_, g in label_month.groupby("split"):
    ax.plot(pd.PeriodIndex(g.index, freq="M").to_timestamp(), g["fire_rate_h7_weighted"], "o-", label=s_)
ax.set_yscale("log"); ax.set_title("weighted fire rate (burned_h7) by month"); ax.legend()
plt.tight_layout(); plt.savefig(run / "figures" / "label_by_month.png", dpi=120); plt.show()

# %% [markdown]
# ## โมเดล (เหมือน `glrn/model.py` ใน repo)

# %%
%%MODEL_CODE%%

# %%
def autocast():
    return torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None)

def get_batch(d, idx, augment=False, swap=None):
    """Tiles idx (CPU) -> dict on GPU: x, loc, y, land, mask (land & interior), groups.
    swap=(channels, other_idx): replace those main channels with values from other tiles
    (used for permutation importance)."""
    idx = idx.cpu()
    xr = d["x"][idx].to(dev, non_blocking=True).float()
    st = static_crop(d, idx) if STATIC is not None else None
    ms = mstatic_crop(d, idx) if MSTATIC is not None else None
    if swap is not None:
        chans, other = swap
        other = other.cpu()
        both = (d["land"][idx] & d["land"][other]).to(dev)[:, None]   # swap only land-to-land pixels
        if isinstance(chans, str) and chans == "static":
            st = torch.where(both, static_crop(d, other), st)
        else:
            ov = d["x"][other][:, chans].to(dev).float()
            xr[:, chans] = torch.where(both, ov, xr[:, chans])
    lr = d["l"][idx].to(dev, non_blocking=True).float()
    y = d["y"][idx].to(dev, non_blocking=True)
    land = d["land"][idx].to(dev, non_blocking=True)
    reg = d["region"][idx].to(dev, non_blocking=True).long()
    if augment:
        B = len(idx)
        fh = torch.rand(B, device=dev) < 0.5        # flip left-right: u -> -u
        fv = torch.rand(B, device=dev) < 0.5        # flip up-down:   v -> -v
        def flip(t, m, dim):
            shape = (B,) + (1,) * (t.dim() - 1)
            return torch.where(m.view(shape), t.flip(dim), t)
        xr, lr, y = flip(xr, fh, -1), flip(lr, fh, -1), flip(y, fh, -1)
        land, reg = flip(land, fh, -1), flip(reg, fh, -1)
        xr, lr, y = flip(xr, fv, -2), flip(lr, fv, -2), flip(y, fv, -2)
        land, reg = flip(land, fv, -2), flip(reg, fv, -2)
        if U_IDX:
            xr[:, U_IDX] *= torch.where(fh, -1.0, 1.0).view(B, 1, 1, 1)
        if V_IDX:
            xr[:, V_IDX] *= torch.where(fv, -1.0, 1.0).view(B, 1, 1, 1)
        if ms is not None:
            ms = flip(flip(ms, fh, -1), fv, -2)
        if st is not None:
            st = flip(flip(st, fh, -1), fv, -2)
            if ST_EAST:                     # aspect eastness flips sign left-right
                st[:, ST_EAST] *= torch.where(fh, -1.0, 1.0).view(B, 1, 1, 1)
            if ST_NORTH:                    # aspect northness flips sign up-down
                st[:, ST_NORTH] *= torch.where(fv, -1.0, 1.0).view(B, 1, 1, 1)
    xm, lm = torch.isnan(xr), torch.isnan(lr)
    xn = torch.nan_to_num((xr - mm) / sm, nan=0.0)
    fl = xm[:, flag_m].float()
    if DROP_IDX:                            # dropped groups: constant 0 (no information)
        xn[:, DROP_IDX] = 0.0
        if DROP_FLAG_POS:
            fl[:, DROP_FLAG_POS] = 0.0
    parts = [xn, fl]
    if st is not None:
        parts.append(st * land[:, None].float())
    parts.append(land[:, None].float())
    x = torch.cat(parts, 1)
    lparts = [torch.nan_to_num((lr - ml) / sl, nan=0.0), lm[:, flag_l].float()]
    if ms is not None:
        lparts.append(ms * land[:, None].float())
    loc = torch.cat(lparts, 1)
    groups = {"country": land.long()}
    if HAS_REGION:
        groups["region"] = reg * land.long()
    return {"x": x, "loc": loc, "y": y, "land": land, "groups": groups,
            "mask": land & INTERIOR.to(dev)}

LOSS_CFG = {"loss": "focal", "pw": None}      # ตั้งโดย train_main / ตัวที่ชนะ

def masked_loss(logits, y, mask, loss=None, pw="cfg"):
    loss = loss or LOSS_CFG["loss"]
    pw = LOSS_CFG["pw"] if isinstance(pw, str) else pw
    valid = (y != 255) & mask.unsqueeze(1)
    if not valid.any():
        return logits.sum() * 0.0
    t = (y == 1).float()
    lf = logits.float()
    bce = F.binary_cross_entropy_with_logits(lf, t, reduction="none")
    if loss == "focal":
        p = torch.sigmoid(lf)
        bce = bce * (1 - torch.where(t > 0, p, 1 - p)) ** FOCAL_GAMMA
    if pw is not None:                       # class weight: positive pixels count pw times
        bce = bce * torch.where(t > 0, pw.view(1, -1, 1, 1), torch.ones_like(t))
    return bce[valid].mean()

def class_pos_weight(d):
    """sqrt(neg/pos) per target from training pixels (land, interior, labelled)."""
    keep = d["land"] & INTERIOR
    out = []
    for j in range(len(TARGETS)):
        yj = d["y"][:, j]
        ok = keep & (yj != 255)
        pos = int(((yj == 1) & ok).sum()); neg = int(ok.sum()) - pos
        out.append(min(math.sqrt(neg / max(pos, 1)), POS_WEIGHT_CAP))
    return out

PW_SQRT = class_pos_weight(data["train"])
print("pos_weight แบบ sqrt (คำนวณจาก train):", {t: round(v, 2) for t, v in zip(TARGETS, PW_SQRT)})

@torch.no_grad()
def predict(model, d, idx=None, bs=128):
    """Logits per stage: list of [n,3,T,T] float tensors on CPU."""
    model.eval()
    idx = torch.arange(len(d["info"])) if idx is None else idx.cpu()
    outs = None
    for s in range(0, len(idx), bs):
        b = get_batch(d, idx[s:s + bs])
        with autocast():
            zs = model(b["x"], b["loc"], b["groups"])
        outs = outs or [[] for _ in zs]
        for k, z in enumerate(zs):
            outs[k].append(z.float().cpu())
    return [torch.cat(o) for o in outs]

def scores(d, zs, idx=None, pixel_mask=None, stage_names=None):
    """Weighted PR-AUC / ROC-AUC per stage and target (land, interior, labelled pixels)."""
    idx = torch.arange(len(d["info"])) if idx is None else idx.cpu()
    y = d["y"][idx].numpy()
    base = d["land"][idx] if pixel_mask is None else pixel_mask.cpu()
    keep = (base & INTERIOR).numpy()
    w = np.broadcast_to(d["w"][idx].numpy()[:, None, None], keep.shape)
    rows = []
    for k, z in enumerate(zs):
        z = z.numpy()
        for j, t in enumerate(TARGETS):
            ok = keep & (y[:, j] != 255)
            yy, pp, ww = y[:, j][ok], z[:, j][ok], w[ok]
            if 0 < yy.sum() < len(yy):
                pr = average_precision_score(yy, pp, sample_weight=ww)
                roc = roc_auc_score(yy, pp, sample_weight=ww)
            else:
                pr = roc = float("nan")
            rows.append({"stage": (stage_names or [f"s{k}" for k in range(len(zs))])[k],
                         "target": t, "pr_auc": pr, "roc_auc": roc,
                         "prevalence_weighted": float((yy * ww).sum() / max(ww.sum(), 1e-9)),
                         "pos_pixels": int(yy.sum())})
            prev = rows[-1]["prevalence_weighted"]
            rows[-1]["lift"] = pr / prev if prev > 0 and np.isfinite(pr) else float("nan")   # ดีกว่าการสุ่มกี่เท่า
    return pd.DataFrame(rows)

# %% [markdown]
# ## เทรน main (หยุดเองเมื่อ validation ไม่ดีขึ้น `PATIENCE` epoch)

# %%
def resolve_pw(spec):
    if spec in (None, "none"):
        return None
    vals = PW_SQRT if spec == "sqrt" else [float(spec)] * len(TARGETS)
    return torch.tensor(vals, dtype=torch.float32, device=dev)

def train_main(exp):
    torch.manual_seed(SEED)
    pw = resolve_pw(exp["pos_weight"])
    net = UNet(IN_CH, len(TARGETS), BASE_CH, DEPTH, dropout=DROPOUT).to(dev)
    # EMA copy: evaluated and saved instead of the raw weights (smoother than one noisy epoch)
    ema_net = copy.deepcopy(net).eval() if USE_EMA else net
    for p_ in (ema_net.parameters() if USE_EMA else []):
        p_.requires_grad_(False)
    model = GLRN(ema_net).to(dev)
    step = 0
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n_train = len(data["train"]["info"])
    steps_per_epoch = max(1, n_train // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_per_epoch,
                                                pct_start=0.1)
    path = run / f"main_{exp['name']}.pt"
    history, best, best_epoch, bad = [], -1.0, 0, 0
    print(f"\n===== {exp['name']}: loss={exp['loss']} pos_weight="
          f"{None if pw is None else [round(v, 2) for v in pw.tolist()]} =====")
    for ep in range(EPOCHS):
        net.train()
        t0, tot, nb = time.time(), 0.0, 0
        perm = torch.randperm(n_train)
        for s in range(0, steps_per_epoch * BATCH, BATCH):
            b = get_batch(data["train"], perm[s:s + BATCH], augment=AUGMENT)
            with autocast():
                z, _ = net(b["x"])
            loss = masked_loss(z, b["y"], b["mask"], exp["loss"], pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            if USE_EMA:
                step += 1
                dk = min(EMA_DECAY, (1 + step) / (10 + step))     # short warm-up
                with torch.no_grad():
                    for pe, pn in zip(ema_net.parameters(), net.parameters()):
                        pe.lerp_(pn, 1 - dk)
                    for be, bn in zip(ema_net.buffers(), net.buffers()):
                        be.copy_(bn)
            tot += loss.item(); nb += 1
        zs = predict(model, data["validation"])
        val = scores(data["validation"], zs, stage_names=["main"]).set_index("target")["pr_auc"]
        rec = {"experiment": exp["name"], "epoch": ep + 1, "loss": tot / max(nb, 1),
               **{f"val_{t}": val[t] for t in TARGETS}, "val_mean": float(val.mean()),
               "sec": round(time.time() - t0, 1)}
        history.append(rec)
        improved = rec["val_mean"] > best
        print(f"epoch {ep + 1:3d}  loss {rec['loss']:.5f}  val PR-AUC " +
              " ".join(f"{t[-2:]}={val[t]:.4f}" for t in TARGETS) + f"  ({rec['sec']}s)" + ("  *" if improved else ""))
        if improved:
            best, best_epoch, bad = rec["val_mean"], ep + 1, 0
            model.save_main(path, extra={"normalization": norm, "epoch": ep + 1, "in_ch": IN_CH,
                                         "local_ch": LOCAL_CH, "edge": EDGE, "experiment": exp,
                                         "static_names": ST_NAMES, "drop_groups": DROP_FEATURE_GROUPS,
                                         "pos_weight": None if pw is None else pw.tolist()})
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"หยุดที่ epoch {ep + 1}: val ไม่ดีขึ้น {PATIENCE} epoch ติดกัน")
                break
    print(f"{exp['name']}: best val mean PR-AUC = {best:.4f} (epoch {best_epoch})")
    return {"exp": exp, "path": path, "best": best, "best_epoch": best_epoch, "pw": pw,
            "history": pd.DataFrame(history)}

results = [train_main(e) for e in EXPERIMENTS]
hist = pd.concat([r["history"] for r in results]); hist.to_csv(run / "main_history.csv", index=False)
winner = max(results, key=lambda r: r["best"])
import shutil
shutil.copy(winner["path"], run / "main.pt")
LOSS_CFG.update(loss=winner["exp"]["loss"], pw=winner["pw"])          # modules use the same loss
best, best_epoch = winner["best"], winner["best_epoch"]
exp_tbl = pd.DataFrame([{"experiment": r["exp"]["name"], "loss": r["exp"]["loss"],
                         "pos_weight": r["exp"]["pos_weight"], "best_epoch": r["best_epoch"],
                         **{f"val_{t}": float(r["history"].set_index("epoch").loc[r["best_epoch"], f"val_{t}"])
                            for t in TARGETS}, "val_mean": r["best"]} for r in results])
exp_tbl.to_csv(run / "main_experiments.csv", index=False)
print("\nเทียบ main แต่ละแบบ (validation, epoch ที่ดีที่สุด):")
print(exp_tbl.round(4).to_string(index=False))
print(f"\nเลือก: {winner['exp']['name']}  -> {run / 'main.pt'}")

# %%
fig, ax = plt.subplots(1, 1 + len(TARGETS), figsize=(5 * (1 + len(TARGETS)), 4))
for r in results:
    h, nm = r["history"], r["exp"]["name"]
    line = ax[0].plot(h["epoch"], h["loss"], label=nm)[0]
    for j, t in enumerate(TARGETS):
        ax[j + 1].plot(h["epoch"], h[f"val_{t}"], color=line.get_color(), label=nm)
        ax[j + 1].axvline(r["best_epoch"], color=line.get_color(), ls="--", lw=.8)
ax[0].set_title("training loss (แต่ละแบบสเกลต่างกัน)"); ax[0].legend()
for j, t in enumerate(TARGETS):
    ax[j + 1].set_title(f"val PR-AUC {t}"); ax[j + 1].legend(fontsize=8)
for a_ in ax:
    a_.set_xlabel("epoch")
plt.tight_layout(); plt.savefig(run / "figures" / "main_training.png", dpi=120); plt.show()

# %% [markdown]
# ## ความสำคัญของ feature แต่ละกลุ่ม (permutation importance บน validation)
# สลับค่า feature กลุ่มหนึ่งกับ tile อื่น**ของวันเดียวกัน** (เฉพาะ pixel ที่เป็นแผ่นดินทั้งสองฝั่ง) แล้วดูว่า PR-AUC ลดลงเท่าไร
# ใช้วันเดียวกันเพื่อให้ค่าที่สลับมายังสมจริง (ฤดูเดียวกัน) โมเดลจะเสียแค่ "ข้อมูลของที่นี่" ไม่ได้เจอข้อมูลแปลกปลอม
# - ลดลงมาก = main พึ่ง feature กลุ่มนั้นมาก
# - ลดลง ≈ 0 หรือติดลบ = ตัดออกได้ (ให้ลองตัดแล้วเทรนใหม่ แล้วดูผลบน **validation** เท่านั้น อย่าดู test)
# กลุ่มแบ่งตาม feature ที่สัมพันธ์กัน เพราะถ้าสลับทีละตัว ตัวที่คล้ายกันจะชดเชยกันจนดูไม่สำคัญ

# %%
# (FEATURE_GROUPS ถูกกำหนดไว้ตอนโหลดข้อมูลด้านบน)
if RUN_PERM_IMPORTANCE:
    imp_model, _ = GLRN.load_main(run / "main.pt"); imp_model.to(dev).eval()
    VV = data["validation"]
    def same_date_partner(seed):
        """For each tile, another tile from the SAME date (falls back to any tile if alone)."""
        rng_ = np.random.default_rng(seed)
        dates = VV["info"]["date"].to_numpy()
        partner = np.empty(len(dates), dtype=np.int64)
        for dt_ in np.unique(dates):
            ids = np.flatnonzero(dates == dt_)
            if len(ids) > 1:
                sh = rng_.permutation(ids)
                while len(ids) > 1 and np.any(sh == ids):         # avoid pairing a tile with itself
                    sh = rng_.permutation(ids)
                partner[ids] = sh
            else:
                partner[ids] = rng_.integers(0, len(dates), size=1)
        alone = sum(int((dates == dt_).sum() == 1) for dt_ in np.unique(dates))
        return torch.from_numpy(partner), alone

    def val_pr(swap_chans=None, seed=0):
        perm_all, _ = same_date_partner(seed)
        outs = []
        with torch.no_grad():
            for s_ in range(0, len(VV["info"]), 128):
                b_idx = torch.arange(s_, min(s_ + 128, len(VV["info"])))
                sw = None if swap_chans is None else (swap_chans, perm_all[b_idx])
                b = get_batch(VV, b_idx, swap=sw)
                with autocast():
                    z, _ = imp_model.main(b["x"])
                outs.append(z.float().cpu())
        sc = scores(VV, [torch.cat(outs)], stage_names=["m"])
        return sc.set_index("target")["pr_auc"]
    _, n_alone = same_date_partner(0)
    print(f"สลับกับ tile ของวันเดียวกัน (วันที่มี tile เดียว {n_alone} วัน ใช้ tile วันอื่นแทน)")
    base_pr = val_pr()
    imp_rows = []
    for gname, cols in FEATURE_GROUPS.items():
        if not cols or gname in DROP_FEATURE_GROUPS:
            continue
        ch = "static" if cols == "static" else [MAIN.index(c) for c in cols]
        pr_ = sum(val_pr(ch, seed=r) for r in range(PERM_REPEATS)) / PERM_REPEATS
        drop = (base_pr - pr_) / base_pr * 100
        imp_rows.append({"group": gname, "features": ", ".join(ST_NAMES if cols == "static" else cols),
                         **{f"drop_{t}_%": drop[t] for t in TARGETS},
                         "drop_mean_%": float(drop.mean())})
        print(f"{gname:>18}: PR-AUC ลดลง {drop.mean():6.1f}%")
    imp = pd.DataFrame(imp_rows).sort_values("drop_mean_%", ascending=False)
    imp.to_csv(run / "feature_group_importance.csv", index=False)
    ax = imp.plot.barh(x="group", y="drop_mean_%", figsize=(8, 4), legend=False,
                       title="PR-AUC ที่ลดลงเมื่อสลับ feature กลุ่มนั้น (validation, %)")
    ax.invert_yaxis(); plt.tight_layout()
    plt.savefig(run / "figures" / "feature_group_importance.png", dpi=120); plt.show()

# %% [markdown]
# ## เทรน module ทีละระดับ (country → region)
# validation ถูกแบ่งสลับสัปดาห์: สัปดาห์คู่ใช้เทรน module สัปดาห์คี่ใช้ตัดสินว่าเก็บไหม
# `MODULE_TRAIN_DATA = "train+val_even"` เพิ่ม train เข้าไปด้วย เพราะ module ต้องเรียนผลของประวัติไฟ/เวลาซึ่ง main ไม่เคยเห็น
# และข้อมูล validation อย่างเดียวน้อยเกินไป (LightGBM ที่ได้คะแนนสูงเรียนจาก train ทั้งหมด)

# %%
model, _ = GLRN.load_main(run / "main.pt"); model.to(dev)
for p in model.parameters():
    p.requires_grad_(False)
V = data["validation"]
week = (pd.to_datetime(V["info"]["date"]) - pd.Timestamp("2000-01-03")).dt.days // 7
is_mtrain = torch.tensor((week % 2 == 0).to_numpy())
idx_mtrain = torch.nonzero(is_mtrain).squeeze(1)
idx_mval = torch.nonzero(~is_mtrain).squeeze(1)
months = pd.to_datetime(V["info"]["date"]).dt.month
print(f"module_train: {len(idx_mtrain)} tiles, module_val: {len(idx_mval)} tiles")
print("tiles per month (train / val):")
print(pd.crosstab(months, np.where(is_mtrain.numpy(), "module_train", "module_val")).T.to_string())
module_report = []
(run / "modules").mkdir(exist_ok=True)

for li, level in enumerate(LEVELS):
    model.levels = LEVELS[: li + 1]
    model.mods[level] = nn.ModuleDict()
    gmv = V["land"].long() if level == "country" else V["region"].long() * V["land"].long()
    groups = sorted(int(g) for g in torch.unique(gmv).tolist() if g != 0)
    accepted = {}
    for g in groups:
        name = "Thailand" if level == "country" else REGION_NAMES.get(g, str(g))
        in_g = (gmv == g) & V["land"]
        va_tiles = idx_mval[in_g[idx_mval].flatten(1).any(1)]
        # training sources: list of (data dict, tile indices that touch group g)
        sources = [(V, idx_mtrain[in_g[idx_mtrain].flatten(1).any(1)])]
        if MODULE_TRAIN_DATA == "train+val_even":
            TR = data["train"]
            gmt = TR["land"].long() if level == "country" else TR["region"].long() * TR["land"].long()
            in_gt = (gmt == g) & TR["land"]
            sources.append((TR, torch.nonzero(in_gt.flatten(1).any(1)).squeeze(1)))
        n_pos = 0
        for d_, t_ in sources:
            gm_ = d_["land"].long() if level == "country" else d_["region"].long() * d_["land"].long()
            n_pos += int(((d_["y"][t_, -1] == 1) & (gm_[t_] == g)).sum())
        rec = {"level": level, "group": g, "name": name,
               "train_tiles": sum(len(t_) for _, t_ in sources),
               "val_tiles": len(va_tiles), "train_pos_pixels_h7": n_pos}
        if n_pos < MODULE_MIN_POS_PIXELS or len(va_tiles) == 0:
            rec["status"] = "skipped (too few positives)"; module_report.append(rec)
            print(f"[{level}/{name}] {rec['status']}"); continue
        mod = ResidualModule(model.main.emb_channels, len(TARGETS), LOCAL_CH, MODULE_HIDDEN).to(dev)
        model.mods[level] = nn.ModuleDict({str(g): mod})
        opt = torch.optim.AdamW(mod.parameters(), lr=MODULE_LR, weight_decay=1e-3)

        def group_score():
            zs = predict(model, V, va_tiles)[-2:]          # stage before vs after this level
            sc = scores(V, zs, va_tiles, pixel_mask=in_g[va_tiles], stage_names=["before", "after"])
            m = sc.groupby("stage")["pr_auc"].mean()
            return m["before"], m["after"]

        before, _ = group_score()
        best_after, best_state, bad = -1.0, None, 0
        for ep in range(MODULE_EPOCHS):
            model.eval(); mod.train()                  # main BatchNorm stays frozen
            batches = []
            for si, (d_, t_) in enumerate(sources):
                pm_ = t_[torch.randperm(len(t_))]
                batches += [(si, pm_[k:k + BATCH]) for k in range(0, len(pm_), BATCH)]
            for bi in torch.randperm(len(batches)).tolist():
                si, bidx = batches[bi]
                b = get_batch(sources[si][0], bidx, augment=AUGMENT)
                with autocast():
                    zs = model(b["x"], b["loc"], b["groups"])
                mask = b["mask"] & (b["groups"][level] == g)
                dz = (zs[-1] - zs[-2]).float()
                loss = masked_loss(zs[-1], b["y"], mask)
                m_ = mask.unsqueeze(1).expand_as(dz)
                if m_.any():
                    loss = loss + MODULE_DZ_L2 * (dz[m_] ** 2).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            _, after = group_score()
            print(f"  [{level}/{name}] epoch {ep + 1}: PR-AUC {before:.4f} -> {after:.4f}")
            if after > best_after:
                best_after, best_state, bad = after, {k: v.clone() for k, v in mod.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= MODULE_PATIENCE:
                    break
        mod.load_state_dict(best_state)
        gain = best_after - before
        rec.update({"pr_auc_before": before, "pr_auc_after": best_after, "gain": gain,
                    "gain_pct": 100 * gain / max(before, 1e-9)})
        if gain > MODULE_MIN_GAIN:
            accepted[g] = mod
            rec["status"] = "kept"
        else:
            rec["status"] = "rejected (no gain)"
        print(f"[{level}/{name}] PR-AUC {before:.4f} -> {best_after:.4f} ({gain:+.4f})  {rec['status']}")
        module_report.append(rec)
    model.mods[level] = nn.ModuleDict({str(g): m for g, m in accepted.items()})
    lvl_dir = run / "modules" / level; lvl_dir.mkdir(parents=True, exist_ok=True)
    for old in lvl_dir.glob("group_*.pt"):
        old.unlink()
    for g in accepted:
        model.save_module(lvl_dir / f"group_{g}.pt", level, g,
                          extra={"name": "Thailand" if level == "country" else REGION_NAMES.get(g, str(g))})
mod_rep = pd.DataFrame(module_report); mod_rep.to_csv(run / "module_report.csv", index=False)
mod_rep

# %% [markdown]
# ## ผลบน test: main เทียบกับ main + module

# %%
model.levels = LEVELS
stage_names = ["main"] + [f"+{lv}" for lv in LEVELS]
TE = data["test"]
zs_test = predict(model, TE)
test_sc = scores(TE, zs_test, stage_names=stage_names)
test_sc.to_csv(run / "test_scores.csv", index=False)
tbl = test_sc.pivot(index="stage", columns="target", values="pr_auc").loc[stage_names]
print("PR-AUC (weighted) บน test")
print(tbl.round(4).to_string())
print("\nROC-AUC (weighted) บน test")
print(test_sc.pivot(index="stage", columns="target", values="roc_auc").loc[stage_names].round(4).to_string())
print("\nLift บน test = PR-AUC ÷ สัดส่วนไฟ (ดีกว่าการเดาสุ่มกี่เท่า)")
print(test_sc.pivot(index="stage", columns="target", values="lift").loc[stage_names].round(1).to_string())
print("\nสัดส่วนไฟ (weighted) ใน test:",
      test_sc[test_sc.stage == "main"].set_index("target")["prevalence_weighted"].round(6).to_dict())

# %%
# test แยกรายเดือน: ดูว่าเดือนไหนดึงคะแนนลง (เทียบกับตาราง label รายเดือนด้านบน)
tmonth = pd.to_datetime(TE["info"]["date"]).dt.to_period("M").astype(str).to_numpy()
rows = []
for mth in sorted(set(tmonth)):
    idx = torch.from_numpy(np.flatnonzero(tmonth == mth))
    sc = scores(TE, [z[idx] for z in zs_test], idx, stage_names=stage_names)
    for _, r in sc[sc.target == TARGETS[-1]].iterrows():
        rows.append({"month": mth, "stage": r.stage, "pr_auc_h7": r.pr_auc,
                     "fire_rate_h7": r.prevalence_weighted, "pos_pixels": r.pos_pixels})
by_month = pd.DataFrame(rows).pivot(index="month", columns="stage", values="pr_auc_h7")[stage_names]
by_month["fire_rate_h7"] = pd.DataFrame(rows).groupby("month")["fire_rate_h7"].first()
for st in stage_names:
    by_month[f"lift_{st}"] = by_month[st] / by_month["fire_rate_h7"].where(by_month["fire_rate_h7"] > 0)
by_month.to_csv(run / "test_by_month.csv")
print(by_month.round(5).to_string())

# %%
if HAS_REGION:
    rows = []
    for g, name in REGION_NAMES.items():
        pm = (TE["region"] == g) & TE["land"]
        if pm.any():
            sc = scores(TE, zs_test, pixel_mask=pm, stage_names=stage_names)
            for st, v in sc.groupby("stage")["pr_auc"].mean().items():
                rows.append({"region": name, "stage": st, "mean_pr_auc": v})
    by_reg = pd.DataFrame(rows).pivot(index="region", columns="stage", values="mean_pr_auc")[stage_names]
    by_reg.to_csv(run / "test_by_region.csv")
    print(by_reg.round(4))
    by_reg.plot.bar(figsize=(10, 4), title="test PR-AUC (mean of h3/h5/h7) by region")
    plt.tight_layout(); plt.savefig(run / "figures" / "test_by_region.png", dpi=120); plt.show()

# %% [markdown]
# ## LightGBM บน feature ชุดเดียวกัน, test ชุดเดียวกัน, วัดแบบเดียวกัน
# - **LGBM nature**: feature เดียวกับ main (เทียบกับ main)
# - **LGBM nature+local**: เพิ่มเวลาและประวัติไฟ แบบ baseline ของทีม (เป็นเพดานคร่าว ๆ ว่า module ควรไปได้ถึงไหน)
#
# เทรนบน pixel ของ tile ใน `train` (สุ่ม pixel ไม่มีไฟมาไม่เกิน `LGBM_MAX_NEG` และถ่วง weight กลับ)

# %%
def pixel_table(d, cols_main=True, cols_local=False, max_neg=None, seed=0):
    keep = (d["land"] & INTERIOR).numpy()
    ti, rr, cc = np.nonzero(keep)
    y = d["y"].numpy()[ti, :, rr, cc]                              # [P, 3]
    ok = (y != 255).any(1)
    ti, rr, cc, y = ti[ok], rr[ok], cc[ok], y[ok]
    w = d["w"].numpy()[ti].astype(np.float64)
    if max_neg is not None:
        neg = np.flatnonzero(y[:, -1] == 0)
        if len(neg) > max_neg:
            rng = np.random.default_rng(seed)
            drop = np.setdiff1d(neg, rng.choice(neg, max_neg, replace=False))
            sel = np.setdiff1d(np.arange(len(y)), drop)
            w[neg] *= len(neg) / max_neg
            ti, rr, cc, y, w = ti[sel], rr[sel], cc[sel], y[sel], w[sel]
    feats, names = [], []
    if cols_main:
        feats.append(d["x"].numpy()[ti, :, rr, cc][:, KEEP_MAIN].astype(np.float32))
        names += [MAIN[j] for j in KEEP_MAIN]
        if STATIC_CPU is not None:
            gr = d["r0"].numpy()[ti] + rr
            gc = d["c0"].numpy()[ti] + cc
            feats.append(STATIC_CPU.numpy()[:, gr, gc].T.astype(np.float32)); names += ST_NAMES
    if cols_local:
        feats.append(d["l"].numpy()[ti, :, rr, cc].astype(np.float32)); names += LOCAL
        if MSTATIC_CPU is not None:
            gr = d["r0"].numpy()[ti] + rr
            gc = d["c0"].numpy()[ti] + cc
            mo = d["month"].numpy()[ti]
            msr = MSTATIC_CPU.numpy()
            cols_ = [msr[i, gr, gc] for i in MS_PLAIN]
            cols_ += [msr[np.asarray(v)[mo - 1], gr, gc] for v in MS_MONTHLY.values()]
            feats.append(np.stack(cols_, 1).astype(np.float32)); names += MS_CH_NAMES
    return np.concatenate(feats, 1), y, w, names, (ti, rr, cc)

lgbm_rows, lgbm_logits = [], {}
if RUN_LIGHTGBM:
    try:
        import lightgbm as lgb
    except ImportError:
        lgb = None
        print("ไม่มี lightgbm: pip install lightgbm แล้วรัน cell นี้ใหม่")
    if lgb is not None:
        for tag, use_local in [("LGBM nature", False), ("LGBM nature+local", True)]:
            Xtr, ytr, wtr, names, _ = pixel_table(data["train"], True, use_local, LGBM_MAX_NEG)
            Xva, yva, wva, _, _ = pixel_table(data["validation"], True, use_local, LGBM_MAX_NEG, seed=1)
            Xte, yte, wte, _, (ti, rr, cc) = pixel_table(TE, True, use_local)
            Xvf, _, _, _, (vti, vrr, vcc) = pixel_table(V, True, use_local)       # full val for thresholds
            pred = np.zeros((len(Xte), len(TARGETS)), np.float32)
            pred_v = np.zeros((len(Xvf), len(TARGETS)), np.float32)
            for j, t in enumerate(TARGETS):
                mtr, mva = ytr[:, j] != 255, yva[:, j] != 255
                clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63,
                                         min_child_samples=200, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
                clf.fit(Xtr[mtr], ytr[mtr, j], sample_weight=wtr[mtr], eval_set=[(Xva[mva], yva[mva, j])],
                        eval_sample_weight=[wva[mva]], eval_metric="binary_logloss",
                        callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
                pred[:, j] = clf.predict_proba(Xte)[:, 1]
                pred_v[:, j] = clf.predict_proba(Xvf)[:, 1]
                print(f"{tag} {t}: best_iter={clf.best_iteration_}")
            # put pixel predictions back on tiles so the same scorer is used
            z = torch.full((len(TE["info"]), len(TARGETS), T, T), -1e4)
            z[torch.from_numpy(ti), :, torch.from_numpy(rr), torch.from_numpy(cc)] = \
                torch.logit(torch.from_numpy(pred).clamp(1e-7, 1 - 1e-7))
            zv = torch.full((len(V["info"]), len(TARGETS), T, T), -1e4)
            zv[torch.from_numpy(vti), :, torch.from_numpy(vrr), torch.from_numpy(vcc)] = \
                torch.logit(torch.from_numpy(pred_v).clamp(1e-7, 1 - 1e-7))
            lgbm_logits[tag] = {"val": zv, "test": z}
            sc = scores(TE, [z], stage_names=[tag])
            lgbm_rows.append(sc)
            del Xtr, Xva, Xte, Xvf
compare = pd.concat([test_sc] + lgbm_rows)
compare.to_csv(run / "test_scores_with_lgbm.csv", index=False)
order = stage_names + [r.stage.iloc[0] for r in lgbm_rows]
cmp_tbl = compare.pivot(index="stage", columns="target", values="pr_auc").loc[order]
cmp_tbl.loc["LightGBM ของทีม (val, คนละชุด)"] = [BASELINE_PR_AUC[t] for t in cmp_tbl.columns]
print("PR-AUC (weighted) บน test ชุดเดียวกัน")
print(cmp_tbl.round(4).to_string())
print("\nLift บน test ชุดเดียวกัน (ดีกว่าการเดาสุ่มกี่เท่า)")
print(compare.pivot(index="stage", columns="target", values="lift").loc[order].round(1).to_string())

# %% [markdown]
# ## Confusion matrix ของทุกโมเดล
# - threshold ของแต่ละโมเดลและแต่ละ horizon เลือกจาก **validation** แล้วนำไปใช้กับ **test**
#   (ไม่เลือก threshold จาก test เพื่อไม่ให้ผลดูดีเกินจริง)
#   `THRESHOLD_MODE = "recall"`: เลือก threshold สูงสุดที่ยังได้ recall ≥ `TARGET_RECALL` บน validation
# - `area_flagged_w` = สัดส่วนพื้นที่ที่ถูกแจ้งเตือน (ยิ่ง recall สูง พื้นที่แจ้งเตือนยิ่งกว้าง)
# - ตัวเลขใหญ่ในช่อง = จำนวน pixel จริงใน test ที่สุ่มมา
# - % ในวงเล็บ = สัดส่วนต่อแถว คิดแบบถ่วง weight (ใกล้สัดส่วนของทั้งประเทศ)
# - precision / recall / F1 คิดแบบถ่วง weight เช่นกัน

# %%
def flat_valid(d, z, j):
    keep = (d["land"] & INTERIOR).numpy()
    y = d["y"][:, j].numpy()
    ok = keep & (y != 255)
    w = np.broadcast_to(d["w"].numpy()[:, None, None], keep.shape)
    return y[ok].astype(np.int8), torch.sigmoid(z[:, j]).numpy()[ok], w[ok]

def best_threshold(y, p, w, mode="f1", target_recall=0.7):
    pr, rc, th = precision_recall_curve(y, p, sample_weight=w)
    if not len(th):
        return 0.5
    if mode == "recall":   # highest threshold whose recall still reaches the target
        ok = np.flatnonzero(rc[:-1] >= target_recall)
        return float(th[ok[-1]]) if len(ok) else float(th[0])
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[int(np.nanargmax(f1[:-1]))])

zs_val_all = predict(model, V)
models_cm = {name: {"val": zs_val_all[k], "test": zs_test[k]} for k, name in enumerate(stage_names)}
models_cm.update(lgbm_logits)

cm_rows = []
fig, axs = plt.subplots(len(models_cm), len(TARGETS), figsize=(4.2 * len(TARGETS), 3.6 * len(models_cm)),
                        squeeze=False)
for i, (name, zz) in enumerate(models_cm.items()):
    for j, t in enumerate(TARGETS):
        yv, pv, wv = flat_valid(V, zz["val"], j)
        thr = best_threshold(yv, pv, wv, THRESHOLD_MODE, TARGET_RECALL)
        yt, pt, wt = flat_valid(TE, zz["test"], j)
        pred = pt >= thr
        cnt = {"TN": int(((yt == 0) & ~pred).sum()), "FP": int(((yt == 0) & pred).sum()),
               "FN": int(((yt == 1) & ~pred).sum()), "TP": int(((yt == 1) & pred).sum())}
        wc = {"TN": wt[(yt == 0) & ~pred].sum(), "FP": wt[(yt == 0) & pred].sum(),
              "FN": wt[(yt == 1) & ~pred].sum(), "TP": wt[(yt == 1) & pred].sum()}
        prec = wc["TP"] / max(wc["TP"] + wc["FP"], 1e-12)
        rec_ = wc["TP"] / max(wc["TP"] + wc["FN"], 1e-12)
        f1 = 2 * prec * rec_ / max(prec + rec_, 1e-12)
        area = (wc["TP"] + wc["FP"]) / max(sum(wc.values()), 1e-12)
        cm_rows.append({"model": name, "target": t, "threshold": thr, **cnt,
                        "precision_w": prec, "recall_w": rec_, "f1_w": f1, "area_flagged_w": area})
        mat = np.array([[cnt["TN"], cnt["FP"]], [cnt["FN"], cnt["TP"]]])
        wmat = np.array([[wc["TN"], wc["FP"]], [wc["FN"], wc["TP"]]])
        rown = wmat / np.clip(wmat.sum(1, keepdims=True), 1e-12, None)
        ax = axs[i, j]
        ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for a_ in range(2):
            for b_ in range(2):
                ax.text(b_, a_, f"{mat[a_, b_]:,}\n({100 * rown[a_, b_]:.1f}%)", ha="center", va="center",
                        fontsize=9, color="white" if rown[a_, b_] > .5 else "black")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(f"{name} | {t}\nthr={thr:.3f} P={prec:.3f} R={rec_:.3f} area={100 * area:.1f}%", fontsize=9)
plt.tight_layout(); plt.savefig(run / "figures" / "confusion_matrices.png", dpi=120); plt.show()
cm_tbl = pd.DataFrame(cm_rows)
cm_tbl.to_csv(run / "confusion_matrices.csv", index=False)
print(f"threshold mode: {THRESHOLD_MODE}" + (f" (target recall {TARGET_RECALL})" if THRESHOLD_MODE == "recall" else ""))
print(cm_tbl.round(4).to_string(index=False))

# %% [markdown]
# ## Recall ตามงบพื้นที่แจ้งเตือน (ใช้งานจริง)
# ถ้าแจ้งเตือนได้แค่ X% ของพื้นที่ที่เสี่ยงที่สุด จะจับไฟจริงได้กี่ % (recall)
# คิดแบบถ่วง weight บน test ไม่ต้องเลือก threshold จึงเทียบทุกโมเดลได้ตรง ๆ
# ถ้าสุ่มแจ้งเตือน X% ของพื้นที่ จะได้ recall ≈ X% → ตัวเลขยิ่งสูงกว่า X ยิ่งดี

# %%
def recall_at_budget(y, p, w, budgets):
    o = np.argsort(-p, kind="stable")
    yw, ww = (y[o] * w[o]), w[o]
    area = np.cumsum(ww) / ww.sum()
    caught = np.cumsum(yw) / max(yw.sum(), 1e-12)
    return [float(caught[min(np.searchsorted(area, b), len(caught) - 1)]) for b in budgets]

bud_rows = []
for name, zz in models_cm.items():
    for j, t in enumerate(TARGETS):
        yt, pt, wt = flat_valid(TE, zz["test"], j)
        for b, r in zip(ALERT_BUDGETS, recall_at_budget(yt, pt, wt, ALERT_BUDGETS)):
            bud_rows.append({"model": name, "target": t, "alert_area": b, "recall": r})
bud = pd.DataFrame(bud_rows)
bud.to_csv(run / "recall_at_alert_budget.csv", index=False)
bud_tbl = bud.pivot_table(index=["target", "model"], columns="alert_area", values="recall")
bud_tbl.columns = [f"แจ้ง {100 * c:.0f}% พื้นที่" for c in bud_tbl.columns]
print("recall (สัดส่วนไฟจริงที่จับได้) บน test")
print((100 * bud_tbl).round(1).to_string())
fig, axs = plt.subplots(1, len(TARGETS), figsize=(5 * len(TARGETS), 4))
for j, t in enumerate(TARGETS):
    for name in models_cm:
        g = bud[(bud.model == name) & (bud.target == t)]
        axs[j].plot(100 * g.alert_area, 100 * g.recall, "o-", label=name)
    axs[j].plot([0, 100 * max(ALERT_BUDGETS)], [0, 100 * max(ALERT_BUDGETS)], "k:", lw=1, label="สุ่ม")
    axs[j].set_title(t); axs[j].set_xlabel("% พื้นที่ที่แจ้งเตือน"); axs[j].set_ylabel("% ไฟที่จับได้ (recall)")
    axs[j].legend(fontsize=8)
plt.tight_layout(); plt.savefig(run / "figures" / "recall_at_alert_budget.png", dpi=120); plt.show()

# %% [markdown]
# ## Recall แบบยอมให้คลาด `TOLERANCE_CELLS` cell
# label (MCD64A1) ระบุตำแหน่งและวันไหม้คลาดได้ ถ้าแจ้งเตือน cell ข้าง ๆ ไฟจริง แบบปกติจะนับว่าพลาดทั้งหมด
# ตรงนี้นับว่า "จับได้" ถ้ามี cell ที่ถูกแจ้งเตือนอยู่ห่างไม่เกิน `TOLERANCE_CELLS` cell
# **ใช้ดูประกอบเท่านั้น**: การยอมคลาดทำให้พื้นที่ที่ "ครอบคลุม" กว้างกว่างบจริง (คอลัมน์ `covered_area`)
# จึงเทียบได้ระหว่างโมเดลด้วยกัน แต่ไม่ควรเทียบกับตัวเลข recall แบบปกติตรง ๆ

# %%
def recall_at_budget_tol(d, z, j, budgets, k=1, chunk=2048):
    keep = (d["land"] & INTERIOR) & (d["y"][:, j] != 255)
    p = torch.sigmoid(z[:, j].float())
    w = d["w"][:, None, None].expand_as(p)
    pv, wv = p[keep].numpy(), w[keep].numpy().astype(np.float64)
    o = np.argsort(-pv, kind="stable")
    area = np.cumsum(wv[o]) / wv.sum()
    fire = (d["y"][:, j] == 1) & keep
    tot_fire = float((w * fire).sum())
    out = []
    for b in budgets:
        thr = pv[o[min(np.searchsorted(area, b), len(o) - 1)]]
        caught = covered = denom = 0.0
        for s0 in range(0, len(p), chunk):
            sl_ = slice(s0, s0 + chunk)
            flag = ((p[sl_] >= thr) & keep[sl_]).float()[:, None]
            near = F.max_pool2d(flag, 2 * k + 1, stride=1, padding=k)[:, 0] > 0
            ws = w[sl_]
            caught += float((ws * (near & fire[sl_])).sum())
            covered += float((ws * (near & keep[sl_])).sum()); denom += float((ws * keep[sl_]).sum())
        out.append((caught / max(tot_fire, 1e-12), covered / max(denom, 1e-12)))
    return out

tol_rows = []
for name, zz in models_cm.items():
    for j, t in enumerate(TARGETS):
        for b, (r, cov) in zip(ALERT_BUDGETS, recall_at_budget_tol(TE, zz["test"], j, ALERT_BUDGETS, TOLERANCE_CELLS)):
            tol_rows.append({"model": name, "target": t, "alert_area": b, "recall_tol": r, "covered_area": cov})
tol = pd.DataFrame(tol_rows).merge(bud, on=["model", "target", "alert_area"])
tol.to_csv(run / "recall_at_alert_budget_tolerant.csv", index=False)
show_ = tol[tol.target == TARGETS[-1]].copy()
for c in ["alert_area", "recall", "recall_tol", "covered_area"]:
    show_[c] = (100 * show_[c]).round(1)
print(f"{TARGETS[-1]}: recall ปกติ เทียบกับแบบยอมคลาด {TOLERANCE_CELLS} cell (%)")
print(show_[["model", "alert_area", "recall", "recall_tol", "covered_area"]].to_string(index=False))

# %%
# เก็บ logit ของ val/test ไว้รวมหลาย seed (notebook 3) — เฉพาะ pixel ที่นับคะแนน
def save_predictions(d, which, path):
    keep = (d["land"] & INTERIOR).numpy()
    ti, rr, cc = np.nonzero(keep)
    names = list(models_cm)
    Z = np.stack([zz[which][:, :, :, :].numpy()[ti, :, rr, cc] for zz in models_cm.values()]).astype(np.float16)
    info = d["info"]
    fp = pd.util.hash_pandas_object(info[["date", "tile_id"]].astype(str), index=False).sum()
    np.savez(path, z=Z, names=np.asarray(names, dtype=str), y=d["y"].numpy()[ti, :, rr, cc], ti=ti.astype(np.int32),
             w_tile=d["w"].numpy(), date=np.asarray(info["date"].astype(str).tolist(), dtype="U10"),
             targets=np.asarray(TARGETS, dtype=str),
             fingerprint=np.array(str(fp)), seed=np.array(SEED))
    print(f"saved {path.name}: {Z.shape[0]} models x {Z.shape[1]:,} pixels ({path.stat().st_size / 1e6:.0f} MB)")

if SAVE_PREDICTIONS:
    save_predictions(V, "val", run / "pred_val.npz")
    save_predictions(TE, "test", run / "pred_test.npz")

# %%
fig, axs = plt.subplots(1, len(TARGETS), figsize=(5 * len(TARGETS), 4))
keep = (TE["land"] & INTERIOR).numpy(); y = TE["y"].numpy()
w = np.broadcast_to(TE["w"].numpy()[:, None, None], keep.shape)
for j, t in enumerate(TARGETS):
    ok = keep & (y[:, j] != 255)
    for k in [0, len(stage_names) - 1] if len(stage_names) > 1 else [0]:
        p, r, _ = precision_recall_curve(y[:, j][ok], zs_test[k].numpy()[:, j][ok], sample_weight=w[ok])
        axs[j].plot(r, p, label=f"{stage_names[k]} (AP={tbl.loc[stage_names[k], t]:.4f})")
    axs[j].set_xscale("log"); axs[j].set_yscale("log")
    axs[j].set_title(t); axs[j].set_xlabel("recall (log)"); axs[j].set_ylabel("precision (log)"); axs[j].legend()
plt.tight_layout(); plt.savefig(run / "figures" / "test_pr_curves.png", dpi=120); plt.show()

# %%
# ตัวอย่างแผนที่: tile ใน test ที่มีไฟ h7 (เส้นประ = ขอบที่ไม่นับคะแนน)
pos_tiles = torch.nonzero((TE["y"][:, -1] == 1).flatten(1).sum(1) > 20).squeeze(1)[:4]
if len(pos_tiles):
    ndvi_i = MAIN.index("ndvi")
    fig, axs = plt.subplots(len(pos_tiles), 4, figsize=(13, 3.2 * len(pos_tiles)), squeeze=False)
    for r_, i in enumerate(pos_tiles.tolist()):
        lnd = TE["land"][i].numpy()
        def show(a, ax, title, **kw):
            a = np.where(lnd, a, np.nan); im = ax.imshow(a, **kw); ax.set_title(title, fontsize=9)
            ax.add_patch(plt.Rectangle((EDGE - .5, EDGE - .5), T - 2 * EDGE, T - 2 * EDGE,
                                       fill=False, ls="--", lw=.8, ec="white"))
            ax.axis("off"); plt.colorbar(im, ax=ax, fraction=0.046)
        info = TE["info"].iloc[i]
        show(TE["x"][i, ndvi_i].float().numpy(), axs[r_, 0], f"NDVI  {info.date}")
        yl = TE["y"][i, -1].numpy()
        show(np.where(yl == 255, np.nan, yl), axs[r_, 1], "label burned_h7", cmap="Reds", vmin=0, vmax=1)
        p0 = torch.sigmoid(zs_test[0][i, -1]).numpy(); p1 = torch.sigmoid(zs_test[-1][i, -1]).numpy()
        vmax = max(np.nanmax(np.where(lnd, np.maximum(p0, p1), np.nan)), 1e-6)
        show(p0, axs[r_, 2], "main", cmap="inferno", vmin=0, vmax=vmax)
        show(p1, axs[r_, 3], stage_names[-1], cmap="inferno", vmin=0, vmax=vmax)
    plt.tight_layout(); plt.savefig(run / "figures" / "test_examples.png", dpi=120); plt.show()

# %% [markdown]
# ## บันทึกผล
# ไฟล์ใน `OUT_DIR`:
# - `main.pt`  main (U-Net) พร้อมค่า normalise
# - `modules/<level>/group_<id>.pt`  module ที่ผ่านเกณฑ์
# - `normalization.json`, `main_history.csv`, `module_report.csv`, `label_by_month.csv`
# - `test_scores.csv`, `test_scores_with_lgbm.csv`, `test_by_month.csv`, `figures/`
# - `main_experiments.csv` (เทียบ class weight), `main_<ชื่อแบบ>.pt` ทุกแบบ, `confusion_matrices.csv`
# - `recall_at_alert_budget.csv`, `recall_at_alert_budget_tolerant.csv`, `feature_group_importance.csv`
# - `pred_val.npz`, `pred_test.npz`  logit ไว้รวมหลาย seed ใน notebook 3
#
# โหลดกลับมาใช้:
# ```python
# model, ck = GLRN.load_main("main.pt")
# model.load_modules("modules", ["country", "region"])   # module ไหนไม่มีก็ข้าม
# ```

# %%
summary = {
    "main_id": model.main_id, "levels": LEVELS, "active_modules": model.active_groups(),
    "main_experiment": winner["exp"], "best_epoch": best_epoch, "best_val_mean_pr_auc": best,
    "experiments": exp_tbl.to_dict(orient="records"),
    "static_features": ST_NAMES, "module_static_features": MS_CH_NAMES,
    "dropped_groups": DROP_FEATURE_GROUPS, "seed": SEED, "ema": USE_EMA and EMA_DECAY,
    "settings": {"weight_decay": WEIGHT_DECAY, "dropout": DROPOUT, "augment": AUGMENT, "edge": EDGE,
                 "batch": BATCH, "base_ch": BASE_CH},
    "test_pr_auc": {st: {t: float(v) for t, v in cmp_tbl.loc[st].items()} for st in order},
    "tiles": {s: len(data[s]["info"]) for s in data},
}
(run / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(json.dumps(summary, indent=1, ensure_ascii=False))
