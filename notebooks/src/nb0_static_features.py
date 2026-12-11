# %% [markdown]
# # GLRN 0: ข้อมูลคงที่ฝั่ง "คน" และสถิติไฟในอดีต สำหรับ module (Google Earth Engine)
#
# สร้างไฟล์ `human_static_1km.parquet` บน grid เดียวกับข้อมูลหลัก (EPSG:6933, 1 km, cell_id = row × W + col)
# แล้วใส่ใน notebook 2 ด้วย `MODULE_STATIC_FILE` ข้อมูลชุดนี้เข้า **module เท่านั้น** ไม่เข้า main
# (main ยังเป็น nature-only และย้ายไปใช้ประเทศอื่นได้เหมือนเดิม)
#
# | คอลัมน์ | ที่มา | ความหมาย |
# |---|---|---|
# | `lc_tree` … `lc_wetland` | ESA WorldCover 2021 (10 m) | สัดส่วนพื้นที่แต่ละประเภทใน cell (0–1) |
# | `lc_tree_x_crop` | คำนวณจากด้านบน | รอยต่อป่า–ไร่ (สูงเมื่อมีทั้งป่าและไร่ใน cell เดียวกัน) |
# | `pop_log1p` | WorldPop 2020 (100 m) | log(1 + คนต่อ ตร.กม.) |
# | `dist_built_log1p_km` | WorldCover (built-up) | log(1 + ระยะถึงพื้นที่สิ่งปลูกสร้างที่ใกล้ที่สุด กม.) |
# | `burnclim_m01` … `burnclim_m12` | MODIS MCD64A1 ปี 2001–2020 | สัดส่วนปีที่ cell นี้ไหม้ในเดือนนั้น |
# | `burnclim_year` | MODIS MCD64A1 ปี 2001–2020 | ไหม้เฉลี่ยปีละกี่ครั้ง |
#
# `burnclim_*` ใช้แค่ปี 2001–2020 ซึ่ง**ก่อน** train (2021) จึงไม่รั่วข้อมูลจาก val/test
# notebook 2 จะเลือกเฉพาะเดือนของวันนั้นจาก `burnclim_m01..m12` ให้เอง
#
# **ต้องมี**: บัญชี Earth Engine ที่ผูกกับ Google Cloud project (ใส่ใน `EE_PROJECT`) รันบน Colab ใช้แค่ CPU
# ใช้เวลาส่วนใหญ่รอ Earth Engine export (ราว 10–40 นาที)

# %%
# ---------------- ตั้งค่า ----------------
EE_PROJECT   = "your-cloud-project-id"        # Google Cloud project ที่เปิด Earth Engine ไว้
DRIVE_FOLDER = "glrn_static"                  # โฟลเดอร์ใน Google Drive ที่ Earth Engine จะเขียน GeoTIFF
OUT_PARQUET  = "/content/drive/MyDrive/glrn_static/human_static_1km.parquet"
# grid ต้องตรงกับ notebook 1 (meta.json -> grid_geo, grid_w, grid_h)
GRID_W, GRID_H = 831, 1874
GRID_X0, GRID_Y0, GRID_RES = 9_378_000.0, 2_574_000.0, 1000.0     # มุมซ้ายบน, EPSG:6933
CLIM_YEARS   = (2001, 2020)                   # ปีของสถิติไฟ ต้องจบก่อนปีแรกของ train
POP_YEAR     = 2020
POP_COUNTRIES = ["THA", "MMR", "LAO", "KHM", "MYS"]
BUILT_MIN_FRAC = 0.02                         # cell ที่มีสิ่งปลูกสร้าง ≥ 2% นับเป็น "ชุมชน" สำหรับวัดระยะ
EXPORT_NAME  = "glrn_human_static_1km"

# %%
# !pip -q install earthengine-api rasterio
import time
from pathlib import Path
import numpy as np
import pandas as pd

LC_CLASSES = {"lc_tree": [10], "lc_shrub": [20], "lc_grass": [30], "lc_crop": [40], "lc_built": [50],
              "lc_bare": [60], "lc_water": [80], "lc_wetland": [90, 95]}
BANDS = (list(LC_CLASSES) + ["pop_density", "dist_built_km"]
         + [f"burnclim_m{m:02d}" for m in range(1, 13)])

# %% [markdown]
# ## ขั้น 1: สร้างภาพใน Earth Engine แล้ว export ลง Drive

# %%
import ee
try:
    ee.Initialize(project=EE_PROJECT)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=EE_PROJECT)

CRS = "EPSG:6933"
TF_1KM = [GRID_RES, 0, GRID_X0, 0, -GRID_RES, GRID_Y0]
TF_100M = [100, 0, GRID_X0, 0, -100, GRID_Y0]              # aligned with the 1 km grid
P_1KM, P_100M = ee.Projection(CRS, TF_1KM), ee.Projection(CRS, TF_100M)
region = ee.Geometry.Rectangle([GRID_X0, GRID_Y0 - GRID_H * GRID_RES, GRID_X0 + GRID_W * GRID_RES, GRID_Y0],
                               ee.Projection(CRS), False)

def mean_to_1km(img, via_100m=False):
    """Area-weighted mean onto the grid (two steps for 10 m data, EE limits pixels per output)."""
    if via_100m:
        img = img.reduceResolution(ee.Reducer.mean(), maxPixels=256).reproject(P_100M)
    return img.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(P_1KM)

# land cover fractions (WorldCover 10 m)
wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
lc = ee.Image.cat([wc.remap(v, [1] * len(v), 0).rename(k) for k, v in LC_CLASSES.items()]).toFloat()
lc = mean_to_1km(lc.setDefaultProjection(wc.projection()), via_100m=True)

# population density (people / km²)
wp = ee.ImageCollection("WorldPop/GP/100m/pop").filter(ee.Filter.eq("year", POP_YEAR)) \
       .filter(ee.Filter.inList("country", POP_COUNTRIES))
wp_proj = wp.first().projection()
dens = wp.mosaic().divide(ee.Image.pixelArea().divide(1e6)).unmask(0).rename("pop_density") \
         .setDefaultProjection(wp_proj)
dens = mean_to_1km(dens)

# distance (km) to the nearest cell with built-up area
built = lc.select("lc_built").gte(BUILT_MIN_FRAC).unmask(0).reproject(P_1KM)
dist = built.fastDistanceTransform(512).sqrt().reproject(P_1KM).rename("dist_built_km")

# burned-area climatology: share of years burned in each calendar month (MCD64A1, 500 m)
mcd = ee.ImageCollection("MODIS/061/MCD64A1").filter(
    ee.Filter.calendarRange(CLIM_YEARS[0], CLIM_YEARS[1], "year"))
mcd_proj = mcd.first().projection()
clim = []
for m in range(1, 13):
    mm = mcd.filter(ee.Filter.calendarRange(m, m, "month")) \
            .map(lambda im: im.select("BurnDate").gt(0).unmask(0).toFloat())
    clim.append(mm.mean().rename(f"burnclim_m{m:02d}").setDefaultProjection(mcd_proj))
clim = mean_to_1km(ee.Image.cat(clim))

img = ee.Image.cat([lc, dens, dist, clim]).select(BANDS).toFloat()
task = ee.batch.Export.image.toDrive(image=img, description=EXPORT_NAME, folder=DRIVE_FOLDER,
                                     fileNamePrefix=EXPORT_NAME, region=region, crs=CRS,
                                     crsTransform=TF_1KM, maxPixels=1e10, fileFormat="GeoTIFF")
task.start()
print("เริ่ม export:", task.id)

# %%
# รอ export เสร็จ (ดูความคืบหน้าได้ที่ https://code.earthengine.google.com/tasks ด้วย)
t0 = time.time()
while True:
    st = task.status()
    print(f"\r{st['state']:<10} {time.time() - t0:5.0f}s", end="")
    if st["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
        break
    time.sleep(30)
print()
if st["state"] != "COMPLETED":
    raise RuntimeError(st.get("error_message", st))

# %% [markdown]
# ## ขั้น 2: GeoTIFF → parquet (cell_id + คอลัมน์)

# %%
# from google.colab import drive; drive.mount('/content/drive')
import rasterio

def tif_to_parquet(tif_paths, out_path):
    """GeoTIFF(s) from the export (may be split into several files) -> parquet on the GLRN grid."""
    stack = np.full((len(BANDS), GRID_H, GRID_W), np.nan, np.float32)
    for p in tif_paths:
        with rasterio.open(p) as src:
            tf = src.transform
            if abs(tf.a - GRID_RES) > 1e-6 or abs(tf.e + GRID_RES) > 1e-6:
                raise ValueError(f"{p}: pixel size {tf.a}, {tf.e} ไม่ใช่ {GRID_RES}")
            if src.count != len(BANDS):
                raise ValueError(f"{p}: มี {src.count} band แต่ต้องการ {len(BANDS)}")
            c0, r0 = (tf.c - GRID_X0) / GRID_RES, (GRID_Y0 - tf.f) / GRID_RES
            if abs(c0 - round(c0)) > 1e-3 or abs(r0 - round(r0)) > 1e-3:
                raise ValueError(f"{p}: ไม่ตรงกับ grid (offset {c0:.3f}, {r0:.3f} cell)")
            c0, r0 = int(round(c0)), int(round(r0))
            a = src.read(masked=True).astype(np.float32).filled(np.nan)
            names = [d for d in src.descriptions]
            if all(names) and names != BANDS:
                a = a[[names.index(b) for b in BANDS]]
            rs, cs = max(r0, 0), max(c0, 0)
            re_, ce = min(r0 + a.shape[1], GRID_H), min(c0 + a.shape[2], GRID_W)
            stack[:, rs:re_, cs:ce] = a[:, rs - r0:re_ - r0, cs - c0:ce - c0]
    v = {b: stack[i].ravel() for i, b in enumerate(BANDS)}
    df = pd.DataFrame({"cell_id": np.arange(GRID_W * GRID_H, dtype=np.int64)})
    for b in LC_CLASSES:
        df[b] = v[b]
    df["lc_tree_x_crop"] = 4 * v["lc_tree"] * v["lc_crop"]            # 1 when half forest, half crop
    df["pop_log1p"] = np.log1p(np.clip(v["pop_density"], 0, None))
    df["dist_built_log1p_km"] = np.log1p(np.clip(v["dist_built_km"], 0, None))
    for m in range(1, 13):
        df[f"burnclim_m{m:02d}"] = v[f"burnclim_m{m:02d}"]
    df["burnclim_year"] = np.sum([v[f"burnclim_m{m:02d}"] for m in range(1, 13)], 0)
    feat = [c for c in df.columns if c != "cell_id"]
    df = df[np.isfinite(df[feat].to_numpy()).any(1)].reset_index(drop=True)
    df[feat] = df[feat].astype(np.float32)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df

tifs = sorted(Path("/content/drive/MyDrive", DRIVE_FOLDER).glob(f"{EXPORT_NAME}*.tif"))
print("GeoTIFF:", [p.name for p in tifs])
hs = tif_to_parquet(tifs, OUT_PARQUET)
print(f"{len(hs):,} cells -> {OUT_PARQUET}")
print(hs.describe().T[["mean", "min", "max"]].round(3).to_string())

# %%
# ตรวจด้วยตา: ไร่, ประชากร, สถิติไฟเดือนมีนาคม
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 4, figsize=(16, 7))
for ax, c in zip(axs, ["lc_crop", "pop_log1p", "dist_built_log1p_km", "burnclim_m03"]):
    a = np.full(GRID_W * GRID_H, np.nan, np.float32); a[hs["cell_id"].to_numpy()] = hs[c].to_numpy()
    im = ax.imshow(a.reshape(GRID_H, GRID_W), cmap="viridis"); ax.set_title(c); ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.04)
plt.tight_layout(); plt.show()
