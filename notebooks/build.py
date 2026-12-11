"""Build the Colab notebooks (and test scripts) from notebooks/src/*.py.
Cells are separated by '# %%' lines; '# %% [markdown]' cells become markdown."""
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
model_src = (ROOT / "glrn" / "model.py").read_text()
model_src = model_src.replace("from __future__ import annotations\n", "")


def cells_of(text):
    parts = re.split(r"^# %%(.*)$", text, flags=re.M)
    head, rest = parts[0], parts[1:]
    out = []
    for tag, body in zip(rest[::2], rest[1::2]):
        body = body.strip("\n")
        if "[markdown]" in tag:
            out.append(nbformat.v4.new_markdown_cell(
                "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())))
        else:
            out.append(nbformat.v4.new_code_cell(body))
    return out


def colab_setup():
    return nbformat.v4.new_code_cell(
        "from google.colab import drive\ndrive.mount('/content/drive')\n"
        "!pip -q install pyarrow geopandas rasterio")


COLAB_NB2_SETUP = """# Colab: mount Google Drive (ไม่ต้องติดตั้ง torch / lightgbm, Colab มีให้แล้ว)
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ["GLRN_CSV_DIR"] = "/content/drive/MyDrive/glrn_csv_v3"      # จาก notebook 1
os.environ["GLRN_RUN_DIR"] = "/content/drive/MyDrive/glrn_runs/exp3"   # ที่เก็บโมเดลและผล
os.environ["GLRN_BATCH"] = "64"                                       # L4 / A100 พอ
# copy CSV ลงดิสก์ของ Colab ก่อน อ่านเร็วกว่าอ่านจาก Drive มาก (ผลลัพธ์ยังเขียนลง Drive)
COPY_TO_LOCAL = True
if COPY_TO_LOCAL:
    import shutil, time
    t0 = time.time()
    src, dst = os.environ["GLRN_CSV_DIR"], "/content/glrn_csv"
    if not os.path.exists(dst):
        shutil.copytree(src, dst)
    os.environ["GLRN_CSV_DIR"] = dst
    print(f"copied to {dst} ({time.time() - t0:.0f}s)")
!nvidia-smi --query-gpu=name,memory.total --format=csv
!free -g | head -2"""

COLAB_NB1_SETUP = """# Colab: mount Google Drive (notebook นี้ไม่ใช้ GPU เลือก runtime เป็น CPU + High-RAM ได้)
from google.colab import drive
drive.mount('/content/drive')
import os
# เขียนผลลงดิสก์ของ Colab แทน Drive (ไม่ติดโควตา Drive) แล้วดาวน์โหลดจากแถบ Files ตอนจบ
# ถ้าอยากเขียนลง Drive ให้เปลี่ยนเป็น "/content/drive/MyDrive/glrn_csv_v3"
os.environ["GLRN_OUT_DIR"] = "/content/glrn_csv_v3"
# ผลสแกนที่มีอยู่แล้วใน Drive (ไม่ต้องสแกน 2,152 ไฟล์ใหม่)
os.environ["GLRN_REUSE_SCAN"] = "/content/drive/MyDrive/glrn_csv_v3/tile_scan.parquet"
print("CPU cores:", os.cpu_count())
!df -h /content | tail -1"""

COLAB_NB0_SETUP = """# Colab: mount Google Drive + ติดตั้ง Earth Engine (ใช้ CPU ก็พอ)
from google.colab import drive
drive.mount('/content/drive')
!pip -q install earthengine-api rasterio"""


def write_nb(cells, dst):
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}
    nbformat.write(nb, dst)
    print("wrote", dst.name, len(nb.cells), "cells")


for src in sorted((ROOT / "notebooks" / "src").glob("nb*.py")):
    text = src.read_text().replace("%%MODEL_CODE%%", model_src)
    (ROOT / "notebooks" / "build_test").mkdir(exist_ok=True)
    (ROOT / "notebooks" / "build_test" / src.name).write_text(text)       # runnable script
    cells = cells_of(text)
    if src.stem.startswith("nb3"):                     # CPU only, local
        write_nb(cells, ROOT / "notebooks" / (src.stem + "_local.ipynb"))
        continue
    if src.stem.startswith("nb2"):
        write_nb(cells, ROOT / "notebooks" / (src.stem + "_local.ipynb"))
        setup = COLAB_NB2_SETUP
    elif src.stem.startswith("nb0"):
        setup = COLAB_NB0_SETUP
    else:
        setup = COLAB_NB1_SETUP
    write_nb(cells[:1] + [nbformat.v4.new_code_cell(setup)] + cells[1:],
             ROOT / "notebooks" / (src.stem + "_colab.ipynb"))
