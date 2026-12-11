# %% [markdown]
# # GLRN 3/3: รวมผลหลาย seed (ensemble) และดูความแกว่งของผล
#
# ใช้หลังจากรัน notebook 2 หลายรอบด้วยค่าเดียวกัน ต่างกันแค่ `SEED` และ `OUT_DIR`
# (เช่น `exp7_s42`, `exp7_s43`, `exp7_s44`) ทุกรอบต้องใช้ CSV ชุดเดียวกัน
#
# notebook นี้อ่าน `pred_val.npz` / `pred_test.npz` ของแต่ละรอบ แล้ว
# 1. แสดงผลของแต่ละ seed และค่าเฉลี่ย ± ส่วนเบี่ยงเบน เพื่อดูว่าผลต่างระหว่างการทดลองเกินความแกว่งของ seed หรือไม่
# 2. รวมเป็น ensemble โดยเฉลี่ย logit ของทุก seed (ทำแยกแต่ละโมเดล: main, +country, ...)
#
# ไม่ต้องใช้ GPU
#
# LightGBM ไม่ขึ้นกับ `SEED` ของ notebook 2 ผลของมันจึงเท่ากันทุกรอบ (ใช้เป็นเส้นอ้างอิง)

# %%
import json, os
from pathlib import Path
_LOCAL_CFG = {}
if Path("glrn_local_config.json").exists():
    _LOCAL_CFG = json.loads(Path("glrn_local_config.json").read_text(encoding="utf-8"))
# โฟลเดอร์ผลของแต่ละ seed (OUT_DIR ของ notebook 2) ตั้งใน glrn_local_config.json ด้วยคีย์ "ENSEMBLE_RUNS" ได้
RUN_DIRS = _LOCAL_CFG.get("ENSEMBLE_RUNS") or [
    r"D:/wildfire/glrn_runs/exp7_s42",
    r"D:/wildfire/glrn_runs/exp7_s43",
    r"D:/wildfire/glrn_runs/exp7_s44",
]
OUT_DIR = _LOCAL_CFG.get("ENSEMBLE_OUT") or r"D:/wildfire/glrn_runs/exp7_ensemble"
ALERT_BUDGETS = [0.01, 0.05, 0.10, 0.20]

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from sklearn.metrics import average_precision_score
_have = {f.name for f in _fm.fontManager.ttflist}
_thai = next((f for f in ["Tahoma", "Leelawadee UI", "Noto Sans Thai", "Loma", "Garuda"] if f in _have), None)
if _thai:
    plt.rcParams["font.family"] = [_thai, "DejaVu Sans"]
out = Path(OUT_DIR); (out / "figures").mkdir(parents=True, exist_ok=True)

def load(which):
    runs = []
    for d in RUN_DIRS:
        p = Path(d) / f"pred_{which}.npz"
        if not p.exists():
            raise FileNotFoundError(f"ไม่พบ {p}: รัน notebook 2 รุ่นใหม่ (SAVE_PREDICTIONS = True) ในโฟลเดอร์นี้ก่อน")
        z = np.load(p, allow_pickle=False)
        runs.append({"dir": d, "name": Path(d).name, "seed": int(z["seed"]), "fp": str(z["fingerprint"]),
                     "names": [str(x) for x in z["names"]], "z": z["z"], "y": z["y"], "ti": z["ti"],
                     "w_tile": z["w_tile"], "date": z["date"], "targets": [str(x) for x in z["targets"]]})
    fps = {r["fp"] for r in runs}
    if len(fps) != 1 or any(len(r["ti"]) != len(runs[0]["ti"]) for r in runs):
        raise ValueError("แต่ละรอบใช้ tile ของ " + which + " ไม่ตรงกัน: ต้องใช้ CSV ชุดเดียวกันและ LOAD_FRACTION = 1")
    seeds = [r["seed"] for r in runs]
    if len(set(seeds)) < len(seeds):
        print("⚠ มีรอบที่ใช้ seed ซ้ำกัน:", seeds)
    return runs

R_te = load("test")
TARGETS = R_te[0]["targets"]
MODELS = [m for m in R_te[0]["names"] if all(m in r["names"] for r in R_te)]
print("runs:", [(r["name"], r["seed"]) for r in R_te])
print("models:", MODELS, f"| test pixels: {len(R_te[0]['ti']):,}")

# %%
def metrics(y, z, w, budgets=ALERT_BUDGETS):
    ok = y != 255
    y, z, w = y[ok].astype(np.int8), z[ok].astype(np.float32), w[ok]
    prev = float((y * w).sum() / w.sum())
    ap = float(average_precision_score(y, z, sample_weight=w)) if 0 < y.sum() < len(y) else np.nan
    o = np.argsort(-z, kind="stable")
    area = np.cumsum(w[o]) / w.sum()
    caught = np.cumsum((y * w)[o]) / max((y * w).sum(), 1e-12)
    rec = {f"recall@{int(100 * b)}%": float(caught[min(np.searchsorted(area, b), len(o) - 1)]) for b in budgets}
    return {"pr_auc": ap, "prevalence": prev, "lift": ap / prev if prev > 0 else np.nan, **rec}

def evaluate(runs, label_of=lambda r: r["name"]):
    rows = []
    base = runs[0]
    w = base["w_tile"][base["ti"]].astype(np.float64)
    for r in runs:
        for k, m in enumerate(r["names"]):
            if m not in MODELS:
                continue
            for j, t in enumerate(TARGETS):
                rows.append({"run": label_of(r), "seed": r["seed"], "model": m, "target": t,
                             **metrics(base["y"][:, j], r["z"][k][:, j], w)})
    return pd.DataFrame(rows)

single = evaluate(R_te)

# ensemble: average logits of every run, per model
ens = {"name": "ensemble", "seed": -1, "names": MODELS,
       "z": np.stack([np.mean([r["z"][r["names"].index(m)].astype(np.float32) for r in R_te], 0) for m in MODELS])}
ens_tbl = evaluate([{**R_te[0], **ens}])
allr = pd.concat([single, ens_tbl])
allr.to_csv(out / "test_scores_per_seed_and_ensemble.csv", index=False)

cols = ["pr_auc", "lift"] + [f"recall@{int(100 * b)}%" for b in ALERT_BUDGETS]
agg = single.groupby(["model", "target"])[cols].agg(["mean", "std"])
print("แต่ละ seed: ค่าเฉลี่ย ± ส่วนเบี่ยงเบนมาตรฐาน (test)")
for (m, t), r in agg.iterrows():
    print(f"{m:>18} {t}: " + "  ".join(f"{c}={r[(c, 'mean')]:.4f}±{r[(c, 'std')]:.4f}" if c == "pr_auc"
                                     else f"{c}={r[(c, 'mean')]:.3g}±{r[(c, 'std')]:.2g}" for c in cols))
print("\nensemble (เฉลี่ย logit ทุก seed)")
print(ens_tbl.set_index(["model", "target"])[cols].round(4).to_string())

# %%
# ตารางเปรียบเทียบสั้น ๆ: PR-AUC ของ seed แต่ละตัว / เฉลี่ย / ensemble
piv = allr.pivot_table(index=["model", "target"], columns="run", values="pr_auc")
piv["seed_mean"] = single.groupby(["model", "target"])["pr_auc"].mean()
piv["seed_std"] = single.groupby(["model", "target"])["pr_auc"].std()
piv["ensemble_gain_%"] = 100 * (piv["ensemble"] / piv["seed_mean"] - 1)
piv.to_csv(out / "pr_auc_table.csv")
print(piv.round(4).to_string())

# %%
# recall ตามงบพื้นที่ (h7): เส้นบาง = แต่ละ seed, เส้นหนา = ensemble
t = TARGETS[-1]
fig, ax = plt.subplots(figsize=(7, 4.5))
for i, m in enumerate(MODELS):
    col = f"C{i}"
    for _, r in single[(single.model == m) & (single.target == t)].iterrows():
        ax.plot([100 * b for b in ALERT_BUDGETS], [100 * r[f"recall@{int(100 * b)}%"] for b in ALERT_BUDGETS],
                color=col, alpha=.35, lw=1)
    e = ens_tbl[(ens_tbl.model == m) & (ens_tbl.target == t)].iloc[0]
    ax.plot([100 * b for b in ALERT_BUDGETS], [100 * e[f"recall@{int(100 * b)}%"] for b in ALERT_BUDGETS],
            "o-", color=col, lw=2.2, label=f"{m} (ensemble)")
ax.plot([0, 100 * max(ALERT_BUDGETS)], [0, 100 * max(ALERT_BUDGETS)], "k:", lw=1, label="สุ่ม")
ax.set_xlabel("% พื้นที่ที่แจ้งเตือน"); ax.set_ylabel("% ไฟที่จับได้ (recall)")
ax.set_title(f"{t}: แต่ละ seed (เส้นบาง) และ ensemble"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(out / "figures" / "recall_at_alert_budget_ensemble.png", dpi=120); plt.show()

# %%
# ensemble แยกรายเดือน (h7)
base = R_te[0]
month = pd.to_datetime(pd.Series(base["date"])).dt.to_period("M").astype(str).to_numpy()[base["ti"]]
w = base["w_tile"][base["ti"]].astype(np.float64)
rows = []
for mth in sorted(set(month)):
    sel = month == mth
    for k, m in enumerate(MODELS):
        r = metrics(base["y"][sel, -1], ens["z"][k][sel, -1], w[sel])
        rows.append({"month": mth, "model": m, "pr_auc_h7": r["pr_auc"], "lift_h7": r["lift"],
                     "fire_rate_h7": r["prevalence"]})
by_month = pd.DataFrame(rows).pivot(index="month", columns="model", values="lift_h7")[MODELS]
by_month.to_csv(out / "ensemble_lift_by_month.csv")
print("lift ของ ensemble รายเดือน (h7)")
print(by_month.round(1).to_string())

# %%
summary = {"runs": [{"dir": r["dir"], "seed": r["seed"]} for r in R_te], "models": MODELS,
           "test_pr_auc_ensemble": {m: {t: float(v) for t, v in g.set_index("target")["pr_auc"].items()}
                                    for m, g in ens_tbl.groupby("model")},
           "test_pr_auc_seed_mean": {m: {t: float(v) for t, v in g.groupby("target")["pr_auc"].mean().items()}
                                     for m, g in single.groupby("model")},
           "test_pr_auc_seed_std": {m: {t: float(v) for t, v in g.groupby("target")["pr_auc"].std().items()}
                                    for m, g in single.groupby("model")}}
(out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(json.dumps(summary, indent=1, ensure_ascii=False))
