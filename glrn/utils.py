"""Loss, full-map tiled inference, and metrics."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import Store


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_of():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def masked_loss(logits, y, mask, kind="focal", gamma=2.0, pos_weight=1.0):
    """logits [B,T,H,W]; y uint8 [B,T,H,W] with 255 = ignore; mask bool [B,H,W]."""
    valid = (y != 255) & mask.unsqueeze(1)
    if not valid.any():
        return logits.sum() * 0.0
    t = (y == 1).float()
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none",
                                             pos_weight=pw.float())
    if kind == "focal":
        p = torch.sigmoid(logits.float())
        pt = torch.where(t > 0, p, 1 - p)
        bce = bce * (1 - pt) ** gamma
    return bce[valid].mean()


# ----------------------------------------------------------------------------------------
# group maps
# ----------------------------------------------------------------------------------------
def load_group_maps(data_dir, levels: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for lv in levels:
        p = Path(data_dir, "groups", f"{lv}.npy")
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: build it with python -m glrn.regions")
        out[lv] = np.load(p).astype(np.int64)
    return out


def load_group_names(data_dir, level: str) -> dict[int, str]:
    p = Path(data_dir, "groups", f"{level}.json")
    return {int(k): v for k, v in json.loads(p.read_text()).items()} if p.exists() else {}


# ----------------------------------------------------------------------------------------
# full-map inference
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def predict_day(model, store: Store, d: int, group_maps: dict | None = None,
                tile: int = 512, margin: int | None = None, device=None, amp=True, upto=None,
                bbox: tuple | None = None):
    """Return list (one per stage: main, +level1, ...) of logits arrays [T,H,W] float32.

    bbox=(r0, r1, c0, c1) limits inference to that window (rest stays NaN)."""
    device = device or device_of()
    model.eval()
    if margin is None:                      # cover the U-Net receptive field, stride-aligned
        margin = max(32, 8 * model.main.stride)
    H, W, T = store.H, store.W, store.T
    n_stages = 1 + len(model.levels if upto is None else model.levels[:upto])
    out = [np.full((T, H, W), np.nan, np.float32) for _ in range(n_stages)]
    group_maps = group_maps or {}
    br0, br1, bc0, bc1 = bbox or (0, H, 0, W)
    for r in range(br0, br1, tile):
        for c in range(bc0, bc1, tile):
            th, tw = min(tile, br1 - r), min(tile, bc1 - c)
            r0, c0, h, w = r - margin, c - margin, th + 2 * margin, tw + 2 * margin
            x, loc, _, _ = store.crop(d, r0, c0, h, w)
            xb = torch.from_numpy(x)[None].to(device)
            lb = torch.from_numpy(loc)[None].to(device)
            gb = {}
            for lv, gm in group_maps.items():
                g = np.zeros((h, w), np.int64)
                rr0, cc0 = max(r0, 0), max(c0, 0)
                rr1, cc1 = min(r0 + h, H), min(c0 + w, W)
                g[rr0 - r0: rr1 - r0, cc0 - c0: cc1 - c0] = gm[rr0:rr1, cc0:cc1]
                gb[lv] = torch.from_numpy(g)[None].to(device)
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                zs = model(xb, lb, gb, upto=upto)
            for k, z in enumerate(zs):
                out[k][:, r:r + th, c:c + tw] = \
                    z[0, :, margin:margin + th, margin:margin + tw].float().cpu().numpy()
    return out


def evaluate_days(model, store: Store, days, group_maps=None, cell_mask=None,
                  tile=512, device=None, amp=True, upto=None, per_group: str | None = None):
    """PR-AUC / ROC-AUC per target and stage over full maps of `days`.

    cell_mask: optional bool [N] over land cells to score (e.g. one group only).
    per_group: level name -> also report metrics within each group of that level.
    """
    lab_mm = np.memmap(store.dir / "labels.u8", np.uint8, "r", shape=(store.D, store.N, store.T))
    cell_mask = np.ones(store.N, bool) if cell_mask is None else cell_mask
    bbox = None
    if not cell_mask.all():
        rr, cc = store.rows[cell_mask], store.cols[cell_mask]
        bbox = (int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)
    preds, labs, cells = None, [], []
    for d in days:
        zs = predict_day(model, store, d, group_maps, tile=tile, device=device, amp=amp,
                         upto=upto, bbox=bbox)
        z_cells = [z[:, store.rows, store.cols].T for z in zs]          # [N,T] per stage
        if preds is None:
            preds = [[] for _ in zs]
        for k, zc in enumerate(z_cells):
            preds[k].append(zc[cell_mask])
        labs.append(np.asarray(lab_mm[d])[cell_mask])
        cells.append(np.flatnonzero(cell_mask))
    labs = np.concatenate(labs)
    cells = np.concatenate(cells)
    preds = [np.concatenate(p) for p in preds]
    stage_names = ["main"] + [f"+{lv}" for lv in (model.levels if upto is None else model.levels[:upto])]

    def score(sel):
        rows = []
        for k, name in enumerate(stage_names):
            for j, t in enumerate(store.targets):
                ok = sel & (labs[:, j] != 255)
                yv, pv = labs[ok, j], preds[k][ok, j]
                n_pos = int(yv.sum())
                if n_pos == 0 or n_pos == len(yv):
                    pr = roc = float("nan")
                else:
                    pr = float(average_precision_score(yv, pv))
                    roc = float(roc_auc_score(yv, pv))
                rows.append({"stage": name, "target": t, "pr_auc": pr, "roc_auc": roc,
                             "prevalence": float(yv.mean()) if len(yv) else float("nan"),
                             "n": int(len(yv)), "n_pos": n_pos})
        return rows

    result = {"all": score(np.ones(len(labs), bool))}
    if per_group:
        gm = group_maps[per_group][store.rows, store.cols][cells]
        for g in np.unique(gm):
            result[f"{per_group}={int(g)}"] = score(gm == g)
    return result


def mean_pr(rows, stage="main"):
    v = [r["pr_auc"] for r in rows if r["stage"] == stage and np.isfinite(r["pr_auc"])]
    return float(np.mean(v)) if v else float("nan")
