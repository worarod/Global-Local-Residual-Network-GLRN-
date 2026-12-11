"""Reading prepared arrays as raster patches."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config


class Store:
    """Memory-mapped access to the prepared data, returned as (C, h, w) raster crops."""

    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        m = self.meta
        self.W, self.H, self.N = m["grid_width"], m["grid_height"], m["n_land"]
        self.D = len(m["dates"])
        self.main_names, self.local_names = m["main_features"], m["local_features"]
        self.targets = m["targets"]
        self.Cm, self.Cl, self.T = len(self.main_names), len(self.local_names), len(self.targets)
        self.land_ids = np.load(self.dir / "land_ids.npy")
        self.rows, self.cols = np.divmod(self.land_ids, self.W)
        self.idx_map = np.full((self.H, self.W), -1, np.int64)
        self.idx_map[self.rows, self.cols] = np.arange(self.N)
        mean, std = np.asarray(m["mean"], np.float32), np.asarray(m["std"], np.float32)
        self.mean_m, self.std_m = mean[: self.Cm], std[: self.Cm]
        self.mean_l, self.std_l = mean[self.Cm:], std[self.Cm:]
        flags = m["missing_flags"]
        self.flag_m = [self.main_names.index(c) for c in flags if c in self.main_names]
        self.flag_l = [self.local_names.index(c) for c in flags if c in self.local_names]
        p = np.load(self.dir / "positives.npz")
        self.pos_idx, self.pos_off = p["idx"], p["offsets"]
        self._mm = None

    # Channels fed to the networks -------------------------------------------------------
    @property
    def in_channels(self) -> int:        # features + missing flags + land mask
        return self.Cm + len(self.flag_m) + 1

    @property
    def local_channels(self) -> int:
        return self.Cl + len(self.flag_l)

    def _maps(self):
        if self._mm is None:   # opened lazily so each DataLoader worker has its own handle
            D, N = self.D, self.N
            self._mm = (
                np.memmap(self.dir / "feats.f16", np.float16, "r", shape=(D, N, self.Cm)),
                np.memmap(self.dir / "local.f16", np.float16, "r", shape=(D, N, self.Cl)),
                np.memmap(self.dir / "labels.u8", np.uint8, "r", shape=(D, N, self.T)),
            )
        return self._mm

    def positives(self, d: int) -> np.ndarray:
        return self.pos_idx[self.pos_off[d]: self.pos_off[d + 1]]

    def crop(self, d: int, r0: int, c0: int, h: int, w: int):
        """Return x (Cin,h,w), local (Cloc,h,w), y (T,h,w; 255 = no label), land (h,w)."""
        feats, local, labels = self._maps()
        x = np.zeros((self.in_channels, h, w), np.float32)
        loc = np.zeros((self.local_channels, h, w), np.float32)
        y = np.full((self.T, h, w), 255, np.uint8)
        rr0, cc0 = max(r0, 0), max(c0, 0)
        rr1, cc1 = min(r0 + h, self.H), min(c0 + w, self.W)
        if rr1 <= rr0 or cc1 <= cc0:
            return x, loc, y, np.zeros((h, w), bool)
        idx = self.idx_map[rr0:rr1, cc0:cc1]
        m = idx >= 0
        land = np.zeros((h, w), bool)
        sub = (slice(rr0 - r0, rr1 - r0), slice(cc0 - c0, cc1 - c0))
        land[sub] = m
        if not m.any():
            return x, loc, y, land
        sel = idx[m]                                  # row-major == sorted cell_id order
        fm = feats[d][sel].astype(np.float32)
        fl = local[d][sel].astype(np.float32)
        lb = labels[d][sel]

        def fill(dst, vals, mean, std, flag_cols, offset):
            miss = np.isnan(vals)
            z = np.where(miss, 0.0, (vals - mean) / std)
            for j in range(vals.shape[1]):
                dst[j][sub][m] = z[:, j]
            for k, j in enumerate(flag_cols):
                dst[offset + k][sub][m] = miss[:, j]

        fill(x, fm, self.mean_m, self.std_m, self.flag_m, self.Cm)
        x[-1] = land
        fill(loc, fl, self.mean_l, self.std_l, self.flag_l, self.Cl)
        for j in range(self.T):
            y[j][sub][m] = lb[:, j]
        return x, loc, y, land


def role_days(store: Store, cfg: Config, role: str) -> list[int]:
    spec = cfg.roles[role]
    days = [d for d, s in enumerate(store.meta["splits"]) if s in spec["splits"]]
    a, b = spec.get("fraction", [0.0, 1.0])
    n = len(days)
    return days[int(round(a * n)): int(round(b * n))]


class PatchDataset(Dataset):
    """Random patches. A share `pos_frac` is placed over a positive cell.

    If `group_map`/`group` are given, every patch is anchored on a cell of that group
    (used to train one module); `group_maps` crops are returned for chained levels.
    """

    def __init__(self, store: Store, days: list[int], patch: int, n_patches: int,
                 pos_frac: float = 0.5, seed: int = 0,
                 group_maps: dict[str, np.ndarray] | None = None,
                 group_level: str | None = None, group: int | None = None):
        self.s, self.days, self.P, self.n = store, list(days), patch, n_patches
        self.pos_frac, self.seed = pos_frac, seed
        self.group_maps = group_maps or {}
        self.epoch = 0
        if group_level is not None:
            gm = self.group_maps[group_level]
            self.in_group = gm[store.rows, store.cols] == group     # bool over land cells
        else:
            self.in_group = np.ones(store.N, bool)
        self.anchor_cells = np.flatnonzero(self.in_group)
        if len(self.anchor_cells) == 0:
            raise ValueError("group has no land cells")
        self.pos_days = []
        for d in self.days:
            p = store.positives(d)
            p = p[self.in_group[p]]
            if len(p):
                self.pos_days.append((d, p))

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        s, P = self.s, self.P
        if self.pos_days and rng.random() < self.pos_frac:
            d, p = self.pos_days[rng.integers(len(self.pos_days))]
            cell = p[rng.integers(len(p))]
        else:
            d = self.days[rng.integers(len(self.days))]
            cell = self.anchor_cells[rng.integers(len(self.anchor_cells))]
        r, c = s.rows[cell], s.cols[cell]
        r0 = int(np.clip(r - rng.integers(P // 4, 3 * P // 4), 0, max(s.H - P, 0)))
        c0 = int(np.clip(c - rng.integers(P // 4, 3 * P // 4), 0, max(s.W - P, 0)))
        x, loc, y, land = s.crop(d, r0, c0, P, P)
        # No flip/rotation augmentation: it would break the meaning of u/v wind channels.
        out = {"x": torch.from_numpy(x), "local": torch.from_numpy(loc),
               "y": torch.from_numpy(y), "land": torch.from_numpy(land)}
        for name, gm in self.group_maps.items():
            g = np.zeros((P, P), np.int64)
            h, w = min(P, s.H - r0), min(P, s.W - c0)
            g[:h, :w] = gm[r0:r0 + h, c0:c0 + w]
            out["g_" + name] = torch.from_numpy(g)
        return out
