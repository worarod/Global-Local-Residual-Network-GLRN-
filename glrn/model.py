"""main (U-Net), residual modules, and the GLRN wrapper that chains them."""
from __future__ import annotations

import uuid
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------
def _norm(c):
    # BatchNorm, not GroupNorm: at inference it uses fixed running statistics, so the
    # output of a pixel does not depend on the size of the tile it is predicted in.
    return nn.BatchNorm2d(c)


class Block(nn.Module):
    # reflect padding: no artificial "zero" border, so tile edges don't light up
    def __init__(self, cin, cout, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(cin, cout, 3, padding=1, padding_mode="reflect", bias=False), _norm(cout), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, padding_mode="reflect", bias=False), _norm(cout), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Multi-head U-Net. forward -> (logits [B,T,H,W], embedding [B,base,H,W])."""

    def __init__(self, in_ch: int, n_out: int, base: int = 32, depth: int = 4,
                 prior: float = 0.02, dropout: float = 0.0):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.stride = 2 ** (depth - 1)
        self.inc = Block(in_ch, ch[0])
        self.downs = nn.ModuleList(Block(ch[i], ch[i + 1], dropout) for i in range(depth - 1))
        self.ups = nn.ModuleList(Block(ch[i + 1] + ch[i], ch[i], dropout) for i in reversed(range(depth - 1)))
        self.head = nn.Conv2d(ch[0], n_out, 1)
        nn.init.constant_(self.head.bias, float(torch.logit(torch.tensor(prior))))
        self.emb_channels = ch[0]
        self.hparams = dict(in_ch=in_ch, n_out=n_out, base=base, depth=depth, dropout=dropout)

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.stride, (-W) % self.stride
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(F.max_pool2d(skips[-1], 2)))
        h = skips.pop()
        for up in self.ups:
            s = skips.pop()
            h = up(torch.cat([F.interpolate(h, size=s.shape[-2:], mode="bilinear",
                                            align_corners=False), s], 1))
        emb = h[..., :H, :W]
        return self.head(emb), emb


# ----------------------------------------------------------------------------------------
# module
# ----------------------------------------------------------------------------------------
class ResidualModule(nn.Module):
    """dz = g(embedding, z_before, local features). Last layer starts at zero, so a fresh
    module returns exactly the prediction it was attached to."""

    def __init__(self, emb_ch: int, n_out: int, local_ch: int, hidden: int = 32):
        super().__init__()
        self.local_ch = local_ch
        self.net = nn.Sequential(
            nn.Conv2d(emb_ch + n_out + local_ch, hidden, 3, padding=1, padding_mode="reflect"), nn.GELU(),
            nn.Conv2d(hidden, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, n_out, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.hparams = dict(emb_ch=emb_ch, n_out=n_out, local_ch=local_ch, hidden=hidden)

    def forward(self, emb, z, local=None):
        parts = [emb, z] + ([local] if self.local_ch else [])
        return self.net(torch.cat(parts, 1))


# ----------------------------------------------------------------------------------------
# GLRN
# ----------------------------------------------------------------------------------------
class GLRN(nn.Module):
    """z = z_main + sum over levels of dz_level(group of each pixel).

    levels: ordered list of level names, e.g. ["forest", "region"].
    A pixel whose group has no module at a level simply gets dz = 0 there.
    """

    def __init__(self, main: UNet, levels: list[str] | None = None):
        super().__init__()
        self.main = main
        self.levels = list(levels or [])
        self.mods = nn.ModuleDict({lv: nn.ModuleDict() for lv in self.levels})
        self.main_id: str | None = None
        self.module_info: dict = {}

    def add_module_for(self, level: str, group: int, module: ResidualModule):
        self.mods[level][str(group)] = module

    def forward(self, x, local=None, groups: dict | None = None, upto: int | None = None):
        """Returns [z_main, z_after_level1, ...]; groups[level] is LongTensor [B,H,W]."""
        z, emb = self.main(x)
        outs = [z]
        levels = self.levels if upto is None else self.levels[:upto]
        for lv in levels:
            gm = groups[lv]
            delta = torch.zeros_like(z)
            for g, mod in self.mods[lv].items():
                mask = (gm == int(g))
                if mask.any():
                    delta = delta + mod(emb, z, local) * mask.unsqueeze(1).to(z.dtype)
            z = z + delta
            outs.append(z)
        return outs

    # ---- persistence ---------------------------------------------------------------------
    def save_main(self, path, extra: dict | None = None):
        self.main_id = self.main_id or uuid.uuid4().hex[:12]
        torch.save({"state": self.main.state_dict(), "hparams": self.main.hparams,
                    "main_id": self.main_id, **(extra or {})}, path)

    @staticmethod
    def load_main(path, map_location="cpu") -> tuple["GLRN", dict]:
        ck = torch.load(path, map_location=map_location, weights_only=False)
        main = UNet(**ck["hparams"])
        main.load_state_dict(ck["state"])
        m = GLRN(main)
        m.main_id = ck["main_id"]
        return m, ck

    def active_groups(self) -> dict[str, list[int]]:
        return {lv: sorted(int(g) for g in self.mods[lv]) for lv in self.levels}

    def save_module(self, path, level: str, group: int, extra: dict | None = None):
        mod = self.mods[level][str(group)]
        upstream = {lv: g for lv, g in self.active_groups().items()
                    if self.levels.index(lv) < self.levels.index(level)}
        torch.save({"state": mod.state_dict(), "hparams": mod.hparams, "level": level,
                    "group": group, "main_id": self.main_id, "upstream": upstream,
                    **(extra or {})}, path)

    def load_modules(self, module_dir, levels: list[str], map_location="cpu", strict=False):
        """Attach every saved module under module_dir/<level>/*.pt for the given levels."""
        self.levels = list(levels)
        for lv in levels:
            if lv not in self.mods:
                self.mods[lv] = nn.ModuleDict()
        for lv in levels:
            for p in sorted(Path(module_dir, lv).glob("group_*.pt")):
                ck = torch.load(p, map_location=map_location, weights_only=False)
                if ck["main_id"] != self.main_id:
                    msg = f"{p.name}: trained on main {ck['main_id']}, current {self.main_id}"
                    if strict:
                        raise ValueError(msg)
                    warnings.warn(msg + " -> skipped (retrain this module)")
                    continue
                mod = ResidualModule(**ck["hparams"])
                mod.load_state_dict(ck["state"])
                self.add_module_for(lv, ck["group"], mod)
                self.module_info[(lv, ck["group"])] = {k: v for k, v in ck.items()
                                                      if k not in ("state",)}
        now = self.active_groups()
        for (lv, g), info in self.module_info.items():
            for up_lv, up_groups in info.get("upstream", {}).items():
                if now.get(up_lv) != up_groups:
                    warnings.warn(f"module {lv}/{g} was trained with {up_lv} modules "
                                  f"{up_groups}, now {now.get(up_lv)}; consider retraining")
        return self
