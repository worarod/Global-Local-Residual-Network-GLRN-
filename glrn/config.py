"""Configuration for GLRN (Global-Local Residual Network).

main   : U-Net over the 1 km raster, nature-only inputs, trained once, frozen.
module : small residual nets added on top of main, one per group in a level
         (e.g. level "forest" -> one module per forest type, level "region" -> one per ภาค).
         Levels are chained: z = z_main + dz_level1 + dz_level2 + ...
         Any module may be missing; the system still runs on whatever is present.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------
# Feature lists (column names in wildfire_thailand_v3/table/daily)
# --------------------------------------------------------------------------------------

# Natural drivers only: weather, soil, vegetation, land-surface temperature, and the
# "age" of each satellite value. No calendar features and no fire history, so main can
# be carried to another country.
MAIN_FEATURES: list[str] = [
    # rain / dryness
    "rain_sum_1d", "rain_sum_3d", "rain_sum_7d", "rain_sum_30d",
    "dry_days_30d", "dry_spell_days",
    # humidity / temperature / wind (ERA5-Land)
    "rh_7d", "rh_last", "rh_min_7d", "rh_min_last",
    "tmax_7d", "tmax_last",
    "u_7d", "u_last", "v_7d", "v_last", "ws_7d", "ws_last",
    # soil moisture
    "swvl1_7d", "swvl1_last", "smap_sm_last", "smap_age",
    # land-surface temperature
    "lst_day_8d", "lst_day_last", "lst_day_age",
    "lst_night_8d", "lst_night_last", "lst_night_age",
    # vegetation
    "ndvi", "ndvi_anom", "ndvi_z", "evi", "evi_anom", "evi_z",
    "ndmi_s2", "ndvi_s2", "s2_age_stamps",
]

# Features that only modules may see: calendar and satellite fire history. These carry
# local human burning patterns, which is exactly what the regional modules should learn.
LOCAL_FEATURES: list[str] = [
    "doy_sin", "doy_cos",
    "fire_n_cell_1d", "fire_n_cell_7d", "fire_n_cell_30d", "fire_n_cell_365d",
    "fire_n_nbhd_1d", "fire_n_nbhd_7d", "fire_n_nbhd_30d", "fire_n_nbhd_365d",
    "fire_frp_nbhd_1d", "fire_frp_nbhd_7d", "fire_frp_nbhd_30d", "fire_frp_nbhd_365d",
    "days_since_fire_cell", "days_since_fire_nbhd",
]

TARGETS: list[str] = ["burned_h3", "burned_h5", "burned_h7"]

# Column groups that get a "value is missing" channel (high null rate in the QA audit).
MISSING_FLAG_FEATURES: list[str] = [
    "lst_day_8d", "lst_night_8d", "smap_sm_last", "ndmi_s2", "ndvi", "days_since_fire_cell",
]

# Per-feature transform applied before storage: "log1p" for heavy-tailed counts/sums,
# ("clip", lo, hi) for z-scores with extreme tails.
TRANSFORMS: dict = {
    **{c: "log1p" for c in ["rain_sum_1d", "rain_sum_3d", "rain_sum_7d", "rain_sum_30d"]},
    **{c: "log1p" for c in LOCAL_FEATURES if c.startswith(("fire_n_", "fire_frp_", "days_since"))},
    "ndvi_z": ("clip", -10.0, 10.0),
    "evi_z": ("clip", -10.0, 10.0),
}


@dataclass
class Config:
    # ---- data ------------------------------------------------------------------------
    table_root: str = "wildfire_thailand_v3/table/daily"   # folder of daily parquet files
    data_dir: str = "glrn_data"                            # output of prepare.py
    run_dir: str = "runs"                                  # checkpoints / reports
    grid_width: int = 831                                  # from wildfire_features/config.py
    grid_height: int = 1874
    grid_crs: str = "EPSG:6933"
    grid_x0: float = 9_378_000.0                           # left edge (m)
    grid_y0: float = 2_574_000.0                           # top edge (m)
    grid_res: float = 1000.0
    months: list[int] | None = None   # e.g. [1,2,3,4,5] to keep only fire season days

    main_features: list[str] = field(default_factory=lambda: list(MAIN_FEATURES))
    local_features: list[str] = field(default_factory=lambda: list(LOCAL_FEATURES))
    targets: list[str] = field(default_factory=lambda: list(TARGETS))

    # Which days each role uses. "splits" = values of the `split` column;
    # "fraction" = slice of those days in date order. Main must never see module_* days
    # during training, otherwise the residual it leaves behind is too small to learn.
    roles: dict = field(default_factory=lambda: {
        "main_train":   {"splits": ["train"], "fraction": [0.0, 1.0]},
        "main_val":     {"splits": ["validation"], "fraction": [0.0, 1.0]},
        "module_train": {"splits": ["validation"], "fraction": [0.0, 0.6]},
        "module_val":   {"splits": ["validation"], "fraction": [0.6, 1.0]},
        "test":         {"splits": ["test"], "fraction": [0.0, 1.0]},
    })

    # ---- main (U-Net) ----------------------------------------------------------------
    base_channels: int = 32
    depth: int = 4
    patch: int = 256
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    patches_per_epoch: int = 4000
    pos_patch_frac: float = 0.5       # share of patches centred on a positive cell
    loss: str = "focal"               # "bce" or "focal"
    focal_gamma: float = 2.0
    pos_weight: float = 1.0
    amp: bool = True
    num_workers: int = 4
    eval_days: int = 40               # how many val days to score each epoch (full maps)
    tile: int = 512                   # tiled inference size
    seed: int = 42

    # ---- modules ---------------------------------------------------------------------
    module_hidden: int = 32
    module_use_local: bool = True     # feed LOCAL_FEATURES into modules
    module_lr: float = 1e-3
    module_epochs: int = 15
    module_patches_per_epoch: int = 1500
    module_patch: int = 128
    module_delta_l2: float = 1e-3     # penalty on dz^2: only correct when confident
    module_min_gain: float = 0.0      # keep a module only if PR-AUC gain > this
    module_min_positives: int = 200   # skip groups with fewer positive cells in module_train

    # --------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path | None, **overrides) -> "Config":
        data = json.loads(Path(path).read_text()) if path else {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)
