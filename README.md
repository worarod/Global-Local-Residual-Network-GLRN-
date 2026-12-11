# GLRN: Global-Local Residual Network for Wildfire Risk Prediction

Daily wildfire risk maps for Thailand on a 1 km grid, 3 / 5 / 7 days ahead.
GLRN splits the problem into a **global model that only sees nature** and **small local modules
that learn place-specific behaviour**, so the global part can be carried to other countries.

> ภาษาไทย: [README_TH.md](README_TH.md)

![Example risk maps](docs/figures/test_examples.png)
*Test tiles (2026): NDVI, burned-area label, risk from `main` alone, and risk after the country module.*

---

## Idea

Wildfire risk has two parts:

1. **Natural conditions** (dry fuel, humidity, heat, terrain) behave the same way everywhere.
2. **Human burning** (agricultural burning, foraging, seasonal habits) is local and hard to model from
   satellites alone.

A single model trained on both learns them mixed together, and does not transfer to a new region.
GLRN keeps them apart:

```mermaid
flowchart LR
    N["Natural features<br/>weather · soil · vegetation · LST · terrain"] --> M["main<br/>(U-Net, trained once, frozen)"]
    M -->|z_main| S1(("+"))
    M -->|embedding| C["country module"]
    L["Local features<br/>fire history · day of year"] --> C
    C -->|Δz_country| S1
    S1 --> S2(("+"))
    M -->|embedding| R["region module<br/>(one per region, optional)"]
    L --> R
    R -->|Δz_region| S2
    S2 --> P["risk = sigmoid(z)"]
```

```
z = z_main + Δz_country + Δz_region
```

- **main**: multi-head U-Net (h3 / h5 / h7) that only sees natural drivers. It is trained once and then frozen.
  There are no calendar or fire-history inputs, so it can be applied to another country as it is.
- **module**: a small residual network that gets main's embedding, main's prediction and local features
  (satellite fire history, day of year). The last layer starts at zero, so a newly attached module
  returns exactly main's prediction. A module is **kept only if it improves PR-AUC inside its own area**
  on held-out data. Where no module exists, the system falls back to `main`.

## Results

Test set: year 2026 (never used for training, model selection or thresholds).
Target: `burned_h7` = burned area (MODIS MCD64A1) within the next 7 days.
Fires are rare: about 0.09% of cell-days.

### How many fires are caught if we only watch the riskiest X% of the area each day

![Recall at alert budget](docs/figures/recall_at_alert_budget.png)

| Watch the riskiest… | Random | main | main + country module |
|---|---|---|---|
| 1% of the area | 1% | ≈ 13% of fires | ≈ 24% of fires |
| 5% of the area | 5% | ≈ 43% | ≈ 61% |
| 10% of the area | 10% | ≈ 64% | ≈ 78% |
| 20% of the area | 20% | ≈ 83% | ≈ 91% |

<sub>Best run (exp6), `burned_h7`, read from the figure above. Values are weighted back to the real fire rate.</sub>

### PR-AUC and lift (test 2026, best run)

| Model | h3 | h5 | h7 | Lift h7 (× better than random) |
|---|---|---|---|---|
| main (nature only) | 0.0041 | 0.0063 | 0.0084 | 9.1× |
| **main + country module** | **0.0125** | **0.0150** | **0.0173** | **18.8×** |

Across five runs with different data handling, `main + country module` stayed at
**12–19× lift for h7** and caught **≈ 74–78% of fires in the riskiest 10% of the area**.
In the best run it beat a LightGBM baseline that uses every feature at every alert budget,
and `main` alone matched or beat LightGBM trained on the same nature-only features.

![PR curves](docs/figures/pr_curves.png)

The country module's highest-scoring cells are almost all real fires (precision near 1 at the top of the ranking);
`main` alone has no such high-confidence region.

**Thresholds.** A threshold chosen on 2025 to catch 70% of fires caught only about 53% in 2026
(see [confusion matrices](docs/figures/confusion_matrices.png)), so for real use a daily alert budget
("watch the riskiest X%") is more stable than a fixed probability threshold.
Full experiment log: [docs/RESULTS.md](docs/RESULTS.md).

### What main relies on

![Feature group importance](docs/figures/feature_group_importance.png)

Permutation importance on validation, swapping each feature group with another tile **from the same day**.
Vegetation state (Sentinel-2, MODIS) and terrain dominate, followed by night-time land-surface temperature.
Shuffling rain / dry-spell features *improved* validation slightly in two runs, so they are the next candidate to drop.

## Data

Built from the team's `wildfire_thailand_v3` pipeline (Google Earth Engine), 2021 – 2026:

| Group | Source |
|---|---|
| Rain, dry spell | CHIRPS, GSMaP |
| Humidity, temperature, wind, soil moisture | ERA5-Land, SMAP |
| Land-surface temperature | MODIS MOD11A1 |
| Vegetation | MODIS NDVI/EVI, Sentinel-2 NDMI/NDVI |
| Terrain | NASADEM (elevation, slope, aspect) |
| Fire history (modules only) | VIIRS FIRMS hotspots |
| Label | MODIS MCD64A1 burned area |

Grid: EPSG:6933 equal-area, 1 km cells (831 × 1874), about 515,000 land cells per day, about 1.1 billion cell-days in total.
**The data is not included in this repository** (size and source licences).

### Sampling

The map is cut into non-overlapping 64 × 64 tiles. Tile-days are grouped by the earliest horizon with fire
(`h3`, `h5`, `h7`, none). Fire tiles are kept per fire event, with near-duplicate consecutive days capped,
and no-fire tiles are subsampled. Every row carries a `weight`, so metrics can be weighted back to the true fire rate.

## Repository

```
notebooks/
  nb0_static_features_colab.ipynb Earth Engine -> module-only static layers (land cover, population,
                                  distance to settlements, 2001-2020 monthly burn climatology)
  nb1_filter_to_csv_colab.ipynb   daily parquet  -> balanced tile CSV (Colab, CPU)
  nb2_train_glrn_local.ipynb      train main + modules, evaluate, save (local GPU)
  nb2_train_glrn_colab.ipynb      same, for Colab
  nb3_ensemble_local.ipynb        combine runs with different seeds, seed spread, ensemble
  src/                            notebook sources (python, `# %%` cells); build.py makes the .ipynb
glrn/                             package version: full-map training and inference, GeoTIFF export
  model.py                        UNet, ResidualModule, GLRN (chained levels, plug-in modules)
configs/province_to_region_6.csv  province -> 6 regions (for region modules)
tests/make_synthetic.py           fake data in the same schema, for testing the pipeline
docs/                             results and figures
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu12X   # match your CUDA
.venv\Scripts\python -m pip install -r requirements.txt
```

1. Run `nb1_filter_to_csv_colab.ipynb` on the daily table, then download the CSV folder.
2. Copy `glrn_local_config.example.json` to `glrn_local_config.json` and set your paths.
3. Run `nb2_train_glrn_local.ipynb`. Results, figures and `main.pt` / `modules/` go to `OUT_DIR`.

Load a trained model:

```python
from glrn.model import GLRN
model, ckpt = GLRN.load_main("main.pt")
model.load_modules("modules", ["country", "region"])   # missing modules are skipped
```

Test without real data:

```bash
python tests/make_synthetic.py /tmp/syn/table
```

## Experiment options

All set in `glrn_local_config.json` (see the example file) unless noted.

| Option | Where | What it does |
|---|---|---|
| `SEED`, then notebook 3 | nb2, nb3 | Run the same setting with several seeds, then report mean ± std and an ensemble (average logits) |
| `USE_EMA` | nb2 | Evaluate and save an exponential moving average of the weights instead of one noisy epoch |
| `DROP_FEATURE_GROUPS` | nb2 | Remove feature groups from `main` (e.g. `["rain/dryness"]`) |
| `MODULE_STATIC_FILE` | nb0 → nb2 | Human-side static layers for **modules only**; `*_m01..m12` columns are matched to the month of each day |
| `HARD_NEG_FRAC` | nb1 | Share of no-fire tiles taken near fires (same tile ±30 days or a neighbouring tile the same day), with per-stratum weights |
| `SPLIT_BY_YEAR` | nb1 | Rolling-origin tests, e.g. train 2021–2022 / validation 2023 / test 2024, with a 7-day embargo |
| `TOLERANCE_CELLS` | nb2 | Extra recall table that accepts an alert within 1 cell of a burned cell (labels are spatially uncertain) |

## Limitations

- The label is **satellite burned area**, not verified fire incidents, and a zero is not a confirmed "no fire".
- Metrics are computed on sampled tiles weighted back to the real fire rate, not on full national maps.
- Scores are much higher on validation (2025) than on test (2026). Most of the gap comes from fires in
  March 2026 that do not look like earlier years. Validation also contains only about 300 independent fire
  events, so scores are noisy.
- Validation scores are noisy from epoch to epoch. A smaller `main` (BASE_CH 24) trained longer before
  overfitting (best epoch 19 instead of 6) and scored best, but each setting has been run only once (one seed).
- Region modules need province boundaries, which are not included yet.

## Team

Team Sentinel001, KMUTT. GLRN model and training: Win. Data pipeline: team members.
Part of the FireWatch wildfire monitoring project.

## License

See [LICENSE](LICENSE).
