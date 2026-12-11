# Experiment log

All numbers are on the **test set (2026)** unless marked *val*. PR-AUC is weighted back to the real fire rate
(test prevalence: h3 0.044%, h5 0.069%, h7 0.092%). Lift = PR-AUC ÷ prevalence.
"Recall @ X%" = share of fires that fall inside the riskiest X% of the area.

## Runs

| Run | Data / change | main PR-AUC (h3 / h5 / h7) | main + country PR-AUC (h3 / h5 / h7) | Lift h7 (+country) | Recall @5% / @10% (h7, +country) |
|---|---|---|---|---|---|
| exp1 | First version (v1 data): date-split modules, small module | 0.0050 / 0.0072 / 0.0084 | module rejected | – | – |
| exp2 | v2 data (more tiles), flips, dropout, early stopping, edge mask, week-interleaved module split, larger module trained on train + val | 0.0033 / 0.0050 / 0.0065 | 0.0118 / 0.0137 / 0.0151 | 16.4× | – |
| exp3 | Same setup as exp2, rerun on a local GPU (adds recall-at-budget, lift) | 0.0027 / 0.0040 / 0.0053 | 0.0080 / 0.0111 / 0.0126 | 13.7× | 54.6% / 73.8% |
| exp4 | Near-duplicate days capped (≤ 2 per fire event) | 0.0026 / 0.0039 / 0.0051 | 0.0077 / 0.0094 / 0.0115 | 12.5× | 55.6% / 76.6% |
| exp5 | + terrain (NASADEM) in main | 0.0033 / 0.0049 / 0.0066 | 0.0078 / 0.0103 / 0.0122 | 13.2× | ≈ 58% / ≈ 76% |
| **exp6** | **Same as exp5, smaller main (BASE_CH 32 → 24), batch 16** | **0.0041 / 0.0063 / 0.0084** | **0.0125 / 0.0150 / 0.0173** | **18.8×** | **≈ 61% / ≈ 78%** |

## Baselines on the same test set

| Run | LGBM nature (h3 / h5 / h7) | LGBM nature + local (h3 / h5 / h7) |
|---|---|---|
| exp2 | 0.0030 / 0.0043 / 0.0060 | 0.0092 / 0.0125 / 0.0121 |
| exp3 | 0.0030 / 0.0044 / 0.0059 | 0.0092 / 0.0126 / 0.0121 |

LightGBM is trained on pixels of the same training tiles with the same features.
In exp4 its early stopping was unstable (fixed in exp5 by stopping on log-loss), so exp4 LightGBM numbers are not used.

In exp6, compared by recall at the same alert budget (h7): LightGBM nature + local ≈ 19 / 58 / 76 / 91% at 1 / 5 / 10 / 20%,
versus GLRN main + country ≈ 24 / 61 / 78 / 91%. LightGBM nature ≈ main (≈ 43% / 63% at 5% / 10%).

## Findings

- **The country module is the largest single gain:** it raised lift from about 6× to 12–16× in every run.
  It adds what nature alone cannot see: recent satellite fire history and season.
- **Terrain helps the nature-only model** (main PR-AUC up 26–29% in exp5, and recall in the riskiest 1% of the area
  roughly doubled). It adds little after the country module, because fire history already encodes where fires recur.
- **Class weighting did not help** (val 0.0244 vs 0.0247, then 0.0201 vs 0.0208) and overfit sooner.
  Tile-level balancing plus focal loss is enough.
- **The val→test gap is not caused by label imbalance:** validation and test have similar fire rates, and class
  weighting did not change it. It is concentrated in March 2026 (lift 2–3× versus 6–16× in other months), and
  LightGBM drops the same way, so it points to fires in 2026 behaving differently from earlier years.
- **A smaller main generalises better** (exp6): with BASE_CH 24 the best validation epoch moved from 6 to 19, and test
  PR-AUC rose 25–29% for main and 42–60% for main + country. One seed only; worth repeating.
- **Rain / dry-spell features look harmful:** shuffling them improved validation PR-AUC by about 7% in both exp5 and exp6.
- **Few independent events:** the training sample contains about 1,800 distinct fire events, and validation and
  test about 300 each, because consecutive days of one fire look almost identical. This limits how far scores can be trusted.
- **Thresholds chosen on validation transfer poorly to test** (target recall 70% on val gives about 52–60% on test; 53% in exp6).
  An alert budget ("watch the riskiest X% each day") is more stable for real use.

## Planned runs

| Run | Change from exp6 | Question |
|---|---|---|
| exp7 | drop `rain/dryness`, EMA, 3 seeds + ensemble | Is rain really harmful, and how large is seed-to-seed noise? |
| exp8 | + module static layers (land cover, population, settlements, burn climatology) | Does human-side context help the country module? |
| exp9 | v3 data + hard negatives | Does more and harder training data help `main`? |
| roll-1/2 | train ≤ 2022 → test 2023, train ≤ 2023 → test 2024 | Is the weak March 2026 specific to that year? |

## Figures (exp6)

| | |
|---|---|
| ![](figures/recall_at_alert_budget.png) | ![](figures/pr_curves.png) |
| ![](figures/feature_group_importance.png) | ![](figures/main_training.png) |

![](figures/confusion_matrices.png)

Fire rate by month (test fires are almost all January–April 2026):

![](figures/label_by_month.png)
