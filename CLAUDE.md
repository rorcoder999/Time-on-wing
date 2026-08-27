# TIME-ON-WING — project context

## What this is
Remaining useful life estimation for turbofan engines on the NASA C-MAPSS
benchmark, with uncertainty quantification and a maintenance decision layer.
The output is a removal recommendation under an explicit cost model, not a
point RUL number.

## Non-negotiable rules

1. **Split by unit, never by window.** Every train/val split and every CV fold
   groups on engine unit id. Windows from one unit must never appear on both
   sides of a split. Use GroupKFold. If you write a plain train_test_split on a
   windowed array, that is a leakage bug.

2. **All scaler and imputer statistics are fit on TRAIN ONLY**, then applied.
   No fitting on the combined set, ever, for any subset.

3. **Condition-wise normalisation on FD002 and FD004.** Cluster the three
   operational settings into the six operating conditions, then standardise each
   sensor within its condition. Global standardisation on these subsets is wrong
   and buries the degradation signal.

4. **Report all four subsets, RMSE AND the NASA asymmetric score.** Never present
   FD001 alone. The score's asymmetry (late predictions penalised harder) must be
   implemented exactly as specified in Saxena & Goebel (2008).

5. **Name sensors physically** (T24_LPC_outlet_temp, Nc_core_speed, ...), not
   sensor_1..21. Keep the mapping in one documented table
   (`timeonwing/data/loader.py::SENSOR_TABLE`).

6. **Baselines are first-class.** Naive-mean and last-cycle ridge run in every
   benchmark and appear in every results table. If a deep model barely beats
   ridge, that gets reported prominently, not buried.

7. **No hardcoded "drop these sensor indices" lists.** Determine uninformative
   features by measured variance per subset, and log what was dropped and why.

8. **Window length must respect the shortest test sequence in the subset.**
   Silently dropping short test units is forbidden. If padding is used, it is
   explicit, documented, and reported.

9. Config-driven experiments, fixed seeds, results tables generated from run
   artifacts. Never hand-write a number into the report.

## Stack
Python 3.11 · pandas · scikit-learn · LightGBM · PyTorch · ruptures · pytest ·
Streamlit. Keep the deep-learning dependency out of the data and evaluation
packages (`timeonwing.data`, `timeonwing.features`, `timeonwing.evaluation`
must import without torch installed).

## Layout
```
timeonwing/
├── data/        loader, condition clustering, preprocessing, windowing
├── features/    rolling stats, health index, degradation onset
├── models/      baselines, gbm, sequence, uncertainty
├── evaluation/  metrics, analysis, policy
├── experiments/ config-driven runs, results table generation
├── dashboard/   Streamlit app
└── tests/       leakage tests first
```
Raw C-MAPSS text files live in `data/raw/` (not committed — run
`python scripts/download_data.py`). Run artifacts land in `results/`.

## Testing
Leakage tests are the priority: assert that no unit appears across a split, that
scalers fit on train have not seen test, and that the NASA score matches
hand-computed values for known (d, score) pairs including the asymmetry.
Run with `pytest -q`.
