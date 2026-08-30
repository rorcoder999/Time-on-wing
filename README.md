# TIME-ON-WING

Remaining-useful-life estimation for turbofan engines on the NASA C-MAPSS
benchmark — with uncertainty, a degradation-onset detector, and a maintenance
decision layer that turns a RUL distribution into a removal recommendation
under an explicit cost asymmetry.

*Time on wing* is the number a maintenance planner actually manages: how long
an engine stays installed before it comes off. The model is a means to that
decision, not the deliverable.

**All measured results live in [`RESULTS.md`](RESULTS.md)**, generated from run
artifacts by `python -m timeonwing.experiments.report`. No number in this
repository is typed by hand.

---

## What this is, and what it deliberately is not

C-MAPSS is the most over-solved benchmark in prognostics: a 30-cycle window
into a two-layer LSTM, RMSE on FD001, done. That project has been built a
thousand times and it answers a question nobody in a maintenance organisation
asked. The things that make an RUL model usable are not architectural, so this
repository spends its effort elsewhere:

1. **Condition-wise normalisation.** On FD002/FD004 the six flight conditions
   dominate every sensor. Standardising *within* operating condition, fit on
   train only, moves those subsets further than any model change.
   ([the picture](dev_plots/scaling_comparison_FD004.png))
2. **Splitting by engine, never by window.** Windows from one engine overlap in
   time and share that engine's build offset. Every split and every CV fold here
   groups on unit id, and there is no code path that partitions a windowed array
   directly.
3. **All four subsets, RMSE *and* the NASA asymmetric score.** A model that
   wins on RMSE and loses on the score is the worse model for the job, because
   the score is the one that knows a late prediction means an in-service
   failure.
4. **Baselines that are not strawmen.** Naive-mean and a last-cycle ridge —
   given the engine's age, because a planner always knows time on wing — run in
   every benchmark and appear in every table.
5. **Distributions, not point estimates.** Quantile gradient boosting, a
   five-seed heteroscedastic deep ensemble, and MC dropout, all scored on
   coverage, interval width and calibration.
6. **A decision layer.** Removal lead times that minimise expected cost under a
   stated `C_failure : C_removal` ratio, measured against run-to-failure and a
   cost-optimal hard-time limit.
7. **An explicit account of why this benchmark is easier than reality** — see
   [Limitations](#limitations), which is the most important section here.

---

## Quick start

```bash
pip install -e ".[deep,dashboard,dev]"
python scripts/download_data.py        # NASA C-MAPSS -> data/raw/ (not committed)
make all                               # benchmark -> analysis -> RESULTS.md
streamlit run timeonwing/dashboard/app.py
```

**On Windows**, double-click [`start_dashboard.bat`](start_dashboard.bat) instead.
It builds a virtual environment, installs what the dashboard needs, fetches the
data set on first run, and opens the app. It deliberately skips PyTorch: the
dashboard displays a completed run rather than training anything, so it needs
neither the dependency nor the download. Add it with
`.venv\Scripts\pip install -e ".[deep]"` if you also want to run the sequence
models.

`pyproject.toml` states the version ranges the code supports.
[`requirements-lock.txt`](requirements-lock.txt) states the exact versions the
committed results were produced with — pin to it before concluding that a
regenerated number has drifted:

```bash
pip install -r requirements-lock.txt   # then pip install -e . --no-deps
```

| fleet | engine |
|---|---|
| ![fleet](docs/screenshots/dashboard_fleet.png) | ![engine](docs/screenshots/dashboard_engine.png) |
| every engine sorted by predicted RUL, interval as a bar, one alarm colour for the engines the policy has called | sensor traces with detected onset, the fused health index, and how the estimate and its interval evolved as the record arrived |

| model | policy |
|---|---|
| ![model](docs/screenshots/dashboard_model.png) | ![policy](docs/screenshots/dashboard_policy.png) |
| error against true RUL, calibration, the four-subset benchmark, and the per-subset data-handling facts | the cost-ratio slider driving the removal limit, against run-to-failure and hard-time replacement |

`make all` runs the four-subset benchmark across nine models, the post-run
analysis (error structure, onset split, calibration, policy sweep), the R_early
sensitivity study, and regenerates `RESULTS.md` and every figure in it. On a
four-core CPU box the whole thing is well under two hours; the baselines and
gradient boosting alone finish in about a minute.

Individual stages:

```bash
make test          # pytest — leakage tests first
make eda           # exploratory plots into dev_plots/
make benchmark     # python -m timeonwing.experiments.run --config experiments/configs/benchmark.yaml
make analysis      # error structure, onset, calibration, policy sweep
make caps          # R_early sensitivity sweep
make report        # regenerate RESULTS.md and its figures
make verify        # re-run the benchmark and diff every metric against the committed one
```

`make verify` exists because "fixed seeds" is a claim worth checking rather than
asserting. It re-runs the whole benchmark into a second directory and compares
every number in every model artifact, ignoring wall-clock timings, which are not
part of a result. On the pinned environment a full clean rebuild reproduces the
committed metrics exactly — training time is the only field that moves.

---

## The data

NASA Prognostics Data Repository, Saxena & Goebel (2008). Four subsets, and the
differences between them are the point:

| subset | train / test engines | operating conditions | fault modes | what it tests |
|:---|---:|---:|---:|:---|
| FD001 | 100 / 100 | 1 | 1 (HPC) | baseline |
| FD002 | 260 / 259 | 6 | 1 (HPC) | condition normalisation |
| FD003 | 100 / 100 | 1 | 2 (HPC + fan) | mode separation |
| FD004 | 249 / 248 | 6 | 2 | both at once |

> The data set's own `readme.txt` states 248 train / 249 test for FD004; the
> files hold 249 / 248. The loader checks both counts and records the erratum
> rather than choosing between being wrong and being noisy.

Each row is one flight cycle: engine id, cycle, three operational settings and
21 sensors. The settings and sensors are named for the engine stations they come
from — `T24_LPC_outlet_temp`, `Nc_core_speed`, `Ps30_HPC_static_pressure` — with
the mapping in one documented table (`timeonwing/data/loader.py::SENSOR_TABLE`).
It costs nothing and it makes every drift plot and feature importance readable.

Test engines are truncated at a random point before failure, with the true RUL
supplied separately. Much of the test set therefore sits at a RUL where the
signal genuinely is not there yet, which is why the error analysis breaks the
results down by true RUL rather than averaging it away.

---

## How it is put together

```
timeonwing/
├── data/          loader · condition clustering · preprocessing · windowing
├── features/      window aggregates · health index · onset detection
├── models/        baselines · gbm · sequence · uncertainty
├── evaluation/    metrics · error analysis · maintenance policy
├── experiments/   config-driven runs · analysis · report generation
├── dashboard/     Streamlit app (see dashboard/DESIGN.md)
└── tests/         leakage tests first
```

### Decisions worth arguing about

**Condition-wise scaling.** The three operational settings are collapsed onto a
coarse grid to recover the exact number of flight conditions, then k-means gives
the centres. The fitter asserts the count against what the subset documents and
checks the clusters are actually separated — on FD002 and FD004 the closest
centre gap is three orders of magnitude larger than the widest within-cluster
radius, so this is not a marginal partition. The measured ratio is recorded per
subset in the run artifacts. Each sensor is then standardised within its
condition, with statistics from training engines only.

**Sensor selection by measurement.** No hardcoded "drop sensors 1, 5, 6, 10, 16,
18, 19" list. A sensor is kept if some operating condition shows real variation
in it — enough distinct levels not to be a quantised constant, and a relative
spread above measurement noise. The measured sets differ per subset (14 sensors
on FD001 and FD002, 15 on FD003, 16 on FD004), and the reason for every drop is
recorded in the run artifacts.

**Piecewise-linear target.** `RUL_label = min(true_RUL, R_early)`. Degradation
is not observable early in life, so a linear label trains the model to predict
something that is not in its inputs. R_early is treated as a hyperparameter with
a sensitivity study behind it, not a constant — see §6 of `RESULTS.md`, where
RMSE and the NASA score disagree about where it should sit.

**Window length.** Capped by the shortest test sequence in the subset: 30 cycles
on FD001 and FD003, 21 on FD002, 19 on FD004. Silently dropping the short test
engines would delete the hardest cases from the evaluation and inflate the
score. Padding is available (`window.padding: edge`) but must be asked for by
name, and the number of padded engines is reported.

**Validation.** `GroupKFold` on engine id. Held-out engines are scored at
randomly sampled truncation points rather than at every cycle, so validation
looks like the published test protocol instead of over-weighting early life.

**Evaluation target.** Primary metrics are computed against the *uncapped*
published test RUL, which is the quantity a planner needs. Capping the
evaluation target as well as the training label — common in the literature —
quietly removes the hardest engines, so those numbers are reported separately
rather than as the headline.

**The predictive distribution.** Quantiles are interpolated in normal-score
space, so the tails decay like a Gaussian instead of terminating at a hard
bound. A hard bound would tell the policy that failing sooner than the model's
lowest quantile is impossible, and the cost ratio would stop moving the
recommendation — the one thing the decision layer exists to do.

**The cost model.** Three quantities in units of one planned removal: an
unplanned in-service failure, a planned removal, and the price of a wasted
cycle. That third term is not optional — without it, "remove the whole fleet
now" is optimal at any cost ratio. It is not a free parameter either: removing
an engine one full lifetime early costs exactly one extra removal, so it is
`C_removal / mean engine life`.

---

## Limitations

C-MAPSS is a simulation. Everything above is honest about this data set and
almost none of it survives contact with a real fleet unchanged. What would have
to change, concretely:

**The degradation is injected, not observed.** Faults are introduced
synthetically into a thermodynamic model and grow monotonically to failure. Real
engines show non-monotonic behaviour — a wash restores EGT margin, a borescope
finding is deferred, performance recovers after a hot section refurbishment. The
fused health index here assumes monotone decline and the CUSUM onset detector
assumes a single change point. On real data both need to be restartable: onset
detection against a *post-maintenance* baseline rather than the engine's first
twenty cycles, and a health index conditioned on the maintenance state.

**There are no maintenance actions.** Every C-MAPSS engine runs from new to
failure with nothing done to it. A real prediction has to be conditioned on the
shop-visit history, and RUL after a shop visit is a different quantity from RUL
before it. That means an event log joined to the sensor record, and a target
defined per on-wing interval rather than per engine.

**There is no missing data and no sensor dropout.** Every cycle has all 21
channels, no gaps, no stuck values, no drifting calibration. Real ACMS/FDR feeds
have dropouts, unit changes, and sensors that fail silently. The pipeline would
need per-channel validity flags, models tolerant of missing channels (masking in
the sequence models; native missing handling is already there in LightGBM), and
a monitor for the case where a "degradation trend" is actually a sensor drifting
out of calibration.

**Operating conditions are six exact points.** Recovering them is a rounding
exercise. A real fleet flies a continuum of altitudes, Mach numbers and derates,
so condition-wise standardisation has to become a regression-based normalisation
— fit expected sensor value as a function of the flight condition on healthy
data, and model the *residual*. The code is structured for that: the condition
model is a separate, swappable object, and everything downstream consumes the
residual.

**There is no fleet heterogeneity.** One engine type, one operator, one
maintenance standard. Real data spans variants, thrust ratings, operators with
very different route structures, and installation positions. That is a
grouped-effects problem: unit-grouped CV is the right start, but operator- and
variant-level holdouts are what would actually tell you whether the model
transfers.

**The fault modes are clean and known.** Two modes, cleanly separated, both
present in training. Real failures include modes that are not in the training
data at all, which makes this partly a novelty-detection problem: an engine
whose residual pattern matches nothing in the fleet history should be flagged as
*unmodelled*, not given a confident RUL.

**The test truncation distribution is arbitrary.** Test engines are cut at
random points, so a large part of the test set is at a RUL that nothing in the
sensors could reveal. That flatters nothing — it depresses every headline
metric — but it also means the headline metric is a blend of two very different
regimes. The pre/post-onset split in §4 of `RESULTS.md` is the honest version,
and on a real fleet the pre-onset population is exactly the population you would
*not* run a prognostic on.

**The cost model is a stand-in.** A real removal decision involves shop capacity,
spare-engine availability, lease terms, the cost of an AOG, and a scheduled
maintenance calendar that removals get bundled into. The decision layer here
prices three things and optimises one number. It is the right *shape* — take an
expectation over a predictive distribution against an explicit asymmetric cost —
and the next step is a scheduling problem, not a better regression.

---

## Reference

A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for
Aircraft Engine Run-to-Failure Simulation", *International Conference on
Prognostics and Health Management*, Denver CO, 2008.
