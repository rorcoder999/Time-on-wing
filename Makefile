# TIME-ON-WING — everything the report depends on, in dependency order.
PY ?= python

.PHONY: all data test eda benchmark analysis trajectories caps report dashboard freeze verify clean

## Full reproduction: raw data -> benchmark -> analysis -> RESULTS.md
## Rebuilds everything `make clean` removes, dev_plots included.
all: data eda benchmark trajectories analysis caps report

data:
	$(PY) scripts/download_data.py

test:
	$(PY) -m pytest

eda:
	$(PY) scripts/eda.py

benchmark:
	$(PY) -m timeonwing.experiments.run --config experiments/configs/benchmark.yaml

analysis:
	$(PY) -m timeonwing.experiments.analyse --run results/runs/benchmark

trajectories:
	$(PY) scripts/trajectories.py --run results/runs/benchmark

caps:
	$(PY) scripts/rul_cap_sweep.py

report:
	$(PY) -m timeonwing.experiments.report --run results/runs/benchmark

dashboard:
	streamlit run timeonwing/dashboard/app.py

## Re-pin requirements-lock.txt to the versions currently installed
freeze:
	$(PY) scripts/freeze_environment.py

## Re-run the benchmark into a second directory and diff every metric
verify:
	$(PY) -m timeonwing.experiments.run --config experiments/configs/benchmark.yaml \
		--run-name benchmark_verify
	$(PY) scripts/check_reproducibility.py results/runs/benchmark results/runs/benchmark_verify

clean:
	rm -rf results/runs results/analysis results/figures dev_plots
