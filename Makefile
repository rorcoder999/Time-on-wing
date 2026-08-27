# TIME-ON-WING — everything the report depends on, in dependency order.
PY ?= python

.PHONY: all data test eda benchmark analysis trajectories caps report dashboard clean

## Full reproduction: raw data -> benchmark -> analysis -> RESULTS.md
all: data benchmark trajectories analysis caps report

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

clean:
	rm -rf results/runs results/analysis results/figures dev_plots
