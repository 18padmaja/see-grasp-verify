.PHONY: setup scene demo test benchmark report

setup:
	pip install -r requirements.txt

scene:
	python scripts/run_scene.py

demo:
	python scripts/run_demo.py

test:
	pytest -q

benchmark:
	python scripts/run_benchmark.py --config configs/benchmark.yaml --episodes 150 --output results/benchmark_v1

report:
	python scripts/make_report.py --results results/benchmark_v1
