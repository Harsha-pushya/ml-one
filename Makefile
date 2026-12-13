# Reads project scripts; creates the environment, pipeline outputs, or local app.
.PHONY: setup pipeline pipeline-subset app clean

setup:
	bash setup.sh

pipeline:
	. venv/bin/activate && python run_all.py

pipeline-subset:
	. venv/bin/activate && python run_all.py --allow-subset

app:
	. venv/bin/activate && streamlit run app/app.py --server.address 127.0.0.1 --server.headless false --browser.serverAddress localhost --browser.gatherUsageStats false

clean:
	rm -rf venv __pycache__ src/__pycache__ app/__pycache__ data/processed/* models/*.joblib results/*.csv results/*.png results/conclusion.txt results/pipeline_complete.txt results/dataset_summary.json
