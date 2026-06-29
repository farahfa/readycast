# READYCAST — turnkey commands
.PHONY: help setup data demo run regen api copilot edge deploy clean

help:
	@echo "READYCAST targets:"
	@echo "  make setup      install Python deps (engine + API + co-pilot)"
	@echo "  make data       generate the synthetic MAGTF dataset"
	@echo "  make demo       run the full pipeline + print validation metrics"
	@echo "  make regen      regenerate data, then run the pipeline"
	@echo "  make api        serve the partner API on :8080 (uvicorn)"
	@echo "  make copilot    run the Logistics Co-Pilot demo questions"
	@echo "  make edge       run the edge node (disconnected forecast + sync)"
	@echo "  make deploy     cdk deploy the cloud stack (needs AWS creds)"
	@echo "  make clean      remove generated outputs + edge spool"

setup:
	pip install -r requirements.txt

data:
	python data/generate_synthetic_data.py

demo run:
	python run_demo.py

regen:
	python run_demo.py --regen

api:
	uvicorn api.app:app --reload --port 8080

copilot:
	python copilot/copilot.py

edge:
	READYCAST_EDGE_NODE=FOB_FALCON python edge/edge_runner.py

deploy:
	cd infra && pip install -r requirements.txt && cdk deploy --require-approval never

clean:
	rm -rf outputs/*.json edge/spool */__pycache__ __pycache__
