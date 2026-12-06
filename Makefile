.PHONY: data train test app api
PY ?= python3
data:
	$(PY) -m data.generate_data
train:
	$(PY) -m detection.evaluate
	$(PY) -m rag.ingest
	$(PY) -m agent.tools --export-schemas
test:
	$(PY) -m pytest -q
app:
	streamlit run app/streamlit_app.py
api:
	uvicorn api.main:app --reload --port 8000
