FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build artifacts (data, models, index) inside the image so the API works out of the box.
RUN python -m data.generate_data && python -m detection.evaluate && python -m rag.ingest && python -m agent.tools --export-schemas
ENV LLM_MODE=mock
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
