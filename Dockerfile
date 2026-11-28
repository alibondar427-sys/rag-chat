FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/hf_cache

WORKDIR /app

# CPU-only torch first (much smaller than the CUDA build)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies before code, so this layer is cached
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY rag.py llm.py logger.py ingest.py textclean.py build_index.py ./
COPY data/test.pdf data/test.pdf

# Build the vector index at image build time
RUN python build_index.py

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]