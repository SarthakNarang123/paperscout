# paperscout API image (CPU only).
# The corpus is NOT baked in: build it on the host with experiments/01-02 and
# mount the data directory:
#   docker build -t paperscout .
#   docker run -p 8000:8000 -v "$PWD/data:/app/data" -e ANTHROPIC_API_KEY paperscout
FROM python:3.12-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PAPERSCOUT_DATA=/app/data PAPERSCOUT_THREADS=2

# CPU-only torch first (the default wheel pulls CUDA libraries, ~2 GB).
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

EXPOSE 8000
CMD ["uvicorn", "paperscout.api:app", "--host", "0.0.0.0", "--port", "8000"]
