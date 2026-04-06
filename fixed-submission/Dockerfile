FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (maximise layer cache hits)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the source files — NOT the Windows venv/
COPY app.py       .
COPY models.py    .
COPY openenv.yaml .
COPY inference.py .
COPY env/         ./env/

# HF Spaces requires a non-root user with uid 1000
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

# HF Spaces MUST expose 7860
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"

CMD ["python", "app.py"]
