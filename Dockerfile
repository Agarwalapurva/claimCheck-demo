# Two targets from one file:
#   app   API + worker (docker-compose.yml builds this; it picks the command per service)
#   demo  the Gradio demo for Hugging Face Spaces = app + Gradio + sample bills. It is the LAST
#         stage because Spaces build the default (last) target.
# Build: docker compose build   |   docker build --target demo -t claimcheck-demo .
FROM python:3.11-slim AS app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Tesseract for scanned bills (English language data only)
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*

# Run as a normal user, not root (uid 1000: the user Hugging Face Spaces run as)
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /opt/models && chown app /opt/models
WORKDIR /app

# Dependencies first: this layer is reused when only our code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding and reranker models at build time, so containers start
# without internet access and without a wait
USER app
RUN python -c "from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5'); TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

# Our code and the public reference data. The policy clause file is private:
# it is mounted at run time (see docker-compose.yml), never copied into the image.
COPY --chown=app claimcheck/ claimcheck/
COPY --chown=app configs/ configs/
COPY --chown=app data/reference/ data/reference/

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "claimcheck.api:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------------------
FROM app AS demo
USER root
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt
USER app
COPY --chown=app demo/ demo/
ENV PORT=7860 GRADIO_ANALYTICS_ENABLED=False
EXPOSE 7860
HEALTHCHECK NONE
CMD ["python", "-m", "claimcheck.demo"]
