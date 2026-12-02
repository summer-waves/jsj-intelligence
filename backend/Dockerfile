# JSJ Intelligence API in a container.
# Build context is the PROJECT ROOT (see docker-compose.yml and cloudbuild.backend.yaml), because the public demo
# library lives in demo/. The private library (data/) is never copied in: this image only ever contains public NIH pages.
FROM python:3.11-slim

WORKDIR /srv

# CPU-only PyTorch first: much smaller than the default build (no GPU libraries).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install the other libraries before copying the code, so Docker can reuse this layer when only code changes.
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/app backend/app
COPY demo demo

# The embedding model is stored inside the image, and the demo library's embeddings are built now instead of at
# every start. This makes a cold start in the cloud much faster. (docker compose mounts a cache volume at /models;
# Docker copies the image's files into the empty volume the first time.)
ENV HF_HOME=/models
ENV PYTHONUNBUFFERED=1
ENV JSJ_LIBRARY_MODE=demo
WORKDIR /srv/backend
RUN python -c "from app.config import Settings; from app.rag.retrieval import load_chunks, build_retriever; s = Settings.from_env(); build_retriever(load_chunks(s.chunks_path), s); print('library ready')"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
