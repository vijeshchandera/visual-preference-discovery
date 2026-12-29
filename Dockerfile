# The API with the catalogue baked in: the embeddings are computed beforehand, so this image needs no ML runtime.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY engine engine
COPY api api
COPY data/catalog.json data/emb_clip.npy data/emb_dino.npy data/words.json data/map_xy.npy data/
COPY data/thumbs data/thumbs
ENV PORT=8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
