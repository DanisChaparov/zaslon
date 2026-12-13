FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /app

# CPU-only torch keeps the image ~1 GB smaller than the CUDA build
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0

COPY pyproject.toml README.md ./
COPY zaslon ./zaslon
RUN pip install .

# weights: mount ./models or let the container fetch the release asset
ENV ZASLON_MODEL=/app/models/zaslon-guard
COPY models ./models
EXPOSE 8787
CMD ["zaslon", "serve", "--port", "8787"]
