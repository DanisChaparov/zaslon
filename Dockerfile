FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /app

# CPU-only torch keeps the image ~1 GB smaller than the CUDA build
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0

COPY pyproject.toml README.md ./
COPY zaslon ./zaslon
RUN pip install .

# weights are fetched from the GitHub release on the first start and kept in the mounted ./models
ENV ZASLON_VARIANT=lite
EXPOSE 8787
CMD ["sh", "-c", "export ZASLON_MODEL=/app/models/zaslon-$ZASLON_VARIANT; [ -f $ZASLON_MODEL/config.json ] || zaslon download --variant $ZASLON_VARIANT --dest $ZASLON_MODEL || exit 1; exec zaslon serve --port 8787"]
