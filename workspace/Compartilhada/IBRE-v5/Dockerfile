FROM python:3.14.4-slim-trixie@sha256:2ca02f32b4d9d893863367ce07ec1972819f476dd38d8612f2a9cb6a41cbb727

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/cache/huggingface \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    LANG=C.UTF-8

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu' \
    && pip install --no-cache-dir -r requirements.txt \
    && pip check

COPY pytest.ini ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY scripts/ ./scripts/
COPY dados/noticias_brutas.json ./dados/noticias_brutas.json

RUN chmod +x /app/scripts/rodar_pipeline.sh \
    && useradd --create-home --uid 1000 appuser \
    && mkdir -p /cache/huggingface /app/indice /app/resultados \
    && chown -R appuser:appuser /app /cache

USER 1000:1000

ENTRYPOINT ["bash", "/app/scripts/rodar_pipeline.sh"]
CMD ["all"]
