FROM python:3.14.4-slim-trixie@sha256:2ca02f32b4d9d893863367ce07ec1972819f476dd38d8612f2a9cb6a41cbb727
ARG CHROME_VERSION=159.0.8154.112
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface HF_HUB_DISABLE_PROGRESS_BARS=1     BROWSER_DIR=/opt/ibre-browser LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends     ca-certificates curl unzip fonts-liberation r-base-core r-cran-jsonlite     libasound2t64 libatk1.0-0t64 libatk-bridge2.0-0t64 libatspi2.0-0t64     libcairo2 libdbus-1-3 libdrm2 libgbm1 libglib2.0-0t64 libnspr4 libnss3     libpango-1.0-0 libx11-6 libxcb1 libxcomposite1 libxdamage1 libxext6     libxfixes3 libxkbcommon0 libxrandr2 && rm -rf /var/lib/apt/lists/*
RUN set -eux; mkdir -p "$BROWSER_DIR";     for name in chrome-headless-shell chromedriver; do       curl -fsSL --retry 3 "https://storage.googleapis.com/chrome-for-testing-public/${CHROME_VERSION}/linux64/${name}-linux64.zip" -o /tmp/browser.zip;       unzip -q /tmp/browser.zip -d "$BROWSER_DIR"; rm /tmp/browser.zip;     done;     "$BROWSER_DIR/chromedriver-linux64/chromedriver" --version;     "$BROWSER_DIR/chrome-headless-shell-linux64/chrome-headless-shell" --version
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu'     && pip install --no-cache-dir -r requirements.txt && pip check
COPY *.py *.R *.sh ./
COPY dados/noticias_brutas.json dados/noticias_brutas.json
COPY docs/diagrama.html docs/diagrama.html
RUN useradd --create-home --uid 1000 ibre && mkdir /out /cache && chown ibre:ibre /out /cache
USER 1000:1000
EXPOSE 8080
ENTRYPOINT ["bash", "/app/entrada.sh"]
CMD ["run"]
