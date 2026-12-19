FROM lscr.io/linuxserver/webtop:ubuntu-lxqt@sha256:2d78c60f5a3dc5629c5c0c08ad09493747c09d75cfa816e17317c2ee414229dd

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl git python3-venv r-base-core r-cran-jsonlite \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/ibre

COPY requirements.txt /opt/ibre/requirements.txt
RUN /opt/ibre/bin/python -m pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu' \
 && /opt/ibre/bin/python -m pip install --no-cache-dir -r /opt/ibre/requirements.txt \
 && /opt/ibre/bin/python -m pip check
ENV PATH="/opt/ibre/bin:${PATH}"
