#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python busca.py "$@" | tee execucao.txt
Rscript analise.R
python auditoria.py
Rscript painel.R
python filtro_mlp.py
