#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-caso}" in
  caso)
    python busca.py | tee benchmark.txt
    python recuperar.py
    python painel.py --sem-juiz
    ;;
  juiz)
    python juiz.py
    Rscript metricas.R | tee comparacao.txt
    python verificar.py
    python painel.py
    ;;
  estatisticas)
    Rscript analise.R | tee resumo.log
    ;;
  teste)
    python selenium_local.py
    ;;
  *) echo "Use caso, juiz, estatisticas ou teste"; exit 2 ;;
esac