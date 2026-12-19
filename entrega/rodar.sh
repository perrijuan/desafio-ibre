#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-caso}" in
  caso)
    python busca.py | tee benchmark.txt
    python recuperar.py
    python painel.py --sem-juiz
    python gerar_respostas.py
    ;;
  estatisticas)
    Rscript analise.R | tee resumo.log
    ;;
  bonus)
    python bonus.py
    python verificar_bonus.py
    ;;
  teste)
    python selenium_local.py
    ;;
  *) echo "Use caso, estatisticas, bonus ou teste"; exit 2 ;;
esac