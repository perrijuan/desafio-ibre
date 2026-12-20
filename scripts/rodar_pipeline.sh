#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

modo="${1:-all}"
shift || true

case "$modo" in
  test)
    pytest
    ;;
  limpar)
    python -m src.limpeza
    ;;
  indexar)
    python -m src.indexar
    ;;
  buscar)
    python -m src.buscar "$@"
    ;;
  classificar)
    python -m src.classificar
    ;;
  temporal)
    python -m src.lstm_temporal
    ;;
  run)
    python -m src.pipeline tudo
    ;;
  all)
    pytest
    python -m src.pipeline tudo
    ;;
  *)
    echo "Uso: $0 [all|test|run|limpar|indexar|buscar <query>|classificar|temporal]" >&2
    exit 2
    ;;
esac
