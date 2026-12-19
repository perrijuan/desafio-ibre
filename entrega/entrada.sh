#!/usr/bin/env bash
set -euo pipefail
modo=${1:-run}
case "$modo" in run|demo) ;; *) echo 'Uso: run ou demo' >&2; exit 2;; esac
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/dados"
cp /app/*.py /app/rodar.sh /app/analise.R "$work/"
cp /app/dados/noticias_brutas.json "$work/dados/"
cd "$work"
export IBRE_PTT5_DIR="$HF_HOME/ptt5"
bash rodar.sh caso
bash rodar.sh estatisticas
bash rodar.sh bonus
bash rodar.sh teste
python verificar_entrega.py . /app/dados/noticias_brutas.json
mkdir -p /out/dados /out/estatisticas
cp dados/*.json /out/dados/
cp checks.csv previsoes.csv ranking.csv revisao.csv validacao.csv bonus_metricas.csv bonus_validacao.csv painel.html respostas.html benchmark.txt resumo.log /out/
cp /app/docs/diagrama.html /out/
cp estatisticas/* /out/estatisticas/
if [[ "$modo" == demo ]]; then
  cd /out
  rm -rf -- "$work"
  exec python -m http.server 8080 --bind 0.0.0.0 --directory /out
fi
