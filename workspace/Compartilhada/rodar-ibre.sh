#!/usr/bin/env bash
set -euo pipefail
cd /workspace
mkdir -p desafio/dados Compartilhada ptt5
tmp=$(mktemp -d /workspace/.ibre.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
echo "Preparando o projeto IBRE..."
base64 -d <<'PACOTE' | tar -xz -C "$tmp"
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
PACOTE
for f in busca.py filtro.py limpeza.py requirements.txt analise.R; do
  if [[ ! -e desafio/$f ]]; then cp "$tmp/$f" "desafio/$f"; fi
done
file=desafio/dados/noticias_brutas.json
if [[ ! -s $file ]]; then
  curl -fsSL --retry 3 https://raw.githubusercontent.com/MateusRestier/desafio-ciencia-de-dados-ibre/b7312ca7659fb567711a4ed9b2a65ca460a3e11b/dados/noticias_brutas.json -o "$tmp/dados.json"
  python -m json.tool "$tmp/dados.json" >/dev/null
  mv "$tmp/dados.json" "$file"
fi
py=/opt/ibre/bin/python
[[ -x $py ]] || py=$(command -v python3)
if ! "$py" - <<'PY'
from importlib.metadata import version
from pathlib import Path
from packaging.requirements import Requirement
for line in Path("desafio/requirements.txt").read_text().splitlines():
    if line.strip():
        r=Requirement(line)
        if version(r.name) not in r.specifier: raise SystemExit(1)
PY
then
  venv="$HOME/.venvs/ibre-local"
  [[ -x $venv/bin/python ]] || python3 -m venv "$venv"
  py="$venv/bin/python"
  "$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.1
  "$py" -m pip install -r desafio/requirements.txt
fi
if ! Rscript -e 'stopifnot(requireNamespace("jsonlite",quietly=TRUE))' 2>/dev/null; then
  admin=()
  if (( EUID != 0 )); then admin=(sudo); fi
  "${admin[@]}" apt-get update
  "${admin[@]}" apt-get install -y --no-install-recommends r-base-core r-cran-jsonlite
fi
url=https://huggingface.co/unicamp-dl/ptt5-small-portuguese-vocab/resolve/4b540284d8c4b7ef9cc1e211c2d6e2fe49ca2e41
while read -r hash f; do
  if echo "$hash  ptt5/$f" | sha256sum -c --status 2>/dev/null; then continue; fi
  echo "Baixando $f..."
  curl -fL --retry 3 "$url/$f" -o "$tmp/$f"
  echo "$hash  $tmp/$f" | sha256sum -c -
  mv "$tmp/$f" "ptt5/$f"
done <<'HASHES'
4a1287b9c2fd68131a4ec4be6ca8339722a38c055c6e0ae8b38f13aa2e8716fb config.json
fcb25b1d67f04fce0e710d58430b606b4ee9887144fa2da22d123c44061cc62e spiece.model
c36c7d9e2b3e24eedee3ceaba947311236ec67b57c6b3ab276be92372d0297c1 pytorch_model.bin
HASHES
echo "Executando limpeza, busca e classificação..."
cd desafio
"$py" -u busca.py "$@" | tee "$tmp/execucao.txt"
Rscript analise.R
cp -R estatisticas ../Compartilhada/
cp "$tmp/execucao.txt" validacao.csv checks.csv revisao.csv previsoes.csv dados/limpas.json ../Compartilhada/
echo "Resultados disponíveis em /workspace/Compartilhada"
