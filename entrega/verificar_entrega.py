import csv
import json
import sys
from collections import Counter
from pathlib import Path

base = Path(sys.argv[1])
origem = Path(sys.argv[2])
for nome in ('dados/noticias_brutas.json', 'dados/limpas.json', 'previsoes.csv', 'ranking.csv', 'validacao.csv', 'painel.html', 'respostas.html', 'estatisticas/resumo.txt'):
    assert (base / nome).is_file(), f'Entrega incompleta: {nome}'
assert (base / 'dados/noticias_brutas.json').read_bytes() == origem.read_bytes(), 'A entrada diverge da referência'

def json_file(nome):
    return json.loads((base / nome).read_text(encoding='utf-8'))

def csv_file(nome):
    with (base / nome).open(encoding='utf-8', newline='') as arquivo:
        return list(csv.DictReader(arquivo))

raw, clean = (json_file(f'dados/{nome}.json') for nome in ('noticias_brutas', 'limpas'))
ids = {r['id'] for r in raw}
assert len(raw) == len(clean) == len(ids) == 63
assert ids == {r['id'] for r in clean}
sem_tema = {r['id'] for r in raw if r['categoria'] is None}
p = csv_file('previsoes.csv')
v = csv_file('validacao.csv')
assert len(p) == 13 and {int(r['id']) for r in p} == sem_tema
assert len(v) == 50 and {int(r['id']) for r in v} == ids - sem_tema
ranking = csv_file('ranking.csv')
grupos = Counter((r['consulta'], r['metodo']) for r in ranking)
assert len(ranking) == 48 and len(grupos) == 16 and set(grupos.values()) == {3}
assert all(int(r['id']) in ids for r in ranking)
assert not (base / 'juiz.csv').exists()
assert all('qwen' not in (base / f).read_text().lower() for f in ('painel.html', 'respostas.html'))
print(f'Entrega validada: {len(ids)} notícias; {len(p)} previsões; {len(ranking)} posições no ranking; nenhuma nota de LLM.')
