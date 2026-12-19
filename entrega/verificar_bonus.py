"""Valida a paridade do comparativo e recalcula as métricas dos CSVs."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from math import isclose
from sklearn.metrics import accuracy_score, f1_score


def ler(p):
    with Path(p).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


arquivo = Path('bonus_validacao.csv')
assert arquivo.is_file(), 'Faltam as previsões fora do treino do bônus'
validacao = {r['id']: r for r in ler('validacao.csv')}
rotulos = {str(r['id']): r for r in json.loads(Path('dados/limpas.json').read_text(encoding='utf-8')) if r['categoria'] is not None}
preds = ler(arquivo)
assert len(preds) == len(rotulos) == len(validacao) == 50
assert {r['id'] for r in preds} == set(validacao) == set(rotulos)
assert all(r['real'] == validacao[r['id']]['real'] == rotulos[r['id']]['categoria'] and r['tfidf_palavras'] == validacao[r['id']]['svm'] for r in preds)
grupos = defaultdict(set)
for r in preds:
    grupos[rotulos[r['id']]['titulo']].add(r['fold'])
assert all(len(folds) == 1 for folds in grupos.values())
assert set(Counter(r['fold'] for r in preds)) == {'1', '2', '3', '4'}
metodos = {'tfidf_palavras', 'tfidf_caracteres', 'e5'}
metricas = ler('bonus_metricas.csv')
assert len(metricas) == len(metodos) and {r['representacao'] for r in metricas} == metodos
real = [r['real'] for r in preds]
for m in metricas:
    previsto = [r[m['representacao']] for r in preds]
    assert set(previsto) <= set(real)
    assert int(m['avaliados']) == len(preds)
    assert int(m['acertos']) == sum(a == b for a, b in zip(real, previsto))
    assert isclose(float(m['f1_macro']), f1_score(real, previsto, average='macro'), abs_tol=1e-8)
    assert isclose(float(m['acuracia']), accuracy_score(real, previsto), abs_tol=1e-8)
print('Bônus validado: 50 IDs, quatro partições comuns, baseline idêntico e métricas recalculadas.')
