"""Gera um resumo da execução usando somente os artefatos desta rodada."""
import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path

from sklearn.metrics import f1_score


def rows(name):
    with open(name, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


dados = json.loads(Path('dados/limpas.json').read_text(encoding='utf-8'))
validacao = rows('validacao.csv')
previsoes = rows('previsoes.csv')
noticias = {str(r['id']): r for r in dados}
assert {r['id'] for r in previsoes} == {i for i, r in noticias.items() if r['categoria'] is None}
assert {r['id'] for r in validacao} == {i for i, r in noticias.items() if r['categoria'] is not None}
consultas = defaultdict(list)
for r in rows('ranking.csv'):
    if r['metodo'] == 'Final':
        assert r['titulo'] == noticias[r['id']]['titulo']
        consultas[r['consulta']].append(r)
assert len(consultas) == 4
for ranking in consultas.values():
    assert [int(r['posicao']) for r in ranking] == [1, 2, 3]

resultados = []
for q, ranking in consultas.items():
    resultados.append(f'<h3>{escape(q)}</h3><ol>')
    resultados.extend(f"<li>ID {escape(r['id'])} · {escape(r['titulo'])} · escore {escape(r['score'])}</li>" for r in ranking)
    resultados.append('</ol>')
real = [r['real'] for r in validacao]
metricas = []
for modelo, coluna in [('TF-IDF + LinearSVC', 'svm'), ('PTT5 + LSTM', 'lstm')]:
    estimado = [r[coluna] for r in validacao]
    acertos = sum(a == b for a, b in zip(real, estimado))
    metricas.append(f'<li>{modelo}: F1 macro {f1_score(real, estimado, average="macro"):.2%}; {acertos}/{len(real)} acertos.</li>')
html = f'''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>IBRE | Resultados</title>
<style>body{{max-width:900px;margin:2rem auto;padding:0 1.2rem;color:#162e42;background:#eff4f7;font:16px/1.55 system-ui}}section{{margin:1rem 0;padding:1.2rem 1.5rem;background:white;border-radius:.75rem}}a{{color:#087465}}</style>
<h1>FGV IBRE · Resultados do desafio</h1><p><a href="painel.html">Comparar métodos de busca</a> · <a href="diagrama.html">Diagrama, bônus e referências</a></p>
<section id="p1"><h2>1. Limpeza</h2><p>{len(dados)} notícias do arquivo oficial; {len(real)} rotuladas e {len(previsoes)} sem tema. O acervo fornecido pelo desafio é fictício; nenhum registro adicional foi criado.</p><a href="dados/limpas.json">Dados limpos</a></section>
<section id="p2"><h2>2. Embeddings</h2><p>A busca usa E5 para recuperar candidatos semânticos. BM25 complementa a recuperação lexical, RRF combina as listas e mMARCO reordena os 15 melhores candidatos. PTT5 integra o experimento comparativo e alimenta o classificador auxiliar.</p></section>
<section id="p3"><h2>3. Consultas</h2>{''.join(resultados)}<a href="ranking.csv">Ranking completo</a></section>
<section id="p4"><h2>4. Classificação</h2><p>A validação usa quatro partições estratificadas, com títulos repetidos no mesmo grupo.</p><ul>{''.join(metricas)}</ul><a href="previsoes.csv">Previsões das notícias sem tema</a></section></html>'''
Path('respostas.html').write_text(html, encoding='utf-8')
