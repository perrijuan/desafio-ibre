from pathlib import Path
import csv,json,html,sys
def ler(nome):
    with open(nome,encoding="utf8") as f:return list(csv.DictReader(f))
def esc(s):return html.escape(str(s))
rows=ler("ranking.csv")
notas={(x["consulta"],x["id"],x["shots"]):x for x in ler("juiz.csv")} if "--sem-juiz" not in sys.argv and Path("juiz.csv").exists() else {}
metricas=ler("metricas_busca.csv") if notas else []
qs=list(dict.fromkeys(r["consulta"] for r in rows))
obs=["O resultado 60 trata da dívida e o 40 do déficit. O 54 relata superávit de governos regionais, um contraste fiscal.",
"O 48 mostra queda efetiva de produção. Os outros dois medem emprego e importação de bens de capital.",
"O primeiro resultado trata das reservas. Os dois seguintes descrevem câmbio. Nenhum demonstra o efeito sobre as exportações.",
"O 9 responde à consulta. O 14 trata da Selic e o 22 do dólar. A relevância cai depois da primeira posição."]
doc="""<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>IBRE | Busca e avaliação</title>
<style>*{box-sizing:border-box}body{margin:auto;max-width:1080px;padding:3%;background:#eff4f7;color:#162e42;font:16px/1.55 system-ui}header,article,section{background:white;border-radius:16px;padding:24px;margin-bottom:14px}header{background:#123448;color:white}h1,h2,h3,p{margin:6px 0 12px}small{color:#097065;font-weight:700}header small{color:#92ddcb;letter-spacing:2px}select{font:inherit;border:1px solid #98baba;border-radius:8px;background:white;padding:10px;max-width:100%;margin:5px}article{border-left:5px solid #138170}.grade{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}.grade div{padding:12px;background:#eef6f4;border-radius:8px}table{width:100%;text-align:left;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #dce3e7}section{overflow:auto}footer{font-size:14px}a{color:#097065}</style>
<header><small>IBRE   /   BUSCA DE NOTÍCIAS</small><h1>Quais notícias respondem à consulta?</h1>63 notícias fictícias · 61 títulos distintos · 4 métodos</header>"""
if metricas:
    doc+='<section><h2>Avaliação automática</h2><p>Notas do Qwen2.5 3B. A partir de 2 pontos, o documento conta como relevante. As métricas usam somente os candidatos avaliados.</p><table><tr><th>Método</th><th>Exemplos</th><th>P@3</th><th>MRR@3</th><th>nDCG@3</th></tr>'
    for m in metricas:
        doc+='<tr>'+''.join('<td>'+esc(m[k] if k in ['metodo','shots'] else ('%.3f'%float(m[k]) if m[k]!='NA' else '—'))+'</td>' for k in ['metodo','shots','P3','MRR3','NDCG3'])+'</tr>'
    doc+='</table></section>'
doc+='<section><label>Consulta<select id="q">'+''.join(f'<option value="{i}">{esc(q)}</option>' for i,q in enumerate(qs))+'</select></label><label>Método<select id="m">'+''.join(f'<option>{m}</option>' for m in ["Final","BM25","E5","RRF"])+'</select></label><p>Final = BM25 e E5 combinados por RRF, seguidos do reordenador mMARCO. Compare os escores apenas dentro do mesmo método e consulta.</p></section>'
for i,q in enumerate(qs):
    for m in ['Final','BM25','E5','RRF']:
        doc+=f'<div class="grupo" id="g{i}{m}" hidden>'
        if m=='Final' and i<len(obs): doc+='<section><b>Leitura do ranking final</b><p>'+obs[i]+'</p></section>'
        for r in rows:
            if (q,m)!=(r['consulta'],r['metodo']):continue
            doc+=f"""<article data-id="{r['id']}"><small>#{r['posicao']} · ID {r['id']} · Escore {r['score']}</small><h3>{esc(r['titulo'])}</h3><div class="grade">"""
            for n in ['3','5']:
                if notas:
                    x=notas[q,r['id'],n]
                    doc+=f"""<div><b>{n} exemplos · {x['nota']}/3</b><br>{esc(x['motivo'])}</div>"""
            doc+='</div></article>'
        doc+='</div>'
legenda = '0 sem relação · 1 tangencial · 2 parcial · 3 direta. As notas podem conter erros. ' if notas else ''
doc+=f'<footer>{legenda}<a href="respostas.html">Respostas do case</a></footer>'
doc+='''
<script>const q=document.querySelector('#q'),m=document.querySelector('#m');function show(){document.querySelectorAll('.grupo').forEach(g=>g.hidden=g.id!=='g'+q.value+m.value)}q.onchange=m.onchange=show;show()</script></html>'''
Path('painel.html').write_text(doc,encoding='utf8')
