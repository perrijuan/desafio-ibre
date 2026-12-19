from pathlib import Path
from html import escape
import re

def inline(text):
    return re.sub(r'\[([^\]]+)\]\(((?:https://|[a-zA-Z])[a-zA-Z0-9_./:#-]*)\)',r'<a href="\2">\1</a>',escape(text))

def gerar():
    out=['''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IBRE | Respostas do case</title><style>body{margin:auto;padding:4%;max-width:950px;color:#193348;background:#f3f6f9;font:17px/1.6 system-ui}section,header{padding:28px 5%;border-radius:18px;margin-bottom:15px;background:white}header{background:#103349;color:white}header a{color:#9fe4df}h1,h2,h3{line-height:1.2;margin-top:8px}h3{color:#11625d;margin-top:30px}a{color:#086864}li{padding:5px 0}pre{padding:15px;background:#edf3f6;overflow:auto}table{width:100%;border-collapse:collapse}td{padding:9px;border-bottom:1px solid #c9dada}tr:first-child{background:#ebf5f3;font-weight:bold}small{color:#99ded1;letter-spacing:2px}nav{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:16px}@media print{section{padding:0}h2,h3{break-after:avoid}}</style><nav><a href="#p1">Limpeza</a><a href="#p2">Embeddings</a><a href="#p3">Consultas</a><a href="#p4">Classificação</a><a href="painel.html">Comparar rankings</a></nav><header><small>FGV IBRE · CIÊNCIA DE DADOS</small>''']
    k=0
    tag='header'
    bloco=None
    for ln in Path('README.md').read_text(encoding='utf-8-sig').splitlines():
        if ln.startswith('```'):
            out.append('</pre>' if bloco=='pre' else '<pre>')
            bloco=None if bloco=='pre' else 'pre'
            continue
        if bloco=='pre':
            out.append(escape(ln))
            continue
        if not ln:
            if bloco: out.append(f'</{bloco}>')
            bloco=None
            continue
        if ln.startswith('## '):
            k+=1
            out.append(f'</{tag}><section id="p{k}"><h2>'+inline(ln[3:])+'</h2>')
            tag='section'
        elif ln.startswith('### '): out.append('<h3>'+inline(ln[4:])+'</h3>')
        elif ln.startswith('# '): out.append('<h1>'+inline(ln[2:])+'</h1>')
        elif ln.startswith('- '):
            if not bloco: bloco='ul';out.append('<ul>')
            out.append('<li>'+inline(ln[2:])+'</li>')
        elif ln.startswith('|'):
            if '---' in ln: continue
            if not bloco: bloco='table';out.append('<table>')
            out.append('<tr>'+''.join('<td>'+inline(x.strip())+'</td>' for x in ln.strip('|').split('|'))+'</tr>')
        else:out.append('<p>'+inline(ln)+'</p>')
    out.append('</section></html>')
    Path('respostas.html').write_text('\n'.join(out),encoding='utf8')

if __name__=='__main__': gerar()