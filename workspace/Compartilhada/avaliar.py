"""Teste exploratório com títulos. Execute com python avaliar.py no Webtop."""
import json
from pathlib import Path
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, classification_report

dados = json.loads(Path('/workspace/desafio/dados/noticias_brutas.json').read_text(encoding='utf8'))
rotulados = [a for a in dados if a['categoria']]
x = [a['titulo'] for a in rotulados]
y = [a['categoria'] for a in rotulados]
print(len(dados), len(y), Counter(y))
cv = StratifiedGroupKFold(4, shuffle=True, random_state=42)
for tipo, janela in [('word',(1,1)), ('char_wb',(3,5))]:
    modelo = make_pipeline(TfidfVectorizer(analyzer=tipo, ngram_range=janela), LinearSVC(random_state=42))
    p = cross_val_predict(modelo, x, y, cv=cv, groups=x)
    print(tipo, f1_score(y,p,average='macro'))
    print(classification_report(y,p,zero_division=0))
    for a,prev in zip(rotulados,p):
        if a['categoria'] != prev:
            print(a['id'],a['categoria'],'->',prev,a['titulo'])
