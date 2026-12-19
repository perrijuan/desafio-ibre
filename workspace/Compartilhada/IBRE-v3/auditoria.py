from pathlib import Path
import json, csv
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from collections import Counter

def ler(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def salvar(nome,linhas):
    with open(nome+".csv","w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

novo=ler("dados/limpas.json")
antigo=ler("original/limpas.json")
raw=ler("dados/noticias_brutas.json")
assert len(set(x["id"] for x in raw))==len(raw)==len(antigo)==len(novo)
removidos=[]
for a,b,c in zip(antigo,novo,raw):
    assert all(a[k]==b[k]==c[k] for k in ["id","titulo","data","fonte","categoria"])
    assert b["texto"] and a["texto"].endswith(b["texto"])
    if a["texto"]!=b["texto"]:
        removidos.append(dict(id=a["id"],cabecalho=a["texto"][:-len(b["texto"])]))
salvar("cabecalhos",removidos)
print("Cabeçalhos",len(removidos))
resultados=[]
for versao,d in [("original",antigo),("corrigida",novo)]:
    with open(("original/" if versao=="original" else "")+"validacao.csv",encoding="utf-8-sig") as f:
        v=list(csv.DictReader(f))
    ids=np.array([x["id"] for x in d])
    t=np.array([x["titulo"] for x in d])
    y=np.array([x["categoria"] for x in d])
    X=np.array([x["titulo"]+". "+x["texto"] for x in d])
    train=np.flatnonzero(y!=None)
    test=np.flatnonzero(y==None)
    assert len(v)==len(train) and all(int(row["id"])==ids[i] and row["real"]==y[i] for i,row in zip(train,v))
    svm=np.array([row["svm"] for row in v])
    lstm=np.array([row["lstm"] for row in v])
    erro=svm!=y[train]
    flag=svm!=lstm
    print(versao,"F1",f1_score(y[train],svm,average="macro"),f1_score(y[train],lstm,average="macro"),"discordam",flag.sum(),"erros sinalizados",(flag&erro).sum(),"total",erro.sum())
    votos=[]
    for seed in range(42,72):
        pred=np.empty(len(train),dtype=object)
        for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=seed).split(train,y[train],t[train]):
            assert not set(t[train[a]])&set(t[train[b]])
            model=make_pipeline(TfidfVectorizer(),LinearSVC(random_state=42))
            model.fit(X[train[a]],y[train[a]])
            pred[b]=model.predict(X[train[b]])
            votos.append(model.predict(X[test]))
        if seed==42: assert np.array_equal(pred,svm)
        resultados.append(dict(versao=versao,semente=seed,f1=f1_score(y[train],pred,average="macro"),acuracia=np.mean(y[train]==pred)))
    model.fit(X[train],y[train])
    final=model.predict(X[test])
    with open(("original/" if versao=="original" else "")+"previsoes.csv",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(test) and all(int(r["id"])==ids[i] and r["categoria_prevista"]==p for i,p,r in zip(test,final,rows))
    print(versao,np.percentile([r["f1"] for r in resultados if r["versao"]==versao],[10,50,90]))
    if versao=="corrigida":
        saida=[]
        for i,p,col in zip(test,final,np.array(votos).T):
            ct=Counter(col)
            outros=[c for c in ct if c!=p]
            saida.append(dict(id=ids[i],titulo=t[i],prevista=p,votos=ct[p],total=len(col),alternativa=max(outros,key=ct.get,default="—")))
        salvar("estabilidade",saida)
salvar("repeticoes",resultados)
