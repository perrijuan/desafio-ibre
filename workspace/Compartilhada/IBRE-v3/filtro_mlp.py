"""Prioriza revisão de temas, sem modificar as previsões do SVM."""
from pathlib import Path
import csv, json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

def salvar(nome, rows):
    with (ROOT/nome).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def rodar():
    d=json.loads((ROOT/'dados/limpas.json').read_text(encoding='utf8'))
    ids=np.array([x['id'] for x in d])
    tit=np.array([x['titulo'] for x in d])
    textos=np.array([x['titulo']+'. '+x['texto'] for x in d])
    curtos=np.array([len(x['texto'])<30 for x in d])
    y=np.array([x['categoria'] or '' for x in d])
    train=np.flatnonzero(y!='')
    test=np.flatnonzero(y=='')
    assert len(set(ids))==len(ids) and len(train)==50 and len(test)==13

    def classificar(a,b):
        assert not set(tit[a]) & set(tit[b])
        tf=TfidfVectorizer()
        A=tf.fit_transform(textos[a])
        B=tf.transform(textos[b])
        svm=LinearSVC(random_state=42).fit(A,y[a])
        mlp=MLPClassifier(hidden_layer_sizes=(16,),activation='relu',solver='lbfgs',
                          alpha=.1,max_iter=500,random_state=42).fit(A,y[a])
        assert np.array_equal(mlp.classes_,svm.classes_)
        scores=svm.decision_function(B)
        prob=mlp.predict_proba(B)
        pos=scores.argmax(1)
        margem=np.sort(scores,axis=1)
        return [dict(id=int(ids[i]),titulo=tit[i],svm=svm.classes_[pos[j]],
                     mlp=mlp.classes_[prob[j].argmax()],curto=bool(curtos[i]),
                     apoio_mlp=float(prob[j,pos[j]]),margem=float(margem[j,-1]-margem[j,-2]))
                for j,i in enumerate(b)]

    def ordenar(rows,chave):
        return sorted(rows,key=lambda r:(not r['curto'],r[chave],r['id']))

    metricas=[]
    for seed in range(42,72):
        rows=[]
        folds=StratifiedGroupKFold(4,shuffle=True,random_state=seed)
        for a,b in folds.split(train,y[train],tit[train]):
            parcial=classificar(train[a],train[b])
            for r,i in zip(parcial,train[b]):
                r.update(real=y[i],erro=int(y[i]!=r['svm']))
            rows.extend(parcial)
        assert len(set(r['id'] for r in rows))==len(train)
        linha=dict(semente=seed,erros=sum(r['erro'] for r in rows))
        for k in ['svm','mlp']:
            linha[k]=f1_score([r['real'] for r in rows],[r[k] for r in rows],average='macro')
        for k in ['apoio_mlp','margem']:
            linha[k]=sum(r['erro'] for r in ordenar(rows,k)[:10])
        metricas.append(linha)
        if seed==42:
            with (ROOT/'validacao.csv').open(encoding='utf-8-sig') as f:
                ref={int(r['id']):r['svm'] for r in csv.DictReader(f)}
            assert all(r['svm']==ref[r['id']] for r in rows)
            salvar('validacao_mlp.csv',ordenar(rows,'apoio_mlp'))
    salvar('comparacao_mlp.csv',metricas)
    fila=ordenar(classificar(train,test),'apoio_mlp')
    with (ROOT/'previsoes.csv').open(encoding='utf-8-sig') as f:
        ref={int(r['id']):r['categoria_prevista'] for r in csv.DictReader(f)}
    assert all(ref[r['id']]==r['svm'] for r in fila)
    for j,r in enumerate(fila):
        r.update(prioridade=j+1,revisar=j<3 or r['curto'])
    salvar('fila_mlp.csv',fila)
    print(metricas[0])
    for k in metricas[0]:
        print(k,np.mean([r[k] for r in metricas]))
    print('Revisar', [r['id'] for r in fila if r['revisar']])

if __name__=='__main__':
    with threadpool_limits(limits=1):
        rodar()
