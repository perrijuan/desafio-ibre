import re,sys,csv,json
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer,CrossEncoder
from busca import queries,preparar

def local(nome,repo,rev):
    p=Path('/workspace/modelos')/nome
    return (str(p),{}) if (p/'tokenizer.json').exists() else (repo,dict(revision=rev))

def tok(t):
    return re.findall(r'\w{3,}',t.lower())

def main(qs):
    docs=list({d['titulo']:d for d in reversed(preparar().to_dicts())}.values())[::-1]
    txt=[d['titulo']+'. '+d['texto'] for d in docs]
    bm=BM25Okapi(list(map(tok,txt)))
    p,kw=local('e5','intfloat/multilingual-e5-small','614241f622f53c4eeff9890bdc4f31cfecc418b3')
    enc=SentenceTransformer(p,device='cpu',**kw)
    v=enc.encode(['passage: '+s for s in txt],normalize_embeddings=True,batch_size=8)
    u=enc.encode(['query: '+q for q in qs],normalize_embeddings=True)
    del enc
    p,kw=local('rerank','cross-encoder/mmarco-mMiniLMv2-L12-H384-v1','1427fd652930e4ba29e8149678df786c240d8825')
    ce=CrossEncoder(p,device='cpu',**kw)
    out=[]
    for q,z in zip(qs,u):
        lex=bm.get_scores(tok(q))
        sem=v@z
        def rr(x):
            return np.array([1/(61+np.sum(x>s)) for s in x])
        fusao=rr(sem)+np.where(lex>0,rr(lex),0)
        idx=np.argsort(-fusao)[:15]
        rerank=np.full(len(txt),-np.inf)
        rerank[idx]=np.asarray(ce.predict([(q,txt[i]) for i in idx],batch_size=5)).reshape(-1)
        for nome,s in [('BM25',lex),('E5',sem),('RRF',fusao),('Final',rerank)]:
            for rank,j in enumerate(np.argsort(-s)[:3],1):
                out.append(dict(consulta=q,metodo=nome,posicao=rank,id=docs[j]['id'],titulo=docs[j]['titulo'],score=round(float(s[j]),6)))
                if nome=='Final': print(q,rank,docs[j]['id'],s[j])
    with open('ranking.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

if __name__=='__main__':
    main(list(dict.fromkeys(queries+sys.argv[1:])))
