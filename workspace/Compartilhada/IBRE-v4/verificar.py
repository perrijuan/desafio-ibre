"""Verificação independente das métricas publicadas pelo R, só com a biblioteca padrão."""
import csv,json,math,statistics
from pathlib import Path
from collections import defaultdict

def ler(p):
    with open(p,encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def auditar():
    docs=json.loads(Path("dados/limpas.json").read_text(encoding="utf8"))
    prec=ler("previsoes.csv")
    assert len(docs)==len({r["id"] for r in docs})==63
    assert {r["id"] for r in docs if r["categoria"] is None}=={int(r["id"]) for r in prec}
    assert len(prec)==13
    val=ler("validacao.csv")
    assert {r["id"] for r in docs if r["categoria"] is not None}=={int(r["id"]) for r in val}
    assert len(val)==50
    rank=defaultdict(list)
    for r in ler("ranking.csv"):
        rank[r["metodo"],r["consulta"]].append(r)
    for rows in rank.values():
        assert len(set(r["id"] for r in rows))==3
        assert [int(r["posicao"]) for r in rows]==[1,2,3]
        assert all(float(a["score"])>=float(b["score"]) for a,b in zip(rows,rows[1:]))
    pares={(q,r["id"]) for (_,q),rows in rank.items() for r in rows}
    notas=ler("juiz.csv")
    g={(r["consulta"],r["id"],r["shots"]):int(r["nota"]) for r in notas}
    assert len(notas)==len(g)==2*len(pares)
    assert all(0<=v<=3 for v in g.values())
    assert all(r["motivo"].strip() for r in notas)
    def dcg(L):
        return sum((2**x-1)/math.log2(i+2) for i,x in enumerate(L[:3]))
    tab=ler("metricas_busca.csv")
    assert len(tab)==8
    for row in tab:
        n=row["shots"]
        ps,rr,ng=[],[],[]
        for (m,q),rows in rank.items():
            if row["metodo"]!=m:continue
            z=[g[q,r["id"],n] for r in rows]
            ideal=dcg(sorted([g[a,b,n] for a,b in pares if a==q], reverse=True))
            ps.append(sum(s>=2 for s in z)/3)
            rr.append(next((1/i for i,x in enumerate(z,1) if x>=2),0))
            if ideal:ng.append(dcg(z)/ideal)
        for k,vals in zip(["P3","MRR3","NDCG3"],[ps,rr,ng]):
            if vals:assert abs(float(row[k])-statistics.mean(vals))<1e-8,(k,row)
    print(len(pares),"pares",len(notas),"julgamentos. Previsões, posições e métricas conferidas.")
if __name__=='__main__':auditar()