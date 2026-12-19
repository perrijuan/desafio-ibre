import torch
from torch import nn
import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
from limpeza import ROOT

class Filtro(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.lstm = nn.LSTM(512,24,batch_first=True)
        self.dense = nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Dropout(.25),nn.Linear(16,k))

    def forward(self,x,lengths):
        h,_ = self.lstm(x)
        return self.dense(h[torch.arange(len(x)),lengths-1])

def avaliar(df,textos,seq):
    labels,y = np.unique(df["categoria"].drop_nulls().to_list(),return_inverse=True)
    train = np.flatnonzero(df["categoria"].is_not_null().to_numpy())
    test = np.flatnonzero(df["categoria"].is_null().to_numpy())
    x = nn.utils.rnn.pad_sequence(seq,batch_first=True)
    lengths = torch.tensor(list(map(len,seq)))
    textos = np.array(textos)
    def fit(a,b):
        torch.manual_seed(42)
        clf = make_pipeline(TfidfVectorizer(),LinearSVC(random_state=42))
        clf.fit(textos[train[a]],y[a])
        net = Filtro(len(labels))
        opt = torch.optim.AdamW(net.parameters(),lr=.006)
        for _ in range(30):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(x[train[a]],lengths[train[a]]),torch.tensor(y[a],dtype=torch.long))
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            return clf.predict(textos[b]),net(x[b],lengths[b]).argmax(1).numpy()
    pred = np.zeros((2,len(y)),dtype=int)
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=42).split(train,y,df["titulo"].to_numpy()[train]):
        pred[:,b] = fit(a,train[b])
    for nome,p in zip(["TF-IDF","LSTM"],pred):
        print(nome,"F1 macro",f1_score(y,p,average="macro"))
    pl.DataFrame({"id":df["id"].to_numpy()[train], "real":labels[y],
                  "svm":labels[pred[0]], "lstm":labels[pred[1]]}).write_csv(ROOT/"validacao.csv")
    p,q = fit(np.arange(len(train)),test)
    res = df.filter(pl.col("categoria").is_null()).select("id","curto").with_columns(
        categoria_prevista=pl.Series(labels[p]),auxiliar=pl.Series(labels[q]))
    res.with_columns(revisar=pl.col("curto") | (pl.col("categoria_prevista")!=pl.col("auxiliar"))).write_csv(ROOT/"revisao.csv")
    res.select("id","categoria_prevista").write_csv(ROOT/"previsoes.csv")


