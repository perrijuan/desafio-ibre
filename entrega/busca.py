from pathlib import Path
import os
import sys
from sentence_transformers.sentence_transformer.modules import Pooling
import torch
from torch import nn
import sentencepiece as sp
from transformers import T5Model
from sentence_transformers import util
from huggingface_hub import snapshot_download
from limpeza import preparar, ROOT

torch.set_num_threads(4)
queries = ["déficit fiscal e endividamento do governo","queda da atividade industrial",
           "valorização do dólar e impacto nas exportações","aumento do preço da gasolina"]

@torch.inference_mode()
def representar(textos):
    pasta = ROOT.parent/"ptt5"
    if not pasta.exists() and Path('/workspace/ptt5').exists():
        pasta=Path('/workspace/ptt5')
    if not (pasta/"pytorch_model.bin").exists():
        pasta = Path(os.environ.get('IBRE_PTT5_DIR', str(ROOT / 'modelo')))
        snapshot_download("unicamp-dl/ptt5-small-portuguese-vocab",
            revision="4b540284d8c4b7ef9cc1e211c2d6e2fe49ca2e41",local_dir=pasta,
            allow_patterns=["config.json","spiece.model","pytorch_model.bin"])
    tok = sp.SentencePieceProcessor(model_file=str(pasta/"spiece.model"))
    model = T5Model.from_pretrained(str(pasta)).eval()
    pool = Pooling(512, pooling_mode='mean')
    enc, dec, seq = [], [], []
    for i in range(0,len(textos),8):
        ids = [torch.tensor(tok.encode(t)[:511]+[1]) for t in textos[i:i+8]]
        x = nn.utils.rnn.pad_sequence(ids,batch_first=True)
        mask = x.ne(0)
        out = model(input_ids=x,attention_mask=mask,decoder_input_ids=torch.zeros_like(x[:,:1]))
        h = out.encoder_last_hidden_state
        seq.extend([v[:len(t)].clone() for v,t in zip(h,ids)])
        enc.append(pool({'token_embeddings': h, 'attention_mask': mask.long()})['sentence_embedding'])
        dec.append(out.last_hidden_state[:,0])
    return torch.cat(enc), torch.cat(dec), seq

if __name__ == "__main__":
    queries.extend(sys.argv[1:])
    df = preparar()
    textos = [r["titulo"]+". "+r["texto"] for r in df.to_dicts()]
    n = len(textos)
    enc,dec,seq = representar(textos+queries)
    for nome,vet in [("encoder",enc),("decoder",dec)]:
        for q,s in zip(queries,util.cos_sim(vet[n:],vet[:n])):
            print(nome,q,[(df["id"][j],df["titulo"][j],round(s[j].item(),4)) for j in s.topk(3).indices.tolist()])
    from sklearn.feature_extraction.text import TfidfVectorizer
    tf = TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5)).fit(textos)
    lexical = (tf.transform(queries) @ tf.transform(textos).T).toarray()
    for q,s in zip(queries,util.cos_sim(enc[n:],enc[:n])+torch.tensor(lexical)):
        print("híbrida",q,[(df["id"][j],df["titulo"][j],round(s[j].item()/2,4)) for j in s.topk(3).indices.tolist()])
        vistos = set()
        distintos = []
        for j in s.argsort(descending=True).tolist():
            titulo = df["titulo"][j]
            if titulo in vistos:
                continue
            vistos.add(titulo)
            distintos.append((df["id"][j],titulo,round(s[j].item()/2,4)))
            if len(distintos)==3:
                break
        print("distintos",q,distintos)
    from filtro import avaliar
    avaliar(df,textos,seq[:n])





