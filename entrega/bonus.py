"""Compara representações sem trocar o classificador nem as partições."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def exportar(arquivo, linhas):
    with Path(arquivo).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0]))
        writer.writeheader()
        writer.writerows(linhas)


def main():
    torch.set_num_threads(4)
    docs = json.loads(Path('dados/limpas.json').read_text(encoding='utf-8'))
    docs = [d for d in docs if d['categoria'] is not None]
    textos = np.array([d['titulo'] + '. ' + d['texto'] for d in docs])
    grupos = np.array([d['titulo'] for d in docs])
    classes, y = np.unique([d['categoria'] for d in docs], return_inverse=True)
    folds = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42).split(textos, y, grupos))
    e5 = SentenceTransformer('intfloat/multilingual-e5-small', revision='614241f622f53c4eeff9890bdc4f31cfecc418b3', device='cpu')
    embeddings = e5.encode(['query: ' + t for t in textos], normalize_embeddings=True, batch_size=8, show_progress_bar=False)
    metodos = ('tfidf_palavras', 'tfidf_caracteres', 'e5')
    previstos = {nome: np.full(len(y), -1, dtype=int) for nome in metodos}
    particoes = np.zeros(len(y), dtype=int)
    for fold, (treino, teste) in enumerate(folds, 1):
        assert not set(grupos[treino]) & set(grupos[teste])
        assert not particoes[teste].any()
        particoes[teste] = fold
        for nome in metodos:
            svc = LinearSVC(random_state=42)
            if nome == 'e5':
                X, modelo = embeddings, svc
            else:
                vetor = TfidfVectorizer() if nome == 'tfidf_palavras' else TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
                X, modelo = textos, make_pipeline(vetor, svc)
            previstos[nome][teste] = modelo.fit(X[treino], y[treino]).predict(X[teste])
    assert particoes.all() and all((p >= 0).all() for p in previstos.values())
    exportar('bonus_validacao.csv', [dict(id=d['id'], fold=int(particoes[i]), real=classes[y[i]], **{nome: classes[p[i]] for nome, p in previstos.items()}) for i, d in enumerate(docs)])
    metricas = [dict(representacao=nome, avaliados=len(y), acertos=int(np.sum(y == p)), f1_macro=f'{f1_score(y, p, average="macro"):.9f}', acuracia=f'{accuracy_score(y, p):.9f}') for nome, p in previstos.items()]
    exportar('bonus_metricas.csv', metricas)
    for r in metricas:
        print(f"{r['representacao']}: F1 macro {r['f1_macro']}; acertos {r['acertos']}/{r['avaliados']}")


if __name__ == '__main__':
    main()
