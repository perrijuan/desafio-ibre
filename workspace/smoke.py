"""Teste de integração do ambiente; não avalia o pipeline do desafio."""
import argparse
import json
from pathlib import Path
from collections import Counter

import torch
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--embeddings', action='store_true', help='Baixa e testa o modelo público fixado')
args = parser.parse_args()
rows = json.loads((Path(__file__).parent / 'desafio' / 'dados' / 'noticias_brutas.json').read_text(encoding='utf-8'))
assert len(rows) == len({row['id'] for row in rows}) == 63
counts = Counter(row['categoria'] for row in rows)
assert counts[None] == 13 and len(counts) == 7
rotulados = [row for row in rows if row['categoria'] is not None]
sem_categoria = [row for row in rows if row['categoria'] is None]
clf = make_pipeline(TfidfVectorizer(), DummyClassifier(strategy='most_frequent'))
clf.fit([row['titulo'] for row in rotulados], [row['categoria'] for row in rotulados])
assert len(clf.predict([row['titulo'] for row in sem_categoria])) == 13
assert torch.version.cuda is None, 'Esperado build CPU, sem CUDA'
print('OK: 63 registros, 13 sem rótulo, TF-IDF, classificador e PyTorch CPU.')

if args.embeddings:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
        revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42',
        device='cpu',
    )
    vectors = model.encode([rows[0]['titulo'], 'déficit fiscal e dívida pública'], normalize_embeddings=True)
    assert vectors.shape == (2, 384)
    print('OK: embeddings normalizados com 384 dimensões.')
