"""Testes unitarios da Etapa 4 (validacao agrupada sem vazamento e classificacao TF-IDF)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.classificar import (
    avaliar_cv_agrupada,
    calcular_margens_svc,
    construir_modelos_texto,
    deduplicar_rotulados,
    executar_classificacao,
)
from src.config import ARQUIVO_BRUTO
from src.limpeza import executar_limpeza


def test_deduplicar_rotulados_mantem_um_representante_por_par_exato():
    docs = [
        {"id": 1, "titulo": "A", "texto": "Mesmo corpo", "categoria": "Inflação"},
        {"id": 2, "titulo": "A", "texto": "Mesmo corpo", "categoria": "Inflação"},
        {"id": 3, "titulo": "B", "texto": "Outro corpo", "categoria": "Contas Públicas"},
    ]
    unicos = deduplicar_rotulados(docs)
    assert [d["id"] for d in unicos] == [1, 3]


def test_avaliar_cv_agrupada_mantem_grupos_na_mesma_particao():
    textos = np.array([
        "ipca inflacao precos alimentos",
        "ipca inflacao precos alimentos",  # duplicata do 0
        "igpm precos atacado inflacao",
        "ipca servicos inflacao nucleos",
        "incc precos construcao inflacao",
        "selic copom juros politica monetaria",
        "banco central selic juros copom",
        "juros futuros copom banco central",
        "ata copom selic politica monetaria",
        "focus selic juros banco central",
    ])
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    grupos = np.array(["g0", "g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"])

    prevs, parts = avaliar_cv_agrupada(
        textos=textos,
        y=y,
        grupos=grupos,
        modelo_factory=lambda: make_pipeline(TfidfVectorizer(), LinearSVC(random_state=42)),
        n_splits=4,
        semente=42,
    )
    assert len(prevs) == len(y)
    assert parts[0] == parts[1]
    assert prevs[0] == prevs[1]
    assert set(parts.tolist()) == {1, 2, 3, 4}


def test_calcular_margens_svc_retorna_diferencas_nao_negativas():
    textos = np.array([
        "ipca alimentos inflacao",
        "igpm precos inflacao",
        "selic copom juros",
        "banco central selic",
        "dolar cambio exportacoes",
        "balanca comercial exportacoes dolar",
    ])
    y = np.array([0, 0, 1, 1, 2, 2])
    clf = make_pipeline(TfidfVectorizer(), LinearSVC(random_state=42)).fit(textos, y)
    margens = calcular_margens_svc(clf, textos)
    assert margens.shape == (6,)
    assert (margens >= 0.0).all()


def test_construir_modelos_texto_inclui_dummy_e_tfidf():
    modelos = construir_modelos_texto(semente=42)
    assert "dummy_frequente" in modelos
    assert "tfidf_palavras_base" in modelos
    assert "tfidf_palavras_otimizado" in modelos
    assert "tfidf_char_svc" in modelos


def test_executar_classificacao_no_corpus_ibre_com_embeddings_sinteticos(tmp_path: Path):
    limpas = tmp_path / "noticias_limpas.json"
    checks = tmp_path / "checks.csv"
    docs = executar_limpeza(entrada=ARQUIVO_BRUTO, saida_json=limpas, saida_checks=checks)

    # Embeddings sinteticos apenas para testar o ramo do bonus sem download de modelo
    rng = np.random.default_rng(42)
    ids = np.array([d["id"] for d in docs], dtype=np.int64)
    embs = rng.normal(size=(len(docs), 16)).astype(np.float32)
    emb_path = tmp_path / "embeddings_e5.npz"
    np.savez(emb_path, ids=ids, passage_embeddings=embs, query_embeddings=embs)

    prev_path = tmp_path / "previsoes.csv"
    res_dir = tmp_path / "resultados"
    saida = executar_classificacao(
        entrada_limpa=limpas,
        embeddings_npz=emb_path,
        saida_previsoes=prev_path,
        pasta_resultados=res_dir,
        semente=42,
        n_sementes_estabilidade=3,
    )

    assert len(saida["previsoes"]) == 13
    ids_sem_tema = {d["id"] for d in docs if d["categoria"] is None}
    assert {r["id"] for r in saida["previsoes"]} == ids_sem_tema
    assert prev_path.is_file()

    with (res_dir / "validacao.csv").open(encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    assert len(val_rows) == 50

    with (res_dir / "revisao.csv").open(encoding="utf-8") as f:
        rev_rows = {int(r["id"]): r for r in csv.DictReader(f)}
    assert rev_rows[47]["curto"] == "True"
    assert rev_rows[47]["revisar"] == "True"

    modelos_avaliados = {m["modelo"] for m in saida["metricas"]}
    assert {"dummy_frequente", "tfidf_palavras_base", "tfidf_char_svc", "bonus_e5_svc"} <= modelos_avaliados
