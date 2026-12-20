"""Testes unitarios das Etapas 2 e 3 (indexacao offline FAISS e busca online)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.buscar import MotorBusca, calcular_rrf, executar_buscas, tokenizar_lexical
from src.indexar import (
    construir_indice_faiss,
    executar_indexacao,
    normalizar_l2,
    selecionar_documentos_busca,
)


class FakeEncoder:
    """Encoder deterministico baseado em bag-of-keywords para testes offline rapidos."""

    modelo = "fake/e5-test"
    revisao = "test-rev"

    _TOPICOS = [
        ("deficit", "divida", "fiscal", "governo", "primario"),
        ("industria", "industrial", "producao", "recua", "fabricas"),
        ("dolar", "cambio", "exportacoes", "real", "reservas"),
        ("gasolina", "combustiveis", "ipca", "precos", "etanol"),
    ]

    def _vetores(self, textos: list[str]) -> np.ndarray:
        dim = 16
        mat = np.full((len(textos), dim), 0.05, dtype=np.float32)
        for i, txt in enumerate(textos):
            low = txt.lower()
            for k, palavras in enumerate(self._TOPICOS):
                for p in palavras:
                    if p in low:
                        mat[i, k] += 1.0
        return normalizar_l2(mat)

    def codificar_passagens(self, textos: list[str]) -> np.ndarray:
        return self._vetores(textos)

    def codificar_consultas(self, consultas: list[str]) -> np.ndarray:
        return self._vetores(consultas)


def _corpus_exemplo() -> list[dict]:
    return [
        {
            "id": 10,
            "titulo": "Divida publica e deficit fiscal do governo",
            "texto": "O deficit primario e a divida do governo subiram no semestre.",
            "categoria": "Contas Públicas",
            "data": "2024-06-01",
            "fonte": "FGV IBRE",
        },
        {
            "id": 20,
            "titulo": "Producao industrial recua com parada em fabricas",
            "texto": "A industria registrou queda de producao de 0,9% no mes de abril.",
            "categoria": "Atividade Econômica",
            "data": "2024-06-05",
            "fonte": "FGV IBRE",
        },
        {
            "id": 30,
            "titulo": "Dolar sobe e impacta cambio e exportacoes",
            "texto": "A valorizacao do dolar frente ao real alterou o ritmo das exportacoes.",
            "categoria": "Setor Externo e Câmbio",
            "data": "2024-07-01",
            "fonte": "FGV IBRE",
        },
        {
            "id": 40,
            "titulo": "Gasolina sobe nas bombas e pressiona IPCA",
            "texto": "Os precos da gasolina e do etanol subiram apos reajuste nas refinarias.",
            "categoria": "Inflação",
            "data": "2024-08-01",
            "fonte": "FGV IBRE",
        },
        {
            "id": 52,
            "titulo": "Gasolina sobe nas bombas e pressiona IPCA",
            "texto": "Os precos da gasolina e do etanol subiram apos reajuste nas refinarias.",
            "categoria": "Inflação",
            "data": "2024-08-01",
            "fonte": "Replicado",
        },
        {
            "id": 47,
            "titulo": "Nota curta",
            "texto": "Dolar.",
            "categoria": None,
            "data": "2024-08-02",
            "fonte": "Desconhecida",
        },
    ]


def test_normalizar_l2_gera_norma_unitaria():
    v = normalizar_l2(np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32))
    normas = np.linalg.norm(v, axis=1)
    assert np.allclose(normas, 1.0, atol=1e-6)


def test_selecionar_documentos_busca_deduplica_exatos_e_filtra_curtos():
    docs = _corpus_exemplo()
    selecionados, dups, curtos = selecionar_documentos_busca(docs, excluir_curtos=True)
    assert [d["id"] for d in selecionados] == [10, 20, 30, 40]
    assert len(dups) == 1 and dups[0]["id_duplicado"] == 52 and dups[0]["id_canonico"] == 40
    assert curtos == [47]

    # Mesmo titulo com corpo diferente NAO deve ser descartado como duplicata exata
    docs_extra = docs + [{
        "id": 99,
        "titulo": "Gasolina sobe nas bombas e pressiona IPCA",
        "texto": "Corpo editorial distinto analisando efeitos regionais nos precos.",
        "categoria": "Inflação",
        "data": "2024-08-03",
        "fonte": "Outro",
    }]
    sel2, _, _ = selecionar_documentos_busca(docs_extra, excluir_curtos=False)
    assert 99 in [d["id"] for d in sel2]
    assert 47 in [d["id"] for d in sel2]


def test_construir_indice_faiss_preserva_ids_reais_e_valida_erros():
    vetores = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    indice = construir_indice_faiss(vetores, [101, 202])
    scores, ids = indice.search(np.array([[0.0, 1.0]], dtype=np.float32), 2)
    assert ids[0].tolist() == [202, 101]
    assert pytest.approx(scores[0][0], abs=1e-5) == 1.0

    with pytest.raises(ValueError):
        construir_indice_faiss(vetores, [101])
    with pytest.raises(ValueError):
        construir_indice_faiss(vetores, [101, 101])


def test_tokenizar_lexical_remove_stopwords_em_portugues():
    tokens = tokenizar_lexical("Valorização do dólar e impacto nas exportações de 2024")
    assert "do" not in tokens
    assert "nas" not in tokens
    assert "de" not in tokens
    assert "dólar" in tokens
    assert "exportações" in tokens
    assert "2024" in tokens


def test_calcular_rrf_ignora_bm25_nao_positivo():
    sem = np.array([0.9, 0.5, 0.2])
    lex = np.array([0.0, 4.0, 0.0])
    rrf = calcular_rrf(sem, lex, k=60)
    assert pytest.approx(rrf[0], abs=1e-9) == 1.0 / 61.0
    assert pytest.approx(rrf[1], abs=1e-9) == (1.0 / 62.0) + (1.0 / 61.0)
    assert rrf[1] > rrf[0] > rrf[2]


def test_pipeline_offline_indexar_e_online_buscar(tmp_path: Path):
    entrada = tmp_path / "limpas.json"
    entrada.write_text(json.dumps(_corpus_exemplo(), ensure_ascii=False), encoding="utf-8")

    caminho_faiss = tmp_path / "noticias.faiss"
    caminho_meta = tmp_path / "metadados.json"
    caminho_emb = tmp_path / "embeddings_e5.npz"
    caminho_rank = tmp_path / "ranking.csv"

    encoder = FakeEncoder()
    meta = executar_indexacao(
        entrada_limpa=entrada,
        saida_faiss=caminho_faiss,
        saida_metadados=caminho_meta,
        saida_embeddings=caminho_emb,
        encoder=encoder,
    )
    assert meta["total_indexados"] == 4
    assert caminho_faiss.is_file() and caminho_meta.is_file() and caminho_emb.is_file()

    # Carrega o indice persistido do disco sem reindexar
    motor = MotorBusca(caminho_faiss=caminho_faiss, caminho_metadados=caminho_meta)
    q_vec = encoder.codificar_consultas(["queda da producao industrial"])[0]
    top = motor.buscar_faiss_por_vetor(q_vec, top_k=2)
    assert len(top) == 2
    assert top[0]["id"] == 20

    linhas = executar_buscas(
        consultas=["deficit fiscal do governo", "aumento da gasolina"],
        top_k=3,
        caminho_faiss=caminho_faiss,
        caminho_metadados=caminho_meta,
        saida_csv=caminho_rank,
        encoder=encoder,
    )
    assert len(linhas) == 2 * 3 * 3
    with caminho_rank.open(encoding="utf-8") as f:
        lidas = list(csv.DictReader(f))
    assert len(lidas) == 18
    top1_fiscal = [r for r in lidas if r["consulta"] == "deficit fiscal do governo" and r["metodo"] == "E5_FAISS" and r["posicao"] == "1"][0]
    assert int(top1_fiscal["id"]) == 10
