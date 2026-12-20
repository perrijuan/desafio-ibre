"""Etapa 3 (pipeline online): busca semantica sobre indice FAISS persistido + comparativo lexical BM25 e RRF."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import (
    CONSULTAS_PADRAO,
    INDICE_FAISS,
    METADADOS_INDICE,
    RESULTADOS_DIR,
    STOPWORDS_PT,
)
from src.indexar import (
    EncoderE5,
    EncoderProtocol,
    construir_texto_documento,
    normalizar_l2,
)

_RE_TOKEN = re.compile(r"[a-zà-öø-ÿ0-9]{2,}")


def tokenizar_lexical(texto: str) -> list[str]:
    """Tokeniza texto para BM25 removendo stopwords em portugues."""
    tokens = _RE_TOKEN.findall(texto.lower())
    return [t for t in tokens if t not in STOPWORDS_PT]


def calcular_rrf(
    scores_semantico: np.ndarray,
    scores_lexical: np.ndarray,
    k: int = 60,
) -> np.ndarray:
    """Combina dois rankings via Reciprocal Rank Fusion (Cormack et al., 2009).

    Itens com escore lexical <= 0 nao recebem contribuicao do BM25.
    """
    def _rr(scores: np.ndarray) -> np.ndarray:
        return np.array([1.0 / (k + 1 + int(np.sum(scores > s))) for s in scores], dtype=np.float64)

    rr_sem = _rr(scores_semantico)
    rr_lex = np.where(scores_lexical > 0.0, _rr(scores_lexical), 0.0)
    return rr_sem + rr_lex


class MotorBusca:
    """Carrega indice FAISS e metadados prontos do disco para inferencia online."""

    def __init__(
        self,
        caminho_faiss: Path = INDICE_FAISS,
        caminho_metadados: Path = METADADOS_INDICE,
    ) -> None:
        if not caminho_faiss.is_file() or not caminho_metadados.is_file():
            raise FileNotFoundError(
                "Indice FAISS ou metadados nao encontrados. Execute 'python -m src.indexar' primeiro."
            )
        self.indice: faiss.Index = faiss.read_index(str(caminho_faiss))
        self.metadados: dict[str, Any] = json.loads(caminho_metadados.read_text(encoding="utf-8"))
        self.documentos: list[dict[str, Any]] = self.metadados["documentos"]
        self.doc_por_id: dict[int, dict[str, Any]] = {int(d["id"]): d for d in self.documentos}
        self.ids_ordenados: list[int] = [int(d["id"]) for d in self.documentos]

        corpus_tokens = [tokenizar_lexical(construir_texto_documento(d)) for d in self.documentos]
        self.bm25 = BM25Okapi(corpus_tokens)

    def buscar_faiss_por_vetor(self, vetor_consulta: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        """Busca exata no indice FAISS (cosseno via produto interno normalizado)."""
        k = min(top_k, self.indice.ntotal)
        q = normalizar_l2(vetor_consulta)
        scores, ids = self.indice.search(q, k)
        resultados: list[dict[str, Any]] = []
        for pos, (doc_id, score) in enumerate(zip(ids[0].tolist(), scores[0].tolist()), start=1):
            if doc_id < 0:
                continue
            doc = self.doc_por_id[int(doc_id)]
            resultados.append({
                "posicao": pos,
                "id": int(doc_id),
                "titulo": doc["titulo"],
                "data": doc["data"],
                "categoria": doc["categoria"],
                "score": round(float(score), 6),
            })
        return resultados

    def buscar_todos_metodos(
        self,
        consulta: str,
        vetor_consulta: np.ndarray,
        top_k: int = 3,
    ) -> dict[str, list[dict[str, Any]]]:
        """Retorna top_k para E5_FAISS (principal), BM25_Limpo (lexical) e Hibrido_RRF."""
        n = self.indice.ntotal
        q = normalizar_l2(vetor_consulta)
        scores_all, ids_all = self.indice.search(q, n)
        sem_por_id = {int(i): float(s) for i, s in zip(ids_all[0].tolist(), scores_all[0].tolist()) if i >= 0}

        scores_sem = np.array([sem_por_id[i] for i in self.ids_ordenados], dtype=np.float64)
        scores_bm25 = np.asarray(self.bm25.get_scores(tokenizar_lexical(consulta)), dtype=np.float64)
        scores_rrf = calcular_rrf(scores_sem, scores_bm25)

        def _top_k(scores: np.ndarray) -> list[dict[str, Any]]:
            ordem = np.argsort(-scores, kind="stable")[:top_k]
            itens: list[dict[str, Any]] = []
            for pos, idx in enumerate(ordem.tolist(), start=1):
                doc = self.documentos[idx]
                itens.append({
                    "posicao": pos,
                    "id": int(doc["id"]),
                    "titulo": doc["titulo"],
                    "data": doc["data"],
                    "categoria": doc["categoria"],
                    "score": round(float(scores[idx]), 6),
                })
            return itens

        return {
            "E5_FAISS": self.buscar_faiss_por_vetor(q, top_k=top_k),
            "BM25_Limpo": _top_k(scores_bm25),
            "Hibrido_RRF": _top_k(scores_rrf),
        }


def executar_buscas(
    consultas: list[str] | None = None,
    top_k: int = 3,
    caminho_faiss: Path = INDICE_FAISS,
    caminho_metadados: Path = METADADOS_INDICE,
    saida_csv: Path = RESULTADOS_DIR / "ranking.csv",
    encoder: EncoderProtocol | None = None,
) -> list[dict[str, Any]]:
    """Executa consultas online usando o indice FAISS salvo e exporta ranking.csv."""
    lista_consultas = list(dict.fromkeys(consultas if consultas is not None else CONSULTAS_PADRAO))
    motor = MotorBusca(caminho_faiss=caminho_faiss, caminho_metadados=caminho_metadados)
    if encoder is None:
        encoder = EncoderE5()

    vetores_consultas = normalizar_l2(encoder.codificar_consultas(lista_consultas))
    linhas: list[dict[str, Any]] = []

    for consulta, vetor in zip(lista_consultas, vetores_consultas):
        resultados = motor.buscar_todos_metodos(consulta, vetor, top_k=top_k)
        print(f"\n[Consulta] {consulta}")
        for metodo, itens in resultados.items():
            for item in itens:
                linhas.append({
                    "consulta": consulta,
                    "metodo": metodo,
                    "posicao": item["posicao"],
                    "id": item["id"],
                    "titulo": item["titulo"],
                    "data": item["data"],
                    "categoria": item["categoria"] or "",
                    "score": item["score"],
                })
                if metodo == "E5_FAISS":
                    print(f"  #{item['posicao']} [ID {item['id']:>2}] ({item['score']:.4f}) {item['titulo']}")

    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with saida_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        writer.writeheader()
        writer.writerows(linhas)

    print(f"\n[Etapa 3] {len(linhas)} resultados exportados para {saida_csv.name}.")
    return linhas


if __name__ == "__main__":
    extras = sys.argv[1:]
    executar_buscas(CONSULTAS_PADRAO + extras if extras else CONSULTAS_PADRAO)
