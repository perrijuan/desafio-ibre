"""Etapa 2 (pipeline offline): geracao de embeddings E5 e persistencia do indice FAISS."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import faiss
import numpy as np

from src.config import (
    ARQUIVO_LIMPO,
    DIMENSAO_EMBEDDING,
    EMBEDDINGS_CACHE,
    INDICE_FAISS,
    METADADOS_INDICE,
    MIN_CHARS_TEXTO_CURTO,
    MODELO_EMBEDDING,
    REVISAO_EMBEDDING,
)


class EncoderProtocol(Protocol):
    """Interface minima para geradores de embeddings (facilita injecao em testes)."""

    def codificar_passagens(self, textos: list[str]) -> np.ndarray: ...

    def codificar_consultas(self, consultas: list[str]) -> np.ndarray: ...


class EncoderE5:
    """Encapsula o modelo intfloat/multilingual-e5-small com prefixos oficiais."""

    def __init__(
        self,
        modelo: str = MODELO_EMBEDDING,
        revisao: str = REVISAO_EMBEDDING,
        device: str = "cpu",
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.modelo = modelo
        self.revisao = revisao
        self._st = SentenceTransformer(modelo, revision=revisao, device=device)

    def codificar_passagens(self, textos: list[str], batch_size: int = 8) -> np.ndarray:
        entradas = [f"passage: {t}" for t in textos]
        vetores = self._st.encode(
            entradas,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.ascontiguousarray(vetores, dtype=np.float32)

    def codificar_consultas(self, consultas: list[str], batch_size: int = 8) -> np.ndarray:
        entradas = [f"query: {c}" for c in consultas]
        vetores = self._st.encode(
            entradas,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.ascontiguousarray(vetores, dtype=np.float32)


def construir_texto_documento(doc: dict[str, Any]) -> str:
    """Concatena titulo e corpo limpo para representacao semantica."""
    return f"{doc['titulo']}. {doc['texto']}"

def normalizar_l2(vetores: np.ndarray) -> np.ndarray:
    """Retorna copia float32 contigua normalizada pela norma L2."""
    arr = np.ascontiguousarray(np.asarray(vetores, dtype=np.float32))
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    faiss.normalize_L2(arr)
    return arr


def selecionar_documentos_busca(
    documentos: list[dict[str, Any]],
    excluir_curtos: bool = True,
    min_chars: int = MIN_CHARS_TEXTO_CURTO,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]]:
    """Deduplica republicacoes exatas (titulo + texto) e filtra textos degenerados.

    Retorna (selecionados, pares_duplicados, ids_curtos_excluidos).
    """
    vistos: dict[tuple[str, str], int] = {}
    selecionados: list[dict[str, Any]] = []
    duplicados: list[dict[str, Any]] = []
    curtos_excluidos: list[int] = []

    for doc in documentos:
        chave = (doc["titulo"], doc["texto"])
        if chave in vistos:
            duplicados.append({
                "id_duplicado": int(doc["id"]),
                "id_canonico": vistos[chave],
                "titulo": doc["titulo"],
            })
            continue
        vistos[chave] = int(doc["id"])

        if excluir_curtos and len(doc["texto"]) < min_chars:
            curtos_excluidos.append(int(doc["id"]))
            continue

        selecionados.append(doc)

    return selecionados, duplicados, curtos_excluidos


def construir_indice_faiss(vetores: np.ndarray, ids: list[int]) -> faiss.IndexIDMap:
    """Constroi indice FAISS exato por produto interno (cosseno em vetores normalizados)."""
    arr = normalizar_l2(vetores)
    ids_arr = np.asarray(ids, dtype=np.int64)
    if len(arr) != len(ids_arr):
        raise ValueError("Quantidade de vetores difere da quantidade de IDs.")
    if len(ids_arr) != len(set(ids_arr.tolist())):
        raise ValueError("IDs fornecidos ao indice FAISS devem ser unicos.")

    dim = int(arr.shape[1])
    indice = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
    indice.add_with_ids(arr, ids_arr)
    return indice


def executar_indexacao(
    entrada_limpa: Path = ARQUIVO_LIMPO,
    saida_faiss: Path = INDICE_FAISS,
    saida_metadados: Path = METADADOS_INDICE,
    saida_embeddings: Path = EMBEDDINGS_CACHE,
    encoder: EncoderProtocol | None = None,
    excluir_curtos: bool = True,
) -> dict[str, Any]:
    """Executa o pipeline offline de embeddings e salva o indice FAISS em disco."""
    documentos = json.loads(entrada_limpa.read_text(encoding="utf-8"))
    if encoder is None:
        encoder = EncoderE5()

    todos_ids = np.asarray([int(d["id"]) for d in documentos], dtype=np.int64)
    todos_textos = [construir_texto_documento(d) for d in documentos]

    # Gera embeddings passage: (busca) e query: (classificacao/temporal conforme card do E5)
    vetores_passagem = normalizar_l2(encoder.codificar_passagens(todos_textos))
    vetores_classificacao = normalizar_l2(encoder.codificar_consultas(todos_textos))

    saida_embeddings.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        saida_embeddings,
        ids=todos_ids,
        passage_embeddings=vetores_passagem,
        query_embeddings=vetores_classificacao,
    )

    pos_por_id = {int(doc_id): idx for idx, doc_id in enumerate(todos_ids.tolist())}
    selecionados, duplicados, curtos_excluidos = selecionar_documentos_busca(
        documentos, excluir_curtos=excluir_curtos
    )
    ids_busca = [int(d["id"]) for d in selecionados]
    vetores_busca = vetores_passagem[[pos_por_id[i] for i in ids_busca]]

    indice = construir_indice_faiss(vetores_busca, ids_busca)
    saida_faiss.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(indice, str(saida_faiss))

    metadados = {
        "modelo": getattr(encoder, "modelo", MODELO_EMBEDDING),
        "revisao": getattr(encoder, "revisao", REVISAO_EMBEDDING),
        "dimensao": int(vetores_busca.shape[1]),
        "tipo_indice": "IndexIDMap(IndexFlatIP)",
        "metrica": "cosine_via_normalized_inner_product",
        "total_acervo": len(documentos),
        "total_indexados": len(selecionados),
        "duplicatas_removidas": duplicados,
        "curtos_excluidos": curtos_excluidos,
        "documentos": [
            {
                "id": int(d["id"]),
                "titulo": d["titulo"],
                "texto": d["texto"],
                "categoria": d["categoria"],
                "data": d["data"],
                "fonte": d["fonte"],
            }
            for d in selecionados
        ],
    }
    saida_metadados.parent.mkdir(parents=True, exist_ok=True)
    saida_metadados.write_text(
        json.dumps(metadados, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"[Etapa 2] Indice FAISS salvo em {saida_faiss.name}: "
        f"{len(selecionados)} documentos indexados (dim={metadados['dimensao']}, "
        f"{len(duplicados)} duplicatas exatas agrupadas, "
        f"{len(curtos_excluidos)} textos curtos excluidos da busca)."
    )
    return metadados


if __name__ == "__main__":
    executar_indexacao()
