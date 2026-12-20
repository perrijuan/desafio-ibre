"""Etapa 1: auditoria, limpeza e tratamento textual do acervo de noticias."""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Comment

from src.config import (
    ARQUIVO_BRUTO,
    ARQUIVO_LIMPO,
    MIN_CHARS_TEXTO_CURTO,
    RESULTADOS_DIR,
)

CAMPOS_OBRIGATORIOS = ("id", "titulo", "texto", "data", "fonte")
CAMPOS_SAIDA = ("id", "titulo", "texto", "categoria", "data", "fonte")

_DATA_BR = r"\d{2}/\d{2}/\d{4}"
_PREFIXOS_EDITORIAIS = [
    r"Por Redação \| \d{1,2} de \w+ de \d{4}",
    r"Atualizado em \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
    rf"Publicado em: {_DATA_BR} às \d{{1,2}}h\d{{2}}",
    rf"\[{_DATA_BR} \d{{1,2}}:\d{{2}}\]",
    rf"{_DATA_BR} [–-] Nota à Imprensa",
    rf"{_DATA_BR} - \d{{1,2}}h\d{{2}} \| Economia",
    _DATA_BR,
]
_RE_PREFIXO_EDITORIAL = re.compile(
    r"^(?:" + "|".join(_PREFIXOS_EDITORIAIS) + r")\s+"
)
_RE_PARAGRAFO_RUIDO = re.compile(
    r"^(?:Fonte:|Leia também|Veja também)", re.IGNORECASE
)
_RE_RESIDUO = re.compile(
    r"(?i)^(?:Por Redação|Publicado em|Atualizado em|\[?\d{2}/\d{2}/\d{4})"
    r"|<[^>]+>|&(?:#\d+|#x[0-9a-f]+|[a-z]+);|\s{2,}|^$|\ufffd"
)


def limpar_texto(html_bruto: str) -> str:
    """Remove marcacao HTML, scripts, comentarios, rodapes e cabecalhos editoriais.

    Preserva acentos, numeros, percentuais (ex.: '0,9%'), siglas, negacoes e o
    texto ancora de links editoriais dentro do corpo da noticia.
    """
    if not isinstance(html_bruto, str):
        raise TypeError("O texto bruto deve ser uma string.")

    soup = BeautifulSoup(html_bruto, "html.parser")

    for comentario in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comentario.extract()

    for tag in soup.select("script, style, .rodape, .data-publicacao"):
        tag.decompose()

    for tag in soup.select("p"):
        if _RE_PARAGRAFO_RUIDO.match(tag.get_text(strip=True)):
            tag.decompose()

    for br in soup.find_all("br"):
        br.replace_with(" ")

    for bloco in soup.find_all(["p", "div"]):
        bloco.insert_before(" ")
        bloco.insert_after(" ")

    texto = unicodedata.normalize("NFC", " ".join(soup.get_text().split()))
    texto = _RE_PREFIXO_EDITORIAL.sub("", texto).strip()
    return texto


def validar_registro_bruto(reg: dict[str, Any]) -> None:
    """Valida campos obrigatorios, tipos basicos e formato ISO de data."""
    for campo in CAMPOS_OBRIGATORIOS:
        valor = reg.get(campo)
        if valor is None:
            raise ValueError(f"Campo obrigatorio nulo ({campo}) no registro {reg.get('id')}")
        if isinstance(valor, str) and not valor.strip():
            raise ValueError(f"Campo obrigatorio vazio ({campo}) no registro {reg.get('id')}")

    categoria = reg.get("categoria")
    if categoria is not None and (not isinstance(categoria, str) or not categoria.strip()):
        raise ValueError(f"Categoria invalida no registro {reg.get('id')}")

    data_str = str(reg["data"])
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", data_str):
        raise ValueError(f"Data fora do padrao YYYY-MM-DD no registro {reg.get('id')}: {data_str}")
    dt.date.fromisoformat(data_str)


def limpar_acervo(registros: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Audita e limpa uma lista de registros brutos, retornando (limpos, checks)."""
    ids_vistos: set[int] = set()
    limpos: list[dict[str, Any]] = []

    for reg in registros:
        validar_registro_bruto(reg)
        doc_id = int(reg["id"])
        if doc_id in ids_vistos:
            raise ValueError(f"ID duplicado encontrado: {doc_id}")
        ids_vistos.add(doc_id)

        titulo_limpo = unicodedata.normalize("NFC", " ".join(str(reg["titulo"]).split()))
        texto_limpo = limpar_texto(reg["texto"])
        categoria = reg.get("categoria")
        if isinstance(categoria, str):
            categoria = unicodedata.normalize("NFC", categoria.strip())

        limpos.append({
            "id": doc_id,
            "titulo": titulo_limpo,
            "texto": texto_limpo,
            "categoria": categoria,
            "data": str(reg["data"]).strip(),
            "fonte": unicodedata.normalize("NFC", str(reg["fonte"]).strip()),
        })

    contagem_titulos: dict[str, int] = {}
    contagem_exatos: dict[tuple[str, str], int] = {}
    primeira_ocorrencia_exata: dict[tuple[str, str], int] = {}
    for doc in limpos:
        chave_exata = (doc["titulo"], doc["texto"])
        contagem_titulos[doc["titulo"]] = contagem_titulos.get(doc["titulo"], 0) + 1
        contagem_exatos[chave_exata] = contagem_exatos.get(chave_exata, 0) + 1
        primeira_ocorrencia_exata.setdefault(chave_exata, doc["id"])

    checks: list[dict[str, Any]] = []
    for doc in limpos:
        texto = doc["texto"]
        chave_exata = (doc["titulo"], texto)
        erro_formato = bool(_RE_RESIDUO.search(texto))
        checks.append({
            "id": doc["id"],
            "erro_formato": erro_formato,
            "curto": len(texto) < MIN_CHARS_TEXTO_CURTO,
            "n_palavras": len(texto.split()),
            "titulo_repetido": contagem_titulos[doc["titulo"]] > 1,
            "duplicata_exata": contagem_exatos[chave_exata] > 1,
            "id_canonico": primeira_ocorrencia_exata[chave_exata],
        })

    erros = [c["id"] for c in checks if c["erro_formato"]]
    if erros:
        raise ValueError(f"Residuo de formatacao detectado nos IDs: {erros}")

    return limpos, checks


def executar_limpeza(
    entrada: Path = ARQUIVO_BRUTO,
    saida_json: Path = ARQUIVO_LIMPO,
    saida_checks: Path = RESULTADOS_DIR / "checks.csv",
) -> list[dict[str, Any]]:
    """Executa a Etapa 1 de ponta a ponta e salva o JSON tratado e a auditoria."""
    registros = json.loads(entrada.read_text(encoding="utf-8"))
    limpos, checks = limpar_acervo(registros)

    saida_json.parent.mkdir(parents=True, exist_ok=True)
    saida_json.write_text(
        json.dumps(limpos, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    saida_checks.parent.mkdir(parents=True, exist_ok=True)
    with saida_checks.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(checks[0].keys()))
        writer.writeheader()
        writer.writerows(checks)

    n_rotuladas = sum(1 for d in limpos if d["categoria"] is not None)
    n_curtos = sum(1 for c in checks if c["curto"])
    n_dups = sum(1 for c in checks if c["duplicata_exata"])
    print(
        f"[Etapa 1] {len(limpos)} noticias limpas ({n_rotuladas} rotuladas, "
        f"{len(limpos) - n_rotuladas} sem categoria; {n_curtos} texto curto; "
        f"{n_dups} registros em pares de republicacao exata)."
    )
    return limpos


if __name__ == "__main__":
    executar_limpeza()
