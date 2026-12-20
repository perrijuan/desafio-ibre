"""Testes unitarios da Etapa 1 (auditoria e limpeza textual)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import ARQUIVO_BRUTO
from src.limpeza import (
    CAMPOS_SAIDA,
    executar_limpeza,
    limpar_acervo,
    limpar_texto,
    validar_registro_bruto,
)


def test_limpar_texto_remove_html_scripts_comentarios_rodapes():
    bruto = (
        '  <span class="data-publicacao">Por Redação | 1 de novembro de 2024</span><br/><br/>'
        '<p>O PIB cresceu <strong>0,8%</strong> no trimestre.</p>'
        '<!-- espaço de publicidade -->'
        '<p>Leia também: <a href="https://exemplo.com/1">Outra matéria</a></p>'
        '<p>Fonte: Portal Economia Hoje</p>'
        '<div class="rodape">Publicidade</div>'
        '<script>window.dataLayer = [];</script>'
    )
    limpo = limpar_texto(bruto)
    assert limpo == "O PIB cresceu 0,8% no trimestre."


def test_limpar_texto_decodifica_entidades_e_preserva_numeros_e_negacoes():
    bruto = (
        '<p>A produ&#231;&#227;o industrial caiu 0,9%&nbsp;e o Banco Central '
        'n&atilde;o prev&ecirc; cortes de R$&nbsp;18,4 bilh&otilde;es.</p>'
    )
    limpo = limpar_texto(bruto)
    assert "produção industrial caiu 0,9%" in limpo
    assert "não prevê" in limpo
    assert "R$ 18,4 bilhões." in limpo
    assert "&" not in limpo


def test_limpar_texto_preserva_texto_de_links_editoriais():
    bruto = (
        '<p>Segundo o <a href="https://www.exemplo-noticias.com.br/tag/banco-central" '
        'target="_blank">Banco Central</a>, a Selic ficou em 10,50%.</p>'
    )
    assert limpar_texto(bruto) == "Segundo o Banco Central, a Selic ficou em 10,50%."


@pytest.mark.parametrize(
    "prefixo",
    [
        "Por Redação | 27 de junho de 2024<br/><br/>",
        "Atualizado em 2024-09-10 10:05:00<br/><br/>",
        "Publicado em: 28/06/2024 às 16h45\n\n",
        "[26/09/2024 11:15]\n\n",
        "06/11/2024 &ndash; Nota &agrave; Imprensa\n\n",
        "28/10/2024 - 21h00 | Economia\n\n",
        "<p>04/06/2024</p>",
    ],
)
def test_limpar_texto_remove_prefixos_editoriais_variados(prefixo: str):
    bruto = f"{prefixo}O indicador avançou 1,2% no período."
    assert limpar_texto(bruto) == "O indicador avançou 1,2% no período."


def test_limpar_texto_id47_nota_curta():
    assert limpar_texto("  <p>Dólar.</p>  ") == "Dólar."


def test_limpar_texto_rejeita_nao_string():
    with pytest.raises(TypeError):
        limpar_texto(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "alteracao",
    [
        {"id": None},
        {"titulo": "   "},
        {"texto": ""},
        {"fonte": None},
        {"data": "10/11/2024"},
        {"data": "2024-02-30"},
        {"categoria": "   "},
    ],
)
def test_validar_registro_bruto_rejeita_dados_invalidos(alteracao: dict):
    base = {
        "id": 1,
        "titulo": "Titulo valido",
        "texto": "<p>Texto valido.</p>",
        "categoria": "Inflação",
        "data": "2024-10-10",
        "fonte": "FGV IBRE",
    }
    base.update(alteracao)
    with pytest.raises(ValueError):
        validar_registro_bruto(base)


def test_limpar_acervo_rejeita_id_duplicado():
    reg = {
        "id": 10,
        "titulo": "Noticia",
        "texto": "<p>Conteudo economico detalhado sobre juros e inflacao.</p>",
        "categoria": None,
        "data": "2024-08-01",
        "fonte": "FGV IBRE",
    }
    with pytest.raises(ValueError, match="ID duplicado"):
        limpar_acervo([reg, dict(reg)])


def test_limpar_acervo_no_dataset_oficial_ibre(tmp_path: Path):
    saida_json = tmp_path / "noticias_limpas.json"
    saida_checks = tmp_path / "checks.csv"
    limpos = executar_limpeza(
        entrada=ARQUIVO_BRUTO,
        saida_json=saida_json,
        saida_checks=saida_checks,
    )
    assert len(limpos) == 63
    assert sum(1 for d in limpos if d["categoria"] is not None) == 50
    assert sum(1 for d in limpos if d["categoria"] is None) == 13
    assert all(tuple(d.keys()) == CAMPOS_SAIDA for d in limpos)

    por_id = {d["id"]: d for d in limpos}
    assert por_id[47]["texto"] == "Dólar."
    assert "0,9%" in por_id[48]["texto"]
    assert "Banco Central" in por_id[14]["texto"]
    assert por_id[9]["texto"] == por_id[52]["texto"]
    assert por_id[32]["texto"] == por_id[55]["texto"]

    # Garante que o JSON foi gravado de forma legivel (indentado) e sem flags internas
    texto_json = saida_json.read_text(encoding="utf-8")
    assert "\n" in texto_json
    recarregado = json.loads(texto_json)
    assert len(recarregado) == 63
    assert "erro_formato" not in recarregado[0]
    assert saida_checks.is_file()
