"""Testes unitarios da Time-Aware LSTM (T-LSTM) e do diagnostico temporal causal."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.config import ARQUIVO_BRUTO
from src.limpeza import limpar_acervo
from src.lstm_temporal import (
    ClassificadorTemporalTLSTM,
    TimeAwareLSTMCell,
    construir_janelas_causais,
    decaimento_temporal,
    diagnosticar_estrutura_temporal,
    ordenar_cronologicamente,
)


def test_decaimento_temporal_e_monotonico_e_limitado():
    dts = torch.tensor([-5.0, 0.0, 1.0, 7.0, 30.0, 365.0])
    g = decaimento_temporal(dts)
    assert pytest.approx(float(g[0]), abs=1e-6) == 1.0
    assert pytest.approx(float(g[1]), abs=1e-6) == 1.0
    assert float(g[1]) > float(g[2]) > float(g[3]) > float(g[4]) > float(g[5]) > 0.0


def test_time_aware_lstm_cell_responde_ao_intervalo_temporal():
    torch.manual_seed(42)
    celula = TimeAwareLSTMCell(input_size=8, hidden_size=6)
    x_t = torch.randn(2, 8)
    h_prev = torch.randn(2, 6)
    c_prev = torch.ones(2, 6)

    h_curto, c_curto = celula(x_t, h_prev, c_prev, torch.tensor([0.0, 0.0]))
    h_longo, c_longo = celula(x_t, h_prev, c_prev, torch.tensor([30.0, 30.0]))

    assert h_curto.shape == (2, 6)
    assert c_curto.shape == (2, 6)
    assert not torch.allclose(c_curto, c_longo)


@pytest.mark.parametrize("usar_decaimento", [True, False])
def test_classificador_temporal_tlstm_forward_e_backprop(usar_decaimento: bool):
    torch.manual_seed(42)
    modelo = ClassificadorTemporalTLSTM(
        input_dim=12,
        num_classes=6,
        hidden_dim=8,
        usar_decaimento_temporal=usar_decaimento,
    )
    seq_x = torch.randn(4, 5, 12)
    seq_dt = torch.tensor([
        [0.0, 1.0, 3.0, 0.0, 0.0],
        [0.0, 2.0, 5.0, 1.0, 10.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0, 0.0],
    ])
    comp = torch.tensor([3, 5, 1, 2])
    logits = modelo(seq_x, seq_dt, comp)
    assert logits.shape == (4, 6)

    perda = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2, 4, 5]))
    perda.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in modelo.parameters())


def test_construir_janelas_causais_respeita_causalidade_e_gaps():
    docs = [
        {"id": 1, "data": "2024-06-01"},
        {"id": 2, "data": "2024-06-04"},
        {"id": 3, "data": "2024-06-04"},
        {"id": 4, "data": "2024-06-14"},
    ]
    embs = {
        1: np.array([1.0, 0.0], dtype=np.float32),
        2: np.array([2.0, 0.0], dtype=np.float32),
        3: np.array([3.0, 0.0], dtype=np.float32),
        4: np.array([4.0, 0.0], dtype=np.float32),
    }
    seq_x, seq_dt, comp = construir_janelas_causais(docs, embs, janela=3)
    assert comp.tolist() == [1, 2, 3, 3]
    # Passo t=0 ve somente doc 1
    assert seq_x[0, 0, 0] == 1.0 and seq_dt[0, 0] == 0.0
    # Passo t=3 (janela 3) ve docs 2, 3, 4 com gaps [0, 0, 10]
    assert seq_x[3, :, 0].tolist() == [2.0, 3.0, 4.0]
    assert seq_dt[3].tolist() == [0.0, 0.0, 10.0]

    # Ordem cronologica violada deve disparar erro
    desordenados = [docs[1], docs[0]]
    with pytest.raises(ValueError, match="Ordem cronologica violada"):
        construir_janelas_causais(desordenados, embs, janela=2)


def test_diagnostico_temporal_no_acervo_oficial():
    registros = json.loads(ARQUIVO_BRUTO.read_text(encoding="utf-8"))
    limpos, _ = limpar_acervo(registros)
    ordenados = ordenar_cronologicamente(limpos)
    datas = [d["data"] for d in ordenados]
    assert datas == sorted(datas)

    diag = diagnosticar_estrutura_temporal(limpos)
    assert diag["total_noticias"] == 63
    assert diag["data_inicio"] == "2024-03-20"
    assert diag["data_fim"] == "2024-12-03"
    assert diag["amplitude_dias"] == 258
    assert diag["delta_t_min_dias"] == 0
    assert diag["delta_t_mediana_dias"] == 3.0
    assert diag["delta_t_max_dias"] == 21
    assert diag["autocorrelacao_unicos_48"]["n_artigos"] == 48
    assert diag["autocorrelacao_unicos_48"]["lag1_taxa"] < diag["baseline_aleatorio_lag1"]
