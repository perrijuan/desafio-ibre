"""Modulo experimental de contexto temporal com Time-Aware LSTM (T-LSTM, Baytas et al., KDD 2017).

Avalia rigorosamente se a ordem cronologica e os intervalos irregulares (delta_t em dias)
entre noticias economicas agregam sinal preditivo sob validacao causal (walk-forward),
em comparacao direta com classificadores estaticos (TF-IDF e E5) nas mesmas divisoes temporais.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.config import ARQUIVO_LIMPO, EMBEDDINGS_CACHE, RESULTADOS_DIR, SEMENTE_PADRAO
from src.classificar import deduplicar_rotulados
from src.indexar import construir_texto_documento


def decaimento_temporal(delta_t: torch.Tensor) -> torch.Tensor:
    """Funcao de decaimento monotonicamente decrescente g(dt) = 1 / log(e + dt) (Baytas et al., 2017)."""
    dt_pos = torch.clamp(delta_t, min=0.0)
    return 1.0 / torch.log(torch.e + dt_pos)


class TimeAwareLSTMCell(nn.Module):
    """Celula T-LSTM com decomposicao de subespaco da memoria de curto e longo prazo.

    A memoria anterior c_{t-1} e decomposta em:
      c^S_{t-1} = tanh(W_d c_{t-1} + b_d)        (componente de curto prazo)
      c^T_{t-1} = c_{t-1} - c^S_{t-1}            (componente de longo prazo)
      c^*_{t-1} = c^T_{t-1} + g(delta_t) * c^S_{t-1}
    e entao alimenta os portoes padrao da LSTM (Hochreiter & Schmidhuber, 1997; Gers et al., 2000).
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.w_d = nn.Linear(hidden_size, hidden_size)
        self.w_x = nn.Linear(input_size, 4 * hidden_size)
        self.w_h = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

    def forward(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_short = torch.tanh(self.w_d(c_prev))
        c_long = c_prev - c_short
        decay = decaimento_temporal(delta_t).unsqueeze(-1)
        c_adj = c_long + decay * c_short

        gates = self.w_x(x_t) + self.w_h(h_prev)
        f_g, i_g, o_g, g_g = gates.chunk(4, dim=-1)
        f_t = torch.sigmoid(f_g)
        i_t = torch.sigmoid(i_g)
        o_t = torch.sigmoid(o_g)
        c_tilde = torch.tanh(g_g)

        c_t = f_t * c_adj + i_t * c_tilde
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class ClassificadorTemporalTLSTM(nn.Module):
    """Classificador causal que combina a noticia atual com contexto temporal via T-LSTM ou LSTM padrao."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 24,
        usar_decaimento_temporal: bool = True,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.usar_decaimento_temporal = usar_decaimento_temporal
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.celula = TimeAwareLSTMCell(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, num_classes)

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_dt: torch.Tensor,
        comprimentos: torch.Tensor,
    ) -> torch.Tensor:
        """Processa janelas causais (batch, seq_len, input_dim) e retorna logits para o passo final."""
        batch_size, max_len, _ = seq_x.shape
        proj_x = self.proj(seq_x)
        h = torch.zeros(batch_size, self.hidden_dim, device=seq_x.device, dtype=seq_x.dtype)
        c = torch.zeros(batch_size, self.hidden_dim, device=seq_x.device, dtype=seq_x.dtype)

        dt_eff = seq_dt if self.usar_decaimento_temporal else torch.zeros_like(seq_dt)
        estados = []
        for t in range(max_len):
            h, c = self.celula(proj_x[:, t, :], h, c, dt_eff[:, t])
            estados.append(h)

        pilha_h = torch.stack(estados, dim=1)
        idx_batch = torch.arange(batch_size, device=seq_x.device)
        idx_final = comprimentos - 1
        h_final = pilha_h[idx_batch, idx_final]
        x_atual = proj_x[idx_batch, idx_final]
        return self.head(torch.cat([x_atual, h_final], dim=-1))


def ordenar_cronologicamente(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ordena documentos por (data ISO, id) de forma deterministica."""
    return sorted(docs, key=lambda d: (str(d["data"]), int(d["id"])))


def diagnosticar_estrutura_temporal(docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mede intervalos irregulares (delta_t) e autocorrelacao de classes no acervo."""
    ordenados = ordenar_cronologicamente(docs)
    datas = [dt.date.fromisoformat(d["data"]) for d in ordenados]
    gaps = [(datas[i] - datas[i - 1]).days for i in range(1, len(datas))]

    rotulados_todos = [d for d in ordenados if d["categoria"] is not None]
    rotulados_dedup = ordenar_cronologicamente(deduplicar_rotulados(rotulados_todos))

    def _autocorr(lista: list[dict[str, Any]]) -> dict[str, Any]:
        cats = [d["categoria"] for d in lista]
        lag1 = sum(1 for i in range(1, len(cats)) if cats[i] == cats[i - 1])
        janela3 = sum(1 for i in range(1, len(cats)) if cats[i] in cats[max(0, i - 3):i])
        n_trans = max(1, len(cats) - 1)
        return {
            "n_artigos": len(lista),
            "transicoes": n_trans,
            "lag1_mesma_classe": lag1,
            "lag1_taxa": round(lag1 / n_trans, 4),
            "presente_nos_3_anteriores": janela3,
            "janela3_taxa": round(janela3 / n_trans, 4),
        }

    n_classes = len({d["categoria"] for d in rotulados_todos})
    return {
        "total_noticias": len(ordenados),
        "data_inicio": datas[0].isoformat(),
        "data_fim": datas[-1].isoformat(),
        "amplitude_dias": (datas[-1] - datas[0]).days,
        "delta_t_min_dias": int(min(gaps)) if gaps else 0,
        "delta_t_mediana_dias": float(np.median(gaps)) if gaps else 0.0,
        "delta_t_media_dias": round(float(np.mean(gaps)), 2) if gaps else 0.0,
        "delta_t_max_dias": int(max(gaps)) if gaps else 0,
        "pares_mesmo_dia": int(sum(1 for g in gaps if g == 0)),
        "baseline_aleatorio_lag1": round(1.0 / max(1, n_classes), 4),
        "autocorrelacao_rotulados_50": _autocorr(rotulados_todos),
        "autocorrelacao_unicos_48": _autocorr(rotulados_dedup),
    }


def construir_janelas_causais(
    docs_ordenados: list[dict[str, Any]],
    embeddings_por_id: dict[int, np.ndarray],
    janela: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monta janelas estritamente causais (apenas noticias com indice <= t e data <= data_t).

    Retorna (sequencias_x, sequencias_dt, comprimentos).
    """
    if janela < 1:
        raise ValueError("O tamanho da janela temporal deve ser >= 1.")
    n = len(docs_ordenados)
    dim = len(next(iter(embeddings_por_id.values())))
    datas = [dt.date.fromisoformat(d["data"]) for d in docs_ordenados]

    seq_x = np.zeros((n, janela, dim), dtype=np.float32)
    seq_dt = np.zeros((n, janela), dtype=np.float32)
    comprimentos = np.zeros(n, dtype=np.int64)

    for t in range(n):
        inicio = max(0, t - janela + 1)
        comp = t - inicio + 1
        comprimentos[t] = comp
        for k, idx in enumerate(range(inicio, t + 1)):
            seq_x[t, k] = embeddings_por_id[int(docs_ordenados[idx]["id"])]
            if k == 0:
                seq_dt[t, k] = 0.0
            else:
                gap = (datas[idx] - datas[idx - 1]).days
                if gap < 0:
                    raise ValueError("Ordem cronologica violada na construcao da janela causal.")
                seq_dt[t, k] = float(gap)

    return seq_x, seq_dt, comprimentos


def _treinar_prever_recorrente(
    seq_x_tr: np.ndarray,
    seq_dt_tr: np.ndarray,
    comp_tr: np.ndarray,
    y_tr: np.ndarray,
    seq_x_te: np.ndarray,
    seq_dt_te: np.ndarray,
    comp_te: np.ndarray,
    num_classes: int,
    usar_decaimento: bool,
    semente: int = SEMENTE_PADRAO,
    epocas: int = 80,
) -> np.ndarray:
    torch.manual_seed(semente)
    modelo = ClassificadorTemporalTLSTM(
        input_dim=seq_x_tr.shape[-1],
        num_classes=num_classes,
        hidden_dim=24,
        usar_decaimento_temporal=usar_decaimento,
        dropout=0.25,
    )
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=5e-3, weight_decay=1e-2)
    criterio = nn.CrossEntropyLoss()

    x_tr_t = torch.from_numpy(seq_x_tr)
    dt_tr_t = torch.from_numpy(seq_dt_tr)
    c_tr_t = torch.from_numpy(comp_tr)
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64))

    modelo.train()
    for _ in range(epocas):
        otimizador.zero_grad()
        logits = modelo(x_tr_t, dt_tr_t, c_tr_t)
        perda = criterio(logits, y_tr_t)
        perda.backward()
        otimizador.step()

    modelo.eval()
    with torch.no_grad():
        logits_te = modelo(
            torch.from_numpy(seq_x_te),
            torch.from_numpy(seq_dt_te),
            torch.from_numpy(comp_te),
        )
        return logits_te.argmax(dim=-1).numpy()


def executar_experimento_temporal(
    entrada_limpa: Path = ARQUIVO_LIMPO,
    embeddings_npz: Path = EMBEDDINGS_CACHE,
    pasta_resultados: Path = RESULTADOS_DIR,
    janela: int = 5,
    semente: int = SEMENTE_PADRAO,
) -> dict[str, Any]:
    """Executa diagnostico temporal e validacao walk-forward causal (T-LSTM vs LSTM vs estaticos)."""
    torch.set_num_threads(4)
    documentos = json.loads(entrada_limpa.read_text(encoding="utf-8"))
    diagnostico = diagnosticar_estrutura_temporal(documentos)

    pasta_resultados.mkdir(parents=True, exist_ok=True)
    (pasta_resultados / "temporal_diagnostico.json").write_text(
        json.dumps(diagnostico, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if not embeddings_npz.is_file():
        raise FileNotFoundError("Cache de embeddings E5 ausente. Execute 'python -m src.indexar' primeiro.")

    cache = np.load(embeddings_npz)
    embeddings_por_id = {int(i): v.astype(np.float32) for i, v in zip(cache["ids"].tolist(), cache["query_embeddings"])}

    # Usa os 48 artigos rotulados unicos ordenados cronologicamente para avaliacao causal limpa
    rotulados_unicos = ordenar_cronologicamente(
        deduplicar_rotulados([d for d in documentos if d["categoria"] is not None])
    )
    textos = np.array([construir_texto_documento(d) for d in rotulados_unicos])
    classes, y = np.unique([d["categoria"] for d in rotulados_unicos], return_inverse=True)
    vetores_estaticos = np.stack([embeddings_por_id[int(d["id"])] for d in rotulados_unicos])
    seq_x, seq_dt, comp = construir_janelas_causais(rotulados_unicos, embeddings_por_id, janela=janela)

    # Ablacao estatica (janela=1): mesma rede neural, mas vendo apenas a noticia atual (sem historico)
    seq_x_j1, seq_dt_j1, comp_j1 = construir_janelas_causais(rotulados_unicos, embeddings_por_id, janela=1)

    # Validacao walk-forward com janela expansiva: treina no passado, avalia em blocos futuros.
    # Comeca em t=24 (24 noticias iniciais ja cobrem todas as 6 classes) em 3 blocos de 8 noticias.
    cortes = [(24, 32), (32, 40), (40, 48)]
    modelos_nomes = [
        "TLSTM_Temporal",
        "LSTM_Padrao_Temporal",
        "Ablacao_Janela1_E5",
        "LinearSVC_Estatico_E5",
        "LinearSVC_Estatico_TFIDF",
    ]
    reais_todos: list[int] = []
    preds_todos: dict[str, list[int]] = {m: [] for m in modelos_nomes}
    por_bloco: list[dict[str, Any]] = []

    for bloco_idx, (fim_treino, fim_teste) in enumerate(cortes, start=1):
        idx_tr = np.arange(0, fim_treino)
        idx_te = np.arange(fim_treino, fim_teste)
        y_tr, y_te = y[idx_tr], y[idx_te]
        reais_todos.extend(y_te.tolist())

        p_tlstm = _treinar_prever_recorrente(
            seq_x[idx_tr], seq_dt[idx_tr], comp[idx_tr], y_tr,
            seq_x[idx_te], seq_dt[idx_te], comp[idx_te],
            num_classes=len(classes), usar_decaimento=True, semente=semente + bloco_idx,
        )
        p_lstm = _treinar_prever_recorrente(
            seq_x[idx_tr], seq_dt[idx_tr], comp[idx_tr], y_tr,
            seq_x[idx_te], seq_dt[idx_te], comp[idx_te],
            num_classes=len(classes), usar_decaimento=False, semente=semente + bloco_idx,
        )
        p_j1 = _treinar_prever_recorrente(
            seq_x_j1[idx_tr], seq_dt_j1[idx_tr], comp_j1[idx_tr], y_tr,
            seq_x_j1[idx_te], seq_dt_j1[idx_te], comp_j1[idx_te],
            num_classes=len(classes), usar_decaimento=False, semente=semente + bloco_idx,
        )
        p_e5 = LinearSVC(random_state=semente).fit(vetores_estaticos[idx_tr], y_tr).predict(vetores_estaticos[idx_te])
        p_tfidf = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
            LinearSVC(random_state=semente),
        ).fit(textos[idx_tr], y_tr).predict(textos[idx_te])

        for nome, pred in zip(modelos_nomes, [p_tlstm, p_lstm, p_j1, p_e5, p_tfidf]):
            preds_todos[nome].extend(pred.tolist())
            por_bloco.append({
                "bloco": bloco_idx,
                "treino_n": int(len(idx_tr)),
                "teste_n": int(len(idx_te)),
                "periodo_teste": f"{rotulados_unicos[fim_treino]['data']}..{rotulados_unicos[fim_teste - 1]['data']}",
                "modelo": nome,
                "acuracia": round(float(accuracy_score(y_te, pred)), 4),
                "f1_macro": round(float(f1_score(y_te, pred, average="macro", zero_division=0)), 4),
            })

    y_all = np.array(reais_todos)
    resumo_temporal: list[dict[str, Any]] = []
    for nome in modelos_nomes:
        p_all = np.array(preds_todos[nome])
        resumo_temporal.append({
            "modelo": nome,
            "avaliados_futuro": int(len(y_all)),
            "acertos": int(np.sum(y_all == p_all)),
            "acuracia": round(float(accuracy_score(y_all, p_all)), 4),
            "f1_macro": round(float(f1_score(y_all, p_all, average="macro", zero_division=0)), 4),
        })

    with (pasta_resultados / "temporal_comparacao.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(resumo_temporal[0].keys()))
        writer.writeheader()
        writer.writerows(resumo_temporal)

    with (pasta_resultados / "temporal_blocos.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(por_bloco[0].keys()))
        writer.writeheader()
        writer.writerows(por_bloco)

    print("[Temporal] Avaliacao walk-forward causal (24 noticias futuras em 3 blocos expansivos):")
    for r in resumo_temporal:
        print(f"  {r['modelo']:<26} | F1={r['f1_macro']:.4f} | Acc={r['acuracia']:.4f} ({r['acertos']}/{r['avaliados_futuro']})")

    return {
        "diagnostico": diagnostico,
        "resumo": resumo_temporal,
        "blocos": por_bloco,
    }


if __name__ == "__main__":
    executar_experimento_temporal()
