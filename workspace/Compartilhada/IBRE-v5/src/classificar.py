"""Etapa 4: classificacao de temas com TF-IDF (scikit-learn), validacao agrupada e experimento bonus."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import LinearSVC

from src.config import (
    ARQUIVO_LIMPO,
    ARQUIVO_PREVISOES,
    EMBEDDINGS_CACHE,
    MIN_CHARS_TEXTO_CURTO,
    RESULTADOS_DIR,
    SEMENTE_PADRAO,
    STOPWORDS_PT,
)
from src.indexar import construir_texto_documento

MODELO_PRINCIPAL_TFIDF = "tfidf_char_svc"
LIMIAR_MARGEM_REVISAO = 0.25


def construir_modelos_texto(semente: int = SEMENTE_PADRAO) -> dict[str, Pipeline]:
    """Retorna pipelines scikit-learn com ajustes exclusivamente dentro de cada fold."""
    stopwords = sorted(STOPWORDS_PT)
    return {
        "dummy_frequente": make_pipeline(DummyClassifier(strategy="most_frequent")),
        "tfidf_palavras_base": make_pipeline(
            TfidfVectorizer(),
            LinearSVC(random_state=semente),
        ),
        "tfidf_palavras_otimizado": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=stopwords),
            LinearSVC(random_state=semente),
        ),
        "tfidf_palavras_logreg": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=stopwords),
            LogisticRegression(max_iter=1000, alpha=0.5, random_state=semente),
        ),
        "tfidf_char_svc": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
            LinearSVC(random_state=semente),
        ),
        "tfidf_char_logreg": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
            LogisticRegression(max_iter=1000, alpha=1.0 / 3.0, random_state=semente),
        ),
    }


def calcular_margens_svc(modelo: Any, x_entrada: Any) -> np.ndarray:
    """Calcula a diferenca entre o maior e o segundo maior escore de decisao do LinearSVC."""
    scores = np.asarray(modelo.decision_function(x_entrada), dtype=np.float64)
    ordenados = np.sort(scores, axis=1)
    return ordenados[:, -1] - ordenados[:, -2]


def deduplicar_rotulados(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mantem um representante por par de republicacao exata (titulo + texto)."""
    vistos: set[tuple[str, str]] = set()
    unicos: list[dict[str, Any]] = []
    for doc in docs:
        chave = (doc["titulo"], doc["texto"])
        if chave in vistos:
            continue
        vistos.add(chave)
        unicos.append(doc)
    return unicos


def avaliar_cv_agrupada(
    textos: np.ndarray,
    y: np.ndarray,
    grupos: np.ndarray,
    modelo_factory: Any,
    n_splits: int = 4,
    semente: int = SEMENTE_PADRAO,
    x_vetores: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Executa StratifiedGroupKFold garantindo ausencia de vazamento de grupos entre folds."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=semente)
    previstos = np.full(len(y), -1, dtype=int)
    particoes = np.zeros(len(y), dtype=int)
    matriz = x_vetores if x_vetores is not None else textos

    for fold, (idx_treino, idx_teste) in enumerate(splitter.split(matriz, y, grupos), start=1):
        if set(grupos[idx_treino]) & set(grupos[idx_teste]):
            raise AssertionError("Vazamento de grupo detectado entre treino e validacao.")
        modelo = modelo_factory()
        modelo.fit(matriz[idx_treino], y[idx_treino])
        previstos[idx_teste] = modelo.predict(matriz[idx_teste])
        particoes[idx_teste] = fold

    if not (particoes > 0).all() or not (previstos >= 0).all():
        raise AssertionError("Nem todas as amostras receberam previsao fora do treino.")
    return previstos, particoes


def _escrever_csv(caminho: Path, linhas: list[dict[str, Any]]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        writer.writeheader()
        writer.writerows(linhas)


def executar_classificacao(
    entrada_limpa: Path = ARQUIVO_LIMPO,
    embeddings_npz: Path = EMBEDDINGS_CACHE,
    saida_previsoes: Path = ARQUIVO_PREVISOES,
    pasta_resultados: Path = RESULTADOS_DIR,
    semente: int = SEMENTE_PADRAO,
    n_sementes_estabilidade: int = 30,
) -> dict[str, Any]:
    """Executa validacao controlada (50 totais e 48 unicos), estabilidade e gera previsoes.csv."""
    documentos = json.loads(entrada_limpa.read_text(encoding="utf-8"))
    rotulados = [d for d in documentos if d["categoria"] is not None]
    sem_categoria = [d for d in documentos if d["categoria"] is None]

    textos_rot = np.array([construir_texto_documento(d) for d in rotulados])
    grupos_rot = np.array([f"{d['titulo']}|||{d['texto']}" for d in rotulados])
    classes, y_rot = np.unique([d["categoria"] for d in rotulados], return_inverse=True)

    rotulados_unicos = deduplicar_rotulados(rotulados)
    textos_unicos = np.array([construir_texto_documento(d) for d in rotulados_unicos])
    grupos_unicos = np.array([f"{d['titulo']}|||{d['texto']}" for d in rotulados_unicos])
    _, y_unicos = np.unique([d["categoria"] for d in rotulados_unicos], return_inverse=True)

    vetores_e5_rot: np.ndarray | None = None
    vetores_e5_unicos: np.ndarray | None = None
    vetores_e5_teste: np.ndarray | None = None
    if embeddings_npz.is_file():
        cache = np.load(embeddings_npz)
        mapa_e5 = {int(i): v for i, v in zip(cache["ids"].tolist(), cache["query_embeddings"])}
        vetores_e5_rot = np.stack([mapa_e5[int(d["id"])] for d in rotulados])
        vetores_e5_unicos = np.stack([mapa_e5[int(d["id"])] for d in rotulados_unicos])
        vetores_e5_teste = np.stack([mapa_e5[int(d["id"])] for d in sem_categoria])

    modelos_texto = construir_modelos_texto(semente=semente)
    factories: dict[str, tuple[Any, np.ndarray | None, np.ndarray | None]] = {
        nome: (lambda n=nome: construir_modelos_texto(semente=semente)[n], None, None)
        for nome in modelos_texto
    }
    if vetores_e5_rot is not None:
        factories["bonus_e5_svc"] = (
            lambda: LinearSVC(random_state=semente),
            vetores_e5_rot,
            vetores_e5_unicos,
        )

    metricas_resumo: list[dict[str, Any]] = []
    previstos_seed42: dict[str, np.ndarray] = {}
    particoes_seed42: np.ndarray | None = None
    estabilidade_linhas: list[dict[str, Any]] = []

    for nome, (factory, x_rot_vec, x_unicos_vec) in factories.items():
        pred_50, parts_50 = avaliar_cv_agrupada(
            textos_rot, y_rot, grupos_rot, factory, n_splits=4, semente=semente, x_vetores=x_rot_vec
        )
        pred_48, _ = avaliar_cv_agrupada(
            textos_unicos, y_unicos, grupos_unicos, factory, n_splits=4, semente=semente, x_vetores=x_unicos_vec
        )
        previstos_seed42[nome] = pred_50
        if particoes_seed42 is None:
            particoes_seed42 = parts_50

        f1_sementes: list[float] = []
        acc_sementes: list[float] = []
        for s in range(semente, semente + n_sementes_estabilidade):
            if nome == "bonus_e5_svc":
                f_s = lambda s_val=s: LinearSVC(random_state=s_val)
            else:
                f_s = lambda n=nome, s_val=s: construir_modelos_texto(semente=s_val)[n]
            p_s, _ = avaliar_cv_agrupada(
                textos_rot, y_rot, grupos_rot, f_s, n_splits=4, semente=s, x_vetores=x_rot_vec
            )
            f1_s = float(f1_score(y_rot, p_s, average="macro"))
            acc_s = float(accuracy_score(y_rot, p_s))
            f1_sementes.append(f1_s)
            acc_sementes.append(acc_s)
            estabilidade_linhas.append({
                "modelo": nome,
                "semente": s,
                "f1_macro": round(f1_s, 6),
                "acuracia": round(acc_s, 6),
            })

        metricas_resumo.append({
            "modelo": nome,
            "f1_macro_50": round(float(f1_score(y_rot, pred_50, average="macro")), 6),
            "acuracia_50": round(float(accuracy_score(y_rot, pred_50)), 6),
            "acertos_50": int(np.sum(y_rot == pred_50)),
            "f1_macro_48_unicos": round(float(f1_score(y_unicos, pred_48, average="macro")), 6),
            "acuracia_48_unicos": round(float(accuracy_score(y_unicos, pred_48)), 6),
            "acertos_48_unicos": int(np.sum(y_unicos == pred_48)),
            "f1_media_30_sementes": round(float(np.mean(f1_sementes)), 6),
            "f1_desvio_30_sementes": round(float(np.std(f1_sementes, ddof=1)), 6),
            "acc_media_30_sementes": round(float(np.mean(acc_sementes)), 6),
        })

    assert particoes_seed42 is not None
    validacao_linhas = [
        {
            "id": int(doc["id"]),
            "fold": int(particoes_seed42[i]),
            "real": str(classes[y_rot[i]]),
            **{nome: str(classes[prev[i]]) for nome, prev in previstos_seed42.items()},
        }
        for i, doc in enumerate(rotulados)
    ]

    pred_principal = previstos_seed42[MODELO_PRINCIPAL_TFIDF]
    cm = confusion_matrix(y_rot, pred_principal, labels=np.arange(len(classes)))
    cm_linhas = [
        {"tema": str(classes[i]), **{str(classes[j]): int(cm[i, j]) for j in range(len(classes))}}
        for i in range(len(classes))
    ]

    prec, rec, f1_cls, sup = precision_recall_fscore_support(
        y_rot, pred_principal, labels=np.arange(len(classes)), average=None, zero_division=0
    )
    por_classe = [
        {
            "tema": str(classes[i]),
            "suporte": int(sup[i]),
            "precisao": round(float(prec[i]), 4),
            "revocacao": round(float(rec[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
        }
        for i in range(len(classes))
    ]

    erros_linhas = [
        {
            "id": int(doc["id"]),
            "fold": int(particoes_seed42[i]),
            "real": str(classes[y_rot[i]]),
            "previsto": str(classes[pred_principal[i]]),
            "titulo": doc["titulo"],
        }
        for i, doc in enumerate(rotulados)
        if y_rot[i] != pred_principal[i]
    ]

    # Treino final com todos os 50 rotulos para prever os 13 artigos sem categoria
    modelo_final = construir_modelos_texto(semente=semente)[MODELO_PRINCIPAL_TFIDF]
    modelo_final.fit(textos_rot, y_rot)
    textos_teste = np.array([construir_texto_documento(d) for d in sem_categoria])
    pred_teste = modelo_final.predict(textos_teste)
    margens_teste = calcular_margens_svc(modelo_final, textos_teste)

    pred_e5_teste: np.ndarray | None = None
    if vetores_e5_rot is not None and vetores_e5_teste is not None:
        modelo_e5 = LinearSVC(random_state=semente).fit(vetores_e5_rot, y_rot)
        pred_e5_teste = modelo_e5.predict(vetores_e5_teste)

    previsoes_linhas: list[dict[str, Any]] = []
    revisao_linhas: list[dict[str, Any]] = []
    for i, doc in enumerate(sem_categoria):
        cat_prev = str(classes[pred_teste[i]])
        cat_e5 = str(classes[pred_e5_teste[i]]) if pred_e5_teste is not None else ""
        curto = len(doc["texto"]) < MIN_CHARS_TEXTO_CURTO
        margem = float(margens_teste[i])
        divergiu_e5 = bool(cat_e5 and cat_e5 != cat_prev)
        revisar = curto or divergiu_e5 or margem < LIMIAR_MARGEM_REVISAO

        previsoes_linhas.append({
            "id": int(doc["id"]),
            "categoria_prevista": cat_prev,
        })
        revisao_linhas.append({
            "id": int(doc["id"]),
            "data": doc["data"],
            "titulo": doc["titulo"],
            "curto": curto,
            "categoria_prevista": cat_prev,
            "margem_svc": round(margem, 4),
            "previsao_e5": cat_e5,
            "divergiu_e5": divergiu_e5,
            "revisar": revisar,
        })

    _escrever_csv(saida_previsoes, previsoes_linhas)
    _escrever_csv(pasta_resultados / "previsoes.csv", previsoes_linhas)
    _escrever_csv(pasta_resultados / "validacao.csv", validacao_linhas)
    _escrever_csv(pasta_resultados / "metricas_classificacao.csv", metricas_resumo)
    _escrever_csv(pasta_resultados / "metricas_por_classe.csv", por_classe)
    _escrever_csv(pasta_resultados / "matriz_confusao.csv", cm_linhas)
    _escrever_csv(pasta_resultados / "erros_classificacao.csv", erros_linhas)
    _escrever_csv(pasta_resultados / "estabilidade_sementes.csv", estabilidade_linhas)
    _escrever_csv(pasta_resultados / "revisao.csv", revisao_linhas)

    print("[Etapa 4] Resumo da validacao (StratifiedGroupKFold, 4 folds):")
    for m in metricas_resumo:
        print(
            f"  {m['modelo']:<26} | F1(50)={m['f1_macro_50']:.4f} ({m['acertos_50']}/50) | "
            f"F1(48 unicos)={m['f1_macro_48_unicos']:.4f} ({m['acertos_48_unicos']}/48) | "
            f"30 sementes={m['f1_media_30_sementes']:.4f} +/- {m['f1_desvio_30_sementes']:.4f}"
        )
    n_rev = sum(1 for r in revisao_linhas if r["revisar"])
    print(
        f"[Etapa 4] {len(previsoes_linhas)} previsoes salvas em {saida_previsoes.name} "
        f"({n_rev} sinalizadas para revisao editorial)."
    )
    return {
        "metricas": metricas_resumo,
        "por_classe": por_classe,
        "erros": erros_linhas,
        "previsoes": previsoes_linhas,
        "revisao": revisao_linhas,
    }


if __name__ == "__main__":
    executar_classificacao()
