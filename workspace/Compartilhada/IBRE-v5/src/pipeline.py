"""Orquestrador CLI das etapas do pipeline de busca semantica e classificacao."""
from __future__ import annotations

import argparse

from src.buscar import executar_buscas
from src.classificar import executar_classificacao
from src.config import CONSULTAS_PADRAO
from src.indexar import executar_indexacao
from src.limpeza import executar_limpeza
from src.lstm_temporal import executar_experimento_temporal


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline ponta a ponta: limpeza, indexacao FAISS, busca semantica, classificacao e estudo T-LSTM."
    )
    sub = parser.add_subparsers(dest="etapa", required=True)

    sub.add_parser("limpar", help="Etapa 1: limpar e auditar noticias_brutas.json")
    sub.add_parser("indexar", help="Etapa 2: gerar embeddings E5 e salvar indice FAISS")

    p_buscar = sub.add_parser("buscar", help="Etapa 3: consultar o indice FAISS salvo")
    p_buscar.add_argument("consultas", nargs="*", help="Consultas adicionais em texto livre")
    p_buscar.add_argument("--top-k", type=int, default=3, help="Numero de artigos retornados por consulta")

    sub.add_parser("classificar", help="Etapa 4: validar classificadores TF-IDF/E5 e gerar previsoes.csv")
    sub.add_parser("temporal", help="Experimento: diagnostico temporal e validacao causal T-LSTM")
    sub.add_parser("tudo", help="Executa todas as etapas em sequencia")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = construir_parser().parse_args(argv)
    if args.etapa == "limpar":
        executar_limpeza()
    elif args.etapa == "indexar":
        executar_indexacao()
    elif args.etapa == "buscar":
        consultas = CONSULTAS_PADRAO + args.consultas if args.consultas else CONSULTAS_PADRAO
        executar_buscas(consultas=consultas, top_k=args.top_k)
    elif args.etapa == "classificar":
        executar_classificacao()
    elif args.etapa == "temporal":
        executar_experimento_temporal()
    elif args.etapa == "tudo":
        executar_limpeza()
        executar_indexacao()
        executar_buscas()
        executar_classificacao()
        executar_experimento_temporal()


if __name__ == "__main__":
    main()
