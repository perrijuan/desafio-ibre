# Roteiro da entrega — FGV IBRE

## Conferência antes de publicar

- Código Python das quatro etapas: limpeza, embeddings, busca e classificação.
- `dados/limpas.json`: acervo limpo com os 63 IDs da referência.
- `requirements.txt` e `Dockerfile`: instruções de reprodução no `README.md`.
- `previsoes.csv`: 13 IDs sem rótulo, cada um com `categoria_prevista`.
- `README.md`: decisões de limpeza, justificativa do E5, 12 resultados das quatro consultas, métricas e análise crítica.
- Extras: ranking completo, estatísticas R, comparação de três representações, painel, teste Selenium e diagrama.

Publique os arquivos deste projeto num repositório GitHub público e abra o link em uma janela anônima para confirmar o acesso. Não inclua `cache/`, `resultados/`, pesos, segredos ou dados pessoais no Git.

## Campos do formulário

- **Nome:** preencher com o nome do candidato.
- **E-mail:** preencher com o endereço cadastrado no processo seletivo.
- **Link para o repositório:** colocar a URL pública conferida.

Formulário: <https://forms.office.com/r/vuaGLA1qLy>. O prazo consta no comunicado ao candidato. O formulário não solicita texto de apresentação nem arquivo ZIP.

## Resumo curto para a descrição do repositório

Busca e classificação de 63 notícias econômicas do desafio FGV IBRE. Busca híbrida BM25 + E5 com RRF e mMARCO, classificação TF-IDF + LinearSVC e comparação controlada de três representações. Reproduzível em contêiner sem desktop, com painel HTML e validação de interface via Selenium.
