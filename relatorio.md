# Como resolver o desafio de Ciência de Dados — FGV IBRE

## 1 / 2 — Auditoria do acervo e desenho da busca

O enunciado pede quatro etapas: limpar e salvar o corpus, gerar embeddings localmente, recuperar três notícias por consulta e classificar os itens sem rótulo usando TF-IDF. A entrega inclui código Python, dependências, dados limpos, previsões e um README com resultados e limitações; o Docker é apoio de desenvolvimento, não substitui uma execução Python reproduzível.[1]

### O que existe nos dados

Auditoria do JSON no commit b7312ca: 63 IDs únicos, 50 artigos rotulados e 13 sem categoria. Há seis classes: Inflação e Atividade Econômica (9 cada); Contas Públicas, Mercado de Trabalho, Política Monetária e Setor Externo e Câmbio (8 cada). Os 63 textos têm marcação HTML; 54 têm entidades HTML e 11 incluem script. Há dois pares com títulos idênticos e republicações (9/52 e 32/55), além do ID 47, cujo corpo é apenas “Dólar.”. As notícias são fictícias.[1][10]

### Limpeza com rastreabilidade

Preservar o JSON original e exportar um JSON UTF-8 com os 63 IDs, metadados e texto limpo. Usar um parser HTML: remover scripts, comentários, rodapés e data de publicação no corpo; manter o texto de links editoriais, mas descartar recomendações e créditos isolados. Decodificar entidades, normalizar Unicode NFC e espaços, preservando acentos, valores, siglas e negações. Não usar fonte, data ou categoria como entrada dos modelos. Testar um artigo com entidades, outro com texto fora de tags e o ID 47; conferir que a limpeza não removeu valores como “0,9%”.[10]

### Busca semântica: baseline e avaliação

Codificar título + corpo limpos com paraphrase-multilingual-MiniLM-L12-v2, um modelo multilíngue de vetores de 384 dimensões.[4]
Fixar a revisão do modelo e registrar versões; os pesos públicos são baixados no primeiro uso, sem chave, e podem ser reutilizados do cache.[4]
Verificar o limite de entrada do modelo (128 tokens) e medir truncamento antes de decidir se vale segmentar.[4]
Normalizar os vetores e ranquear pelo produto escalar, equivalente ao cosseno; com 63 documentos, busca exata dispensa banco vetorial.[5][10]
Agrupar republicações para não duplicar resultados.[10]

Executar as três consultas oficiais (déficit/endividamento, queda industrial, dólar/exportações) e uma aberta, por exemplo “emprego informal e subutilização”.[1]
Antes de ver os resultados, anotar relevância por consulta; por exemplo, o ID 48 é um candidato claro para queda industrial.[10]
Exibir ID, título e score; cosseno não é probabilidade.[1][5]
Comparar com busca lexical TF-IDF, registrar P@3 apenas se houver julgamentos explícitos e discutir erros como confundir alta com queda ou déficit fiscal com déficit externo.[8][10]
Quatro consultas são uma amostra diagnóstica, não prova de desempenho geral.

<!-- pagebreak -->

## 2 / 2 — Validação, entrega e ambiente de teste

### Classificação: medir antes de prever

Agrupar duplicatas antes de separar treino e validação. Para um baseline simples, após confirmar a equivalência de cada par, manter um representante por grupo no conjunto rotulado: 48 amostras independentes pelo critério adotado, oito por classe. Se houver republicações adicionais ou se não for adequado retirar um registro, manter o grupo inteiro no mesmo fold (StratifiedGroupKFold) e conferir a distribuição. Reportar qual opção foi usada e não comparar resultados obtidos com partições diferentes.[6][10]

Comparar DummyClassifier (classe mais frequente), regressão logística e LinearSVC com configurações fixadas a priori. Começar com TF-IDF de palavras (unigramas e bigramas) em Pipeline, ajustado dentro de cada fold, usando validação estratificada de 4 folds com semente fixa após deduplicação. Opcionalmente, contrastar n-gramas de caracteres sob as mesmas divisões. Evitar escolher muitos hiperparâmetros nesta amostra; se explorar modelos com os mesmos folds, declarar o possível otimismo da escolha.[6][7][8]

Reportar F1 macro como métrica principal, acurácia como secundária, variação entre folds, matriz de confusão das previsões fora da amostra e erros por classe.[6][9]
Inspecionar fronteiras como juros versus câmbio ou inflação versus política monetária.[10]
Reajustar o modelo escolhido com todo o treino rotulado após a avaliação e exportar exatamente os 13 IDs sem rótulo com as colunas id e categoria_prevista; sinalizar no README que o ID 47 merece revisão manual, sem omiti-lo.[1][6][10]
Não transformar margens ou scores em garantias de confiança.

### Teste local e critérios de aceite

Usar LinuxServer Webtop na variante Ubuntu LXQt, fixada por digest, com HTTPS publicado apenas em 127.0.0.1 e persistência separada para configuração e projeto. Não montar o socket Docker ou a home do host; não usar modo privilegiado. Disponibilizar dependências Python em ambiente isolado com PyTorch CPU. Aceite do ambiente: verificar Ubuntu e sessão LXQt, resposta HTTPS, leitura dos 63 registros e execução de um teste mínimo de embeddings e classificação; o teste de ambiente não mede o desempenho do desafio.[2][3][11]

Aceite da solução: executar do zero sem o desktop, verificar 63 IDs limpos, três resultados distintos em cada uma das quatro buscas, ausência de grupos comuns a treino e validação e cobertura exata dos 13 IDs nas previsões.[1][6][10]
Publicar apenas os entregáveis solicitados e documentar comandos, versões, exemplos de erro e limitações.[1][7]
Nenhuma métrica de modelo é apresentada aqui como resultado medido.

## Sources

[1] https://github.com/MateusRestier/desafio-ciencia-de-dados-ibre/blob/b7312ca7659fb567711a4ed9b2a65ca460a3e11b/README.md
[2] https://docs.linuxserver.io/images/docker-webtop
[3] https://docs.docker.com/engine/network/port-publishing
[4] https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
[5] https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html
[6] https://scikit-learn.org/stable/modules/cross_validation.html
[7] https://scikit-learn.org/stable/common_pitfalls.html
[8] https://scikit-learn.org/stable/modules/feature_extraction.html
[9] https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
[10] https://github.com/MateusRestier/desafio-ciencia-de-dados-ibre/blob/b7312ca7659fb567711a4ed9b2a65ca460a3e11b/dados/noticias_brutas.json
[11] https://pytorch.org/get-started/locally
