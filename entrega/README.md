# FGV IBRE — busca e classificação de notícias econômicas

Solução para o desafio de estágio em Ciência de Dados. Usa exclusivamente [`dados/noticias_brutas.json`](dados/noticias_brutas.json), copiado sem alterações do repositório de referência `MateusRestier/desafio-ciencia-de-dados-ibre`, commit `b7312ca7659fb567711a4ed9b2a65ca460a3e11b`. As 63 notícias foram criadas para o desafio; não são fatos econômicos reais. A solução não acrescenta registros, não usa Qwen/Ollama e não depende de API paga ou chave de acesso.

## Como reproduzir

Pré-requisitos: Docker ou Podman em uma máquina `linux/amd64`, internet no build e no primeiro uso dos modelos. A imagem roda como usuário não root. Inclui Python, R, Selenium e Chrome Headless com ChromeDriver da mesma versão; não inclui desktop, servidor gráfico ou Webtop. Os pesos públicos são baixados para o cache, não entram no Git e não exigem GPU.

```bash
docker build -t ibre-headless:local .
mkdir -p resultados cache
docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp --shm-size=1g \
  -v "$PWD/resultados:/out" -v "$PWD/cache:/cache" \
  ibre-headless:local run
```

O fluxo completo gera dados limpos, resultados, estatísticas, o bônus e páginas em `resultados/`, e roda Selenium antes de exportar. Para servir a demonstração, use o modo `demo` e publique somente no loopback:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp --shm-size=1g -p 127.0.0.1:8791:8080 \
  -v "$PWD/resultados:/out" -v "$PWD/cache:/cache" \
  ibre-headless:local demo
```

Abra `http://127.0.0.1:8791/painel.html` após os testes. Em Podman rootless, substitua `docker` por `podman` e acrescente `--userns=keep-id` ao `run`; em hosts com SELinux ativo, use `:Z` nos dois bind mounts. O navegador headless mantém o sandbox. Caso a política do runtime bloqueie o sandbox, rode em um ambiente que o suporte (a execução de referência foi com Podman rootless).

### Fluxo

O [diagrama da solução](docs/diagrama.html) reúne arquitetura, métricas do bônus e referências. Ele abre no navegador sem dependências externas.

```mermaid
flowchart TD
  A[JSON de referência: 63 notícias] --> B[DuckDB + BeautifulSoup + Polars: validação e limpeza]
  B --> C[Dados limpos]
  C --> D[BM25 + embeddings E5]
  D --> E[RRF e reordenação mMARCO]
  E --> F[Ranking: top 3 por consulta e método]
  C --> G[TF-IDF + LinearSVC]
  C --> H[PTT5 + LSTM auxiliar]
  G --> I[Validação agrupada e 13 previsões]
  H --> I
  F --> J[Painel HTML]
  I --> J
  J --> K[Selenium: passa ou falha na interface]
```

## 1. Limpeza e tratamento

DuckDB verifica IDs únicos, campos obrigatórios e datas. O BeautifulSoup remove marcação HTML, scripts e blocos identificados de rodapé, fonte e recomendações; regras de texto removem cabeçalhos editoriais. A normalização Unicode preserva acentos, negações e valores como `0,9%`. O Polars verifica resíduos e sinaliza textos curtos e títulos repetidos. O ID 47 contém só “Dólar.”: não há informação suficiente para interpretar a previsão como evidência forte.

O arquivo [`dados/limpas.json`](dados/limpas.json) mantém os 63 IDs. Há 50 notícias rotuladas e 13 sem tema. A busca conserva a primeira ocorrência de cada título, com 61 candidatos; os pares 9/52 e 32/55 têm títulos repetidos. A validação, em vez de excluir registros, mantém títulos repetidos na mesma partição. Título igual não garante que dois textos sejam realmente duplicatas.

## 2. Embeddings

`intfloat/multilingual-e5-small` gera vetores de 384 dimensões; o cartão do modelo documenta os prefixos `query:` e `passage:` para recuperação.[3]
Escolhi o E5 pelo suporte ao português e pela execução em CPU; o código normaliza os vetores para busca por cosseno. Testei também o encoder e o primeiro estado do decoder do PTT5 Small como comparação; PTT5 não determina o ranking final. Seus estados do encoder alimentam o classificador auxiliar.

BM25 recupera correspondências lexicais; RRF combina as posições de BM25 e E5, descartando BM25 sem escore positivo.[4]
O Cross-Encoder mMARCO reordena os 15 melhores candidatos usando consulta e documento em conjunto.[5]
Os escores abaixo são do reordenador: não são probabilidades e não devem ser comparados entre consultas ou métodos.

## 3. Busca semântica: resultados

| Consulta | Posição | ID | Notícia | Escore |
|---|---:|---:|---|---:|
| Déficit fiscal e endividamento do governo | 1 | 60 | Dívida bruta do governo geral sobe para 78,1% do PIB | -0,357914 |
| | 2 | 40 | Governo central tem déficit primário de R$ 18,4 bilhões em maio | -1,296322 |
| | 3 | 54 | Estados e municípios têm superávit primário de R$ 22 bilhões no semestre | -1,888671 |
| Queda da atividade industrial | 1 | 48 | Produção industrial recua 0,9% em abril e interrompe sequência de altas | 4,049670 |
| | 2 | 63 | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged | 1,472478 |
| | 3 | 38 | Importações de bens de capital caem 5% e refletem juros elevados | -0,153097 |
| Valorização do dólar e impacto nas exportações | 1 | 7 | Reservas internacionais sobem para US$ 361 bilhões após leilões do Banco Central | -2,477081 |
| | 2 | 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior | -2,752007 |
| | 3 | 6 | Real tem a maior desvalorização entre moedas emergentes em 2024 | -3,994186 |
| Consulta própria: aumento do preço da gasolina | 1 | 9 | Gasolina sobe 1,8% nas bombas e pesa no índice de preços de outubro | 0,792179 |
| | 2 | 14 | Boletim Focus: mercado eleva projeção da Selic para o fim de 2025 | -3,741236 |
| | 3 | 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior | -4,276422 |

- **Déficit:** os dois primeiros resultados cobrem dívida e resultado primário; o terceiro traz um contraponto fiscal regional.
- **Indústria:** o ID 48 responde diretamente; emprego e importações são sinais indiretos, não medidas equivalentes de produção.
- **Dólar/exportações:** principal falha. O ranking traz contexto cambial, mas não demonstra impacto nas exportações. Separaria os dois conceitos na recuperação e exigiria evidência textual para ligá-los.
- **Gasolina:** escolhi uma consulta que testa mudança de preço e republicação. O primeiro resultado responde e a republicação não aparece; os dois seguintes não sustentam a resposta. Em produção, consideraria retornar menos de três com um limiar calibrado.

O [`ranking.csv`](ranking.csv) traz as 48 posições (4 consultas × 4 métodos × 3 resultados). Não calculo recall ou precisão como se houvesse gabarito humano de relevância. Selenium confere a apresentação no navegador, não se a matéria é economicamente relevante.[6]

## 4. Classificação de temas

O modelo principal usa TF-IDF de palavras + LinearSVC. O vocabulário é ajustado dentro de cada treino. A validação estratificada em quatro partições usa `StratifiedGroupKFold` para manter títulos iguais no mesmo grupo e obter uma previsão fora do treino para cada uma das 50 notícias rotuladas.[2]
Usei F1 macro para dar o mesmo peso a cada tema, e acurácia para mostrar a fração total de acertos. Ambos os modelos usam as mesmas divisões.

| Modelo | F1 macro | Acurácia |
|---|---:|---:|
| TF-IDF + LinearSVC | 68,57% | 70% (35/50) |
| PTT5 + LSTM auxiliar | 34,14% | 36% (18/50) |

A LinearSVC acertou 7/8 em Política Monetária e 2/9 em Atividade Econômica. Três notícias de Atividade Econômica foram classificadas como Inflação; o ID 19, sobre confiança industrial, é um exemplo. A amostra pequena e a sobreposição temática limitam a generalização. O ganho do modelo auxiliar não se confirmou.

Reajustei a LinearSVC com os 50 rótulos e produzi [`previsoes.csv`](previsoes.csv) com as colunas `id` e `categoria_prevista` para os 13 restantes. Setor Externo e Câmbio recebeu 3 previsões; os outros temas, 2 cada. Dez previsões merecem revisão por texto curto ou divergência com a LSTM. Divergência é um alerta, não erro comprovado. Sem rótulos para esses 13 casos, não é possível medir a acurácia dessas previsões. Para melhorar, coletaria mais rótulos, faria revisão independente dos casos ambíguos e separaria formalmente avaliação da busca e da classificação.

## Bônus: a representação do texto muda o resultado?

Comparei três representações do título e do corpo, mantendo LinearSVC, semente, rótulos e as quatro partições originais. O TF-IDF de caracteres usa `char_wb` com n-gramas de 3 a 5; os dois vocabulários são ajustados apenas no treino de cada partição.[1]
O E5 fornece vetores congelados de 384 dimensões, sem ajuste no acervo; para classificação, usei o prefixo `query:` indicado no cartão do modelo.[3]

| Representação com LinearSVC | F1 macro | Acurácia |
|---|---:|---:|
| TF-IDF de palavras (base) | 68,57% | 70% (35/50) |
| TF-IDF de caracteres, 3–5 | 81,76% | 82% (41/50) |
| Embeddings do E5 | 81,36% | 82% (41/50) |

Os dois bônus acertaram seis artigos a mais que a base nesta validação. Caracteres e E5 empataram em acurácia; a diferença de F1 macro entre eles é de 0,40 ponto percentual. Com 50 rótulos e uma única configuração de partições, não há evidência para afirmar superioridade geral. Mantive as 13 previsões da solução principal para separar o entregável obrigatório do experimento. Se houvesse mais rótulos, testaria o resultado em partições adicionais ou em um conjunto externo antes de trocar o modelo.

Os arquivos [`bonus_metricas.csv`](bonus_metricas.csv) e [`bonus_validacao.csv`](bonus_validacao.csv) registram, respectivamente, as métricas e as previsões por artigo e partição. O fluxo do contêiner roda e verifica o bônus automaticamente.

## Uso de IA

O Hermes Agent auxiliou na implementação, na execução dos testes e na redação da documentação. O pipeline usa modelos pré-treinados para representar textos e reordenar os resultados de busca. A entrega usa exclusivamente as notícias e os rótulos fornecidos no desafio: não usa IA generativa para acrescentar dados, criar gabaritos ou julgar a relevância. O Selenium verifica a apresentação do ranking no navegador.

## Arquivos para a entrega

| Arquivo | Conteúdo |
|---|---|
| `limpeza.py` e `dados/limpas.json` | Validação e acervo tratado |
| `busca.py` e `recuperar.py` | Experimentos de embeddings e busca em quatro métodos |
| `filtro.py`, `validacao.csv` e `previsoes.csv` | Classificação, previsões fora do treino e 13 previsões finais |
| `ranking.csv` | IDs, títulos, posições e escores das consultas |
| `estatisticas/` e `analise.R` | Métricas, matrizes de confusão, erros e gráfico |
| `painel.py`, `gerar_respostas.py`, `selenium_local.py` | Páginas da demonstração e verificação de ponta a ponta |
| `Dockerfile` e `requirements.txt` | Ambiente sem desktop e dependências |
| `bonus.py`, `verificar_bonus.py` e `bonus_*.csv` | Comparação das três representações e verificação de paridade |
| `docs/diagrama.html` e `docs/ENTREGA.md` | Canvas de arquitetura e roteiro do formulário |

O formulário indicado pelo enunciado pede **nome**, **e-mail** e **URL pública do repositório**. O enunciado não informa uma data exata: o prazo é o do comunicado ao candidato.

## Sources

[1] https://scikit-learn.org/stable/modules/feature_extraction.html
[2] https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
[3] https://huggingface.co/intfloat/multilingual-e5-small/blob/614241f622f53c4eeff9890bdc4f31cfecc418b3/README.md
[4] https://dl.acm.org/doi/10.1145/1571941.1572114
[5] https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
[6] https://selenium.dev/documentation/webdriver
