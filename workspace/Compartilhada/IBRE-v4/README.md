# IBRE | Busca e classificação de notícias econômicas

Este projeto usa 63 notícias fictícias. Os resultados descrevem o acervo fornecido. [Painel local](painel.html) · [Rankings completos](ranking.csv) · [Previsões](previsoes.csv).

## 1. O que encontrei e como limpei o acervo?

DuckDB verificou IDs, datas, campos nulos e vazios. Há 63 IDs únicos e 13 categorias ausentes. São justamente os casos de previsão. BeautifulSoup remove HTML, scripts, publicidade, créditos e recomendações identificadas. A normalização Unicode e de espaços preserva acentos, negações e valores como 0,9%. Removi ainda cabeçalhos editoriais em texto simples que haviam sobrevivido à primeira limpeza. Polars confere resíduos por expressão regular e sinaliza textos curtos e títulos repetidos.

Preservei os 63 registros nos [dados tratados](dados/limpas.json). Os pares 9/52 e 32/55 têm títulos repetidos. A busca conserva a primeira ocorrência de cada título, totalizando 61 candidatos. A validação mantém os dois membros de cada par na mesma partição. Esse critério pode juntar matérias diferentes com a mesma manchete. O corpo do ID 47 contém somente “Dólar.”. Consulte [checks.csv](checks.csv).

## 2. Como gerei os embeddings e por que escolhi esse modelo?

Usei [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) com Sentence Transformers em CPU. Ele foi treinado para representar consultas e documentos em vários idiomas. Cada vetor normalizado tem 384 componentes. Uso o prefixo query: para buscas e passage: para título mais corpo. O produto escalar dos vetores normalizados equivale ao cosseno. Os corpos têm mediana de 60 palavras, por isso cada notícia é uma unidade. O pequeno acervo permite busca exata em memória.

Como comparação, [busca.py](busca.py) avalia o [PTT5 Small](https://huggingface.co/unicamp-dl/ptt5-small-portuguese-vocab) com média dos estados do encoder via Sentence Transformers e com o primeiro estado do decoder. O encoder também fornece as sequências para a LSTM auxiliar. Os pesos públicos são baixados no primeiro uso. Não há API paga.

## 3. Quais são os três resultados de cada consulta?

O BM25 busca coincidência lexical. O E5 recupera por similaridade semântica. A fusão [RRF](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) soma 1/(60 + posição) de cada ranking, desconsiderando BM25 sem correspondência positiva. Um [Cross-Encoder mMARCO](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) lê cada par entre a consulta e os 15 melhores candidatos. O quadro abaixo usa seus escores brutos. Quanto maior, melhor dentro da consulta. Valores negativos são possíveis e não representam probabilidades.

### Déficit fiscal e endividamento do governo

- 60 · −0,357914 · Dívida bruta do governo geral sobe para 78,1% do PIB
- 40 · −1,296322 · Governo central tem déficit primário de R$ 18,4 bilhões em maio
- 54 · −1,888671 · Estados e municípios têm superávit primário de R$ 22 bilhões no semestre

O ID 60 é o resultado mais completo. Atribui a alta da dívida ao resultado primário negativo e aos juros nominais. O 40 detalha o déficit do governo central e o 54 contextualiza como o superávit regional compensou parte dele.

### Queda da atividade industrial

- 48 · 4,049670 · Produção industrial recua 0,9% em abril e interrompe sequência de altas
- 63 · 1,472478 · Indústria fecha vagas em dois meses seguidos, mostram dados do Caged
- 38 · −0,153097 · Importações de bens de capital caem 5% e refletem juros elevados

O ID 48 mede diretamente a queda. Emprego industrial e importações de bens de capital são indícios indiretos. O BM25 também trouxe a expansão da atividade no ID 43, que saiu do top 3 final.

### Valorização do dólar e impacto nas exportações

- 7 · −2,477081 · Reservas internacionais sobem para US$ 361 bilhões após leilões do Banco Central
- 22 · −2,752007 · Dólar fecha acima de R$ 5,50 com aversão a risco no exterior
- 6 · −3,994186 · Real tem a maior desvalorização entre moedas emergentes em 2024

É a principal falha. O primeiro resultado discute reservas e os outros dois explicam o câmbio. Nenhum sustenta o efeito sobre as exportações. O ID 6 menciona importações. Em uma próxima versão, separaria câmbio e exportações em duas buscas e verificaria se o texto relaciona os dois aspectos antes de afirmar causalidade.

### Consulta própria — aumento do preço da gasolina

- 9 · 0,792179 · Gasolina sobe 1,8% nas bombas e pesa no índice de preços de outubro
- 14 · −3,741236 · Boletim Focus — mercado eleva projeção da Selic para o fim de 2025
- 22 · −4,276422 · Dólar fecha acima de R$ 5,50 com aversão a risco no exterior

Escolhi uma consulta com variação de preço e republicação conhecida. O sistema trouxe o ID 9 sem duplicar o 52. Os dois seguintes não respondem diretamente. Em uma aplicação real, permitiria menos de três resultados quando houvesse pouca evidência.

## 4. Como classifiquei as notícias e quanto confio nas previsões?

Ajustei o TF-IDF de palavras apenas dentro de cada treino e usei LinearSVC. As quatro partições estratificadas por categoria e agrupadas por título usam semente 42. Cada notícia rotulada tem uma previsão fora do treino. O F1 macro dá o mesmo peso a cada tema. A acurácia mede a fração total de acertos. A comparação usa a mesma divisão para ambos.

| Classificador | F1 macro | Acertos |
|---|---:|---:|
| TF-IDF e LinearSVC | 68,57% | 35/50 |
| Encoder PTT5 e LSTM com camadas densas | 34,14% | 18/50 |

Política Monetária teve 7 acertos em 8. Atividade Econômica teve apenas 2 em 9 e três foram classificadas como Inflação, entre elas a confiança industrial do ID 19. O ID 8 ilustra o erro inverso. [Erros individuais](estatisticas/erros_svm.csv) · [Matriz de confusão](estatisticas/confusao_svm.csv).

Reajustei o SVM nos 50 rótulos para prever os outros 13. O arquivo [previsoes.csv](previsoes.csv) contém id e categoria_prevista. O tema Setor Externo e Câmbio recebeu três previsões e cada outro tema recebeu duas. A amostra é pequena e os 13 casos não têm gabarito. A confiança é limitada, sobretudo no 47, atribuído a câmbio com apenas uma palavra no corpo. Dez casos receberam alerta por texto curto ou divergência com a LSTM. A discordância não comprova erro.

## Avaliação adicional com juiz local

Qwen2.5 3B avaliou os mesmos 22 pares com 3 e 5 exemplos sintéticos. Em cada prompt, considerei relevantes notas 2 ou 3. As 48 posições dos quatro métodos foram avaliadas com 44 julgamentos únicos. Consulte o [painel](painel.html) e as [12 divergências](divergencias.csv).

| Método | P@3 com 3 exemplos | P@3 com 5 exemplos | nDCG@3 com 3 | nDCG@3 com 5 |
|---|---:|---:|---:|---:|
| BM25 | 50,0% | 50,0% | 0,747 | 0,734 |
| E5 | 66,7% | 75,0% | 0,961 | 0,880 |
| RRF | 66,7% | 66,7% | 0,907 | 0,792 |
| Final com mMARCO | 75,0% | 66,7% | 0,957 | 0,854 |

A melhor P@3 alternou entre o reordenador e o E5 quando mudaram os exemplos. O E5 obteve o maior nDCG@3 nas duas rodadas. O MRR@3 foi 1 em todas as combinações e não diferenciou os métodos. Para uma versão enxuta, eu começaria pelo E5 e validaria os ganhos do reordenador com mais consultas e julgamentos humanos.

As duas rodadas deram a mesma nota em apenas 10 dos 22 pares. No ID 48, a nota passou de 2 para 3 apesar de a queda industrial estar explícita. Para a gasolina, o juiz com 3 exemplos afirmou que a matéria 9 não especificava o produto, embora ela informe alta de 1,8% nos postos. Para a pergunta cambial, os dois prompts atribuíram nota 2 ao ID 7, confundindo valorização de ativos com valorização do dólar. A concordância também pode reproduzir um erro. Não há gabarito humano nem evidência para tratar uma configuração como definitivamente superior.

## Como reproduzir

No diretório do projeto, use Python 3.14 em ambiente virtual com as dependências de requirements.txt. A primeira execução precisa de internet para os pesos. Os quatro passos obrigatórios rodam sem Ollama, navegador ou R.

```bash
python -m pip install -r requirements.txt
python busca.py
python recuperar.py
python painel.py --sem-juiz
```

Para uma quinta consulta, execute por exemplo `python recuperar.py "juros e crédito"`. Regenere a avaliação para o novo ranking. Os comentários de leitura editorial correspondem às quatro consultas originais. Para estatísticas da classificação, instale R com jsonlite e rode `Rscript analise.R`. Veja a extensão opcional em [AVALIACAO.md](AVALIACAO.md).