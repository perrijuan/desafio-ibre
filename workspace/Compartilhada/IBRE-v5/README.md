# FGV IBRE — Pipeline de Busca Semântica e Classificação de Notícias Econômicas

Solução completa, containerizada e testada para o **Desafio Técnico de Estágio em Ciência de Dados — FGV IBRE**. O projeto processa exclusivamente o arquivo oficial `dados/noticias_brutas.json` (63 notícias fictícias sobre a economia brasileira em 2024, commit `b7312ca7659fb567711a4ed9b2a65ca460a3e11b` de `MateusRestier/desafio-ciencia-de-dados-ibre`), roda 100% localmente em CPU sem chaves ou APIs pagas e inclui uma suíte de **38 testes unitários** além de um estudo experimental de contexto temporal com **Time-Aware LSTM (T-LSTM)**.

---

## Arquitetura do Pipeline

A estrutura separa explicitamente o **pipeline offline de ingestão/indexação** (pré-processamento, embeddings e gravação do índice vetorial FAISS em disco) do **pipeline online de consulta** (carregamento imediato do índice salvo e busca por similaridade de cosseno), mantendo a etapa de classificação desacoplada e reproduzível:

```text
dados/noticias_brutas.json (63 notícias)
        │
        ▼
[Etapa 1: src/limpeza.py] ──► dados/noticias_limpas.json (63 limpas) + resultados/checks.csv
        │
        ├──► [Etapa 2 (offline): src/indexar.py] ──► indice/noticias.faiss (60 docs, IndexFlatIP)
        │                                        ──► indice/metadados.json + indice/embeddings_e5.npz
        │                                                   │
        │                                                   ▼
        │                                        [Etapa 3 (online): src/buscar.py]
        │                                        E5_FAISS + BM25_Limpo + Hibrido_RRF ──► resultados/ranking.csv
        │
        ├──► [Etapa 4: src/classificar.py] ──► previsoes.csv (13 IDs) + validação, estabilidade e revisão
        │
        └──► [Estudo Temporal: src/lstm_temporal.py] ──► T-LSTM vs LSTM vs Ablação (docs/lstm_contexto_temporal.md)
```

---

## Como Reproduzir

### Opção 1 — Docker (recomendado, 100% reproduzível)

Pré-requisitos: Docker (`linux/amd64`) e conexão com a internet no build e no primeiro download do modelo `intfloat/multilingual-e5-small` (~470 MB em cache local `./cache`).

```bash
mkdir -p cache indice resultados

docker build -t pipeline-ibre-busca-semantica:local .
docker run --rm \
  -v "$PWD/cache:/cache" \
  -v "$PWD/dados:/app/dados" \
  -v "$PWD/indice:/app/indice" \
  -v "$PWD/resultados:/app/resultados" \
  pipeline-ibre-busca-semantica:local all
```

Também é possível executar o fluxo completo com Docker Compose:

```bash
docker compose up --build pipeline
```

O comando `all` executa primeiro toda a suíte `pytest` (38 testes) e depois o pipeline completo (`limpar -> indexar -> buscar -> classificar -> temporal`). Ao final, os artefatos são gravados em `dados/noticias_limpas.json`, `indice/` e `resultados/` (copie `resultados/previsoes.csv` para `previsoes.csv` na raiz caso queira atualizar o arquivo versionado após uma nova rodada em contêiner).

Comandos individuais suportados pelo entrypoint (`scripts/rodar_pipeline.sh`):

```bash
# Rodar apenas os testes unitários (sem baixar modelo do Hugging Face):
docker run --rm pipeline-ibre-busca-semantica:local test

# Consultar o índice FAISS já salvo com uma consulta livre extra:
docker run --rm \
  -v "$PWD/cache:/cache" -v "$PWD/indice:/app/indice" -v "$PWD/resultados:/app/resultados" \
  pipeline-ibre-busca-semantica:local buscar "juros e crédito imobiliário"
```

### Opção 2 — Python local (sem contêiner)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu'
pip install -r requirements.txt

pytest                      # 38 testes unitários
python -m src.pipeline tudo # executa todas as etapas e atualiza previsoes.csv na raiz
```

---

## Etapa 1 — Auditoria, Limpeza e Tratamento de Texto (`src/limpeza.py`)

### O que foi encontrado nos dados brutos

A auditoria de `dados/noticias_brutas.json` revelou:

- **Volume e distribuição:** 63 notícias com IDs únicos (1 a 63), datas entre `2024-03-20` e `2024-12-03`. São **50 notícias rotuladas** em 6 classes (`Atividade Econômica`: 9, `Inflação`: 9, `Contas Públicas`: 8, `Mercado de Trabalho`: 8, `Política Monetária`: 8, `Setor Externo e Câmbio`: 8) e **13 sem categoria** (`categoria: null`).
- **Ruído HTML em 100% do acervo:** todas as 63 matérias contêm tags HTML (`<p>`, `<br/>`, `<strong>`, `<em>`, `<a>`, `<span>`, `<div>`, `<script>`), **54** trazem entidades HTML (`&ccedil;`, `&nbsp;`, `&#231;`, `&ndash;`), **11** embutem blocos `<script>` de telemetria (`window.dataLayer`), **12** contêm comentários HTML (`<!-- espaço de publicidade -->`), **22** trazem `<div class="rodape">`, **34** contêm recomendações `Leia também:` e **30** encerram com `Fonte: ...`.
- **Cabeçalhos editoriais heterogêneos:** datas e créditos de publicação aparecem em 7 padrões distintos (dentro de `<span class="data-publicacao">`, em `<p>` ou como texto solto no início do corpo, como `Por Redação | ...`, `Atualizado em ...`, `Publicado em: ...`, `[DD/MM/YYYY HH:MM]`, `DD/MM/YYYY – Nota à Imprensa` e `DD/MM/YYYY - HHhMM | Economia`).
- **Republicações exatas:** 2 pares com título e corpo limpo idênticos — **IDs 9 e 52** (*Gasolina sobe 1,8%...*, `Inflação`) e **IDs 32 e 55** (*Volume de serviços sobe 0,5%...*, `Atividade Econômica`).
- **Registro anômalo:** **ID 47** (`titulo: "Nota curta"`, `texto: "<p>Dólar.</p>"`, `categoria: null`, `fonte: "Desconhecida"`), com apenas 1 palavra (6 caracteres) após limpeza.

### Decisões de tratamento

1. **Validação de esquema antes da limpeza:** rejeita IDs duplicados, campos obrigatórios nulos/vazios e datas inválidas ou fora do formato ISO `YYYY-MM-DD`.
2. **Limpeza com `BeautifulSoup`:** remove comentários HTML, `<script>`, `<style>`, `.rodape`, `.data-publicacao` e parágrafos iniciados por `Fonte:`, `Leia também` ou `Veja também`. Preserva o texto âncora de links editoriais legítimos dentro da matéria (ex.: `Banco Central`, `Tesouro Nacional`, `IBGE`).
3. **Normalização sem perda semântica:** decodifica entidades HTML, normaliza Unicode em forma **NFC** e colapsa espaços excessivos, **preservando acentos, negações, siglas e valores numéricos/percentuais** (como `0,9%`, `R$ 18,4 bilhões`, `78,1%`), pois modelos transformers e métricas econômicas dependem desses sinais.
4. **Rastreabilidade separada:** `dados/noticias_limpas.json` preserva os 63 registros em UTF-8 indentado apenas com os 6 campos editoriais (`id`, `titulo`, `texto`, `categoria`, `data`, `fonte`), enquanto flags de auditoria (`erro_formato`, `curto`, `n_palavras`, `titulo_repetido`, `duplicata_exata`, `id_canonico`) vão para `resultados/checks.csv` (0 erros de formato).

---

## Etapa 2 — Geração de Embeddings e Índice Vetorial FAISS (`src/indexar.py`)

### Escolha do modelo

Foi escolhido o **`intfloat/multilingual-e5-small`** (revisão fixada `614241f622f53c4eeff9890bdc4f31cfecc418b3`), carregado via `sentence-transformers` em CPU:

- **Suporte nativo ao português** e desempenho consolidado em recuperação semântica multilíngue.
- **Vetores compactos de 384 dimensões** e inferência rápida em CPU sem necessidade de GPU ou API externa.
- **Prefixos oficiais do model card:** cada notícia (`titulo + ". " + texto`) é codificada com o prefixo `passage:` para indexação e cada consulta usa `query:`. Para a etapa bônus de classificação e o experimento temporal, os textos também são armazenados com prefixo `query:` em `indice/embeddings_e5.npz`, conforme orientação da família E5 para tarefas simétricas/classificação.

### Persistência offline com FAISS

Os embeddings normalizados em norma L2 são indexados com **`faiss.IndexIDMap(faiss.IndexFlatIP(384))`** e gravados em `indice/noticias.faiss` junto com `indice/metadados.json`:

- **Por que `IndexFlatIP` e não `IndexIVFFlat`?** Com 60 documentos indexados, o produto interno exato em vetores normalizados equivale à **similaridade de cosseno exata** com 100% de recall em fração de milissegundo. Índices aproximados (ANN) como `IndexIVFFlat` exigem milhares de vetores para treinar centroides; em produção com milhões de documentos, a mesma interface de persistência troca apenas o tipo do índice para `IndexIVFFlat` ou `IndexHNSWFlat`.
- **Deduplicação e filtro de ruído na indexação:** das 63 notícias limpas, **60** entram no índice de busca — agrupamos as 2 republicações exatas (excluindo IDs `52` e `55`, mantendo `9` e `32`) para evitar resultados duplicados no top 3, e excluímos o **ID 47** (`"Dólar."`) do índice de busca porque textos de 1 palavra distorcem tanto a normalização de tamanho do BM25 quanto a similaridade semântica, mantendo-o preservado em `noticias_limpas.json` e em `previsoes.csv`.

---

## Etapa 3 — Motor de Busca Semântico (`src/buscar.py`)

O pipeline online (`MotorBusca`) carrega `indice/noticias.faiss` e `indice/metadados.json` diretamente do disco sem reindexar o corpus. O método principal é **`E5_FAISS`** (similaridade de cosseno), acompanhado em `resultados/ranking.csv` por dois comparativos: **`BM25_Limpo`** (tokenização lexical com remoção de stopwords em português) e **`Hibrido_RRF`** (Reciprocal Rank Fusion, $k=60$, ignorando BM25 $\le 0$).

### Resultados do motor semântico (`E5_FAISS` — top 3 por consulta)

> Nota: os scores abaixo são **similaridades de cosseno** do modelo E5 (tipicamente concentradas em $[0{,}75; 0{,}95]$ nesse modelo), não probabilidades.

| Consulta | Pos. | ID | Score | Notícia |
|---|---:|---:|---:|---|
| **déficit fiscal e endividamento do governo** | 1 | 40 | 0,8859 | Governo central tem déficit primário de R$ 18,4 bilhões em maio |
| | 2 | 60 | 0,8764 | Dívida bruta do governo geral sobe para 78,1% do PIB |
| | 3 | 1 | 0,8742 | Despesa com juros da dívida pública chega a 6,2% do PIB em doze meses |
| **queda da atividade industrial** | 1 | 48 | 0,9063 | Produção industrial recua 0,9% em abril e interrompe sequência de altas |
| | 2 | 63 | 0,8950 | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged |
| | 3 | 33 | 0,8664 | Taxa de desocupação cai para 6,6% no trimestre encerrado em abril |
| **valorização do dólar e impacto nas exportações** | 1 | 22 | 0,8632 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior |
| | 2 | 7 | 0,8565 | Reservas internacionais sobem para US$ 361 bilhões após leilões do Banco Central |
| | 3 | 24 | 0,8559 | Balança comercial tem superávit de US$ 8,3 bilhões em agosto |
| **Consulta própria: aumento do preço da gasolina** | 1 | 9 | 0,9109 | Gasolina sobe 1,8% nas bombas e pesa no índice de preços de outubro |
| | 2 | 51 | 0,8676 | IPC-S acelera na segunda quadrissemana de julho com alta dos alimentos in natura |
| | 3 | 58 | 0,8628 | Energia elétrica puxa a alta do IPCA-15 de agosto |

### Análise crítica da busca

- **Déficit fiscal e endividamento:** acerto pleno nos 3 resultados — déficit primário (40), dívida bruta/PIB (60) e juros da dívida/déficit nominal (1).
- **Queda da atividade industrial:** o ID 48 responde diretamente à queda da produção industrial e o ID 63 traz fechamento de vagas na indústria. O 3º lugar no E5 puro (ID 33, queda da taxa de desocupação) ilustra uma limitação típica de embeddings densos: confundir "queda de desemprego" (sinal positivo) com "queda da atividade". No `Hibrido_RRF`, o 3º lugar melhora para o ID 38 (*Importações de bens de capital caem 5%*), enquanto o `BM25_Limpo` puxou o ID 43 (*IBC-Br indica expansão*), confirmando o risco de busca puramente lexical ignorar polaridade.
- **Valorização do dólar e impacto nas exportações:** ponto mais difícil do acervo, pois nenhuma das 63 matérias analisa causalmente o efeito do dólar sobre exportações. Ainda assim, excluir o ID 47 (`"Dólar."`) permitiu que o `E5_FAISS` trouxesse câmbio (22), reservas (7) e balança comercial/exportações (24), enquanto o `BM25_Limpo` sem stopwords em português recuperou dólar (22), exportações de petróleo (18) e desvalorização do real (6).
- **Consulta própria (`aumento do preço da gasolina`):** escolhida para testar simultaneamente variação de preço e deduplicação. O ID 9 veio em 1º com folga (`0,9109`) sem duplicar o ID 52. Os 2º e 3º lugares (IPC-S e IPCA-15/energia) são semanticamente próximos (inflação), mas não tratam de combustíveis — em produção, um limiar calibrado de score ou gap relativo permitiria retornar apenas 1 resultado em vez de forçar 3.

---

## Etapa 4 — Classificação de Temas (`src/classificar.py`)

### Metodologia de validação e prevenção de vazamento

- **Particionamento:** `StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)`, agrupando pelo par exato `(titulo, texto)`. Isso garante que os pares de republicação (`9/52` e `32/55`) nunca sejam divididos entre treino e validação.
- **Sem vazamento de vocabulário:** todo `TfidfVectorizer` é ajustado estritamente dentro de cada fold via `sklearn.pipeline.Pipeline`.
- **Métrica principal:** **F1 macro** (peso igual para os 6 temas) acompanhada de **acurácia**.
- **Três lentes de avaliação:** (1) 50 notícias rotuladas na semente 42; (2) **48 notícias rotuladas únicas** (removendo o peso dobrado das 2 republicações, resultando em exatamente 8 artigos por classe); e (3) **estabilidade em 30 sementes** (`42..71`) para quantificar a variância inerente a uma amostra pequena.

### Comparação controlada de modelos (`resultados/metricas_classificacao.csv`)

| Modelo | F1 Macro (50, s=42) | Acertos (50) | F1 Macro (48 únicos, s=42) | F1 Médio ± DP (30 sementes) |
|---|---:|---:|---:|---:|
| `dummy_frequente` (baseline) | 5,08% | 9/50 | 4,76% (8/48) | 7,23% ± 0,58% |
| `tfidf_palavras_base` (padrão + LinearSVC) | 68,57% | 35/50 | 70,11% (34/48) | 74,33% ± 3,45% |
| `tfidf_palavras_otimizado` (1–2g, stopwords PT, sublinear + LinearSVC) | 86,33% | 43/50 | 75,71% (37/48) | 79,41% ± 3,58% |
| `tfidf_palavras_logreg` (1–2g, stopwords PT + LogReg) | 80,62% | 40/50 | 75,71% (37/48) | 79,59% ± 3,44% |
| **`tfidf_char_svc`** *(principal — `char_wb` 3–5 + LinearSVC)* | **86,12%** | **43/50** | **79,32% (38/48)** | **80,66% ± 3,28%** |
| `tfidf_char_logreg` (`char_wb` 3–5 + LogReg) | 88,09% | 44/50 | 81,53% (39/48) | 80,74% ± 3,43% |
| `bonus_e5_svc` *(Bônus — embeddings E5 congelados + LinearSVC)* | 81,36% | 41/50 | 76,26% (37/48) | **82,42% ± 3,51%** |

**Por que escolhemos `tfidf_char_svc` como modelo principal da Etapa 4?**
Em português e em corpora curtos (~60 palavras por notícia), n-gramas de caracteres dentro de fronteiras de palavra (`char_wb`, 3 a 5 caracteres) com `sublinear_tf=True` capturam radicais e variações morfológicas (*inflação/inflacionário*, *indústria/industrial*, *exportação/exportações*, *câmbio/cambial*) sem depender de lemmatizador externo, atendendo ao requisito de **TF-IDF + scikit-learn** com +6,3 pp acima do TF-IDF padrão na média de 30 sementes (`80,66%` vs `74,33%`) e o menor desvio-padrão (`± 3,28%`).

### Desempenho por classe e análise de erros (`tfidf_char_svc`, 50 rotuladas)

| Tema | Suporte | Precisão | Revocação | F1 |
|---|---:|---:|---:|---:|
| Setor Externo e Câmbio | 8 | 1,0000 | 0,8750 | 0,9333 |
| Inflação | 9 | 0,8889 | 0,8889 | 0,8889 |
| Política Monetária | 8 | 0,8000 | 1,0000 | 0,8889 |
| Contas Públicas | 8 | 0,8750 | 0,8750 | 0,8750 |
| Mercado de Trabalho | 8 | 0,8750 | 0,8750 | 0,8750 |
| Atividade Econômica | 9 | 0,7500 | 0,6667 | 0,7059 |

Os **7 erros fora da amostra** (`resultados/erros_classificacao.csv`) concentram-se exatamente em fronteiras macroeconômicas genuinamente ambíguas:
- **ID 8** (*Inflação* $\rightarrow$ *Atividade Econômica*): *"Expectativa de inflação dos consumidores recua..., aponta sondagem"* — o vocabulário de *sondagem* puxa para Atividade Econômica.
- **ID 43** (*Atividade Econômica* $\rightarrow$ *Política Monetária*): *"IBC-Br indica expansão..."* — cita *Banco Central* e *juros elevados*.
- **ID 23** (*Mercado de Trabalho* $\rightarrow$ *Inflação*): reajustes salariais acima da inflação (fronteira salários vs preços).
- **ID 6** (*Setor Externo e Câmbio* $\rightarrow$ *Política Monetária*), **ID 34** (*Atividade Econômica* $\rightarrow$ *Contas Públicas*), **ID 35** (*Contas Públicas* $\rightarrow$ *Atividade Econômica*) e **ID 48** (*Atividade Econômica* $\rightarrow$ *Mercado de Trabalho*).

### Previsões finais (`previsoes.csv`) e fila de revisão editorial (`resultados/revisao.csv`)

Reajustado nos 50 artigos rotulados, o `tfidf_char_svc` gerou as 13 previsões em `previsoes.csv`. Para quantificar confiança de forma honesta (sem inventar probabilidades calibradas), sinalizamos para revisão editorial qualquer caso que atenda a pelo menos um critério: (a) corpo curto (`< 30` caracteres), (b) margem do `LinearSVC` abaixo de `0,25`, ou (c) divergência com o classificador bônus `bonus_e5_svc`. Apenas **4 de 13** precisaram de revisão:

| ID | Notícia | Previsão (`previsoes.csv`) | Margem SVC | Previsão Bônus E5 | Revisar? |
|---:|---|---|---:|---|:---:|
| 4 | Vendas no varejo avançam 0,7% em julho... | Atividade Econômica | 0,0941 | Atividade Econômica | **Sim** (margem baixa) |
| 16 | Juros futuros sobem após fala de dirigente do BC | Política Monetária | 0,8917 | Política Monetária | Não |
| 22 | Dólar fecha acima de R$ 5,50 com aversão a risco | Setor Externo e Câmbio | 0,6244 | Setor Externo e Câmbio | Não |
| 27 | Tesouro capta R$ 31 bilhões em leilão de títulos | Contas Públicas | 0,5867 | Contas Públicas | Não |
| 29 | Trabalhadores por aplicativo passam de 1,7 milhão | Mercado de Trabalho | 0,9003 | Mercado de Trabalho | Não |
| 31 | Confiança do comércio cai pelo segundo mês seguido | Inflação | 0,1002 | Inflação | **Sim** (margem baixa) |
| 33 | Taxa de desocupação cai para 6,6% no trimestre | Mercado de Trabalho | 0,4920 | Mercado de Trabalho | Não |
| 37 | Fed mantém juros nos EUA e Copom avalia impacto | Política Monetária | 0,6866 | Política Monetária | Não |
| 41 | INCC-M sobe 0,62% e custo da construção reflete... | Inflação | 0,4822 | Inflação | Não |
| 42 | IPA agropecuário recua e reduz pressão sobre preços | Inflação | 0,5527 | Inflação | Não |
| 47 | Nota curta (`"Dólar."`) | Setor Externo e Câmbio | 0,1418 | Política Monetária | **Sim** (curto + margem + divergência) |
| 60 | Dívida bruta do governo geral sobe para 78,1% do PIB | Contas Públicas | 0,4908 | Contas Públicas | Não |
| 61 | Banco Central faz leilão de linha de US$ 2 bilhões | Setor Externo e Câmbio | 0,0891 | Política Monetária | **Sim** (margem + divergência) |

**Avaliação crítica da confiança nas 13 previsões:**
- Nos 9 casos não sinalizados (margem entre `0,48` e `0,90` e concordância total entre TF-IDF e E5), todas as previsões são editorialmente coerentes.
- Nos 4 casos sinalizados, o mecanismo de triagem acertou em cheio o risco: o **ID 31** (*Confiança do comércio...*) é editorialmente mais alinhado a *Atividade Econômica*, mas recebeu `Inflação` por ambos os modelos com margem muito baixa (`0,1002`); o **ID 47** tem apenas a palavra `"Dólar."`; e o **ID 61** está na fronteira real entre *Setor Externo e Câmbio* e *Política Monetária* (atuação cambial do Banco Central). Como não existe gabarito para os 13 artigos, mantivemos as saídas intactas do modelo e documentamos os alertas.

### Bônus: exploração de representações alternativas e estudo temporal (T-LSTM)

1. **Embeddings E5 (`bonus_e5_svc`):** alcançou o maior F1 macro médio em 30 sementes (`82,42% ± 3,51%`), embora com 50 rótulos a diferença para `tfidf_char_svc` (`80,66% ± 3,28%`) esteja dentro de 1 desvio-padrão — não há base estatística para declarar superioridade definitiva.
2. **Contexto temporal com Time-Aware LSTM (`src/lstm_temporal.py`):** implementamos a célula T-LSTM (Baytas et al., KDD 2017) com decaimento $g(\Delta t) = 1 / \ln(e + \Delta t)$ e validação walk-forward causal (24 notícias futuras). A análise completa, com equações, referências e teste de ablação (`Ablacao_Janela1_E5`), está em **[`docs/lstm_contexto_temporal.md`](docs/lstm_contexto_temporal.md)**. O resultado principal é honesto e instrutivo: no acervo sintético (autocorrelação lag-1 de apenas `8,51%`, abaixo do acaso de `16,67%`), a T-LSTM (`75,69%` F1, 18/24) empatou em acurácia com a ablação sem histórico (`74,84%` F1, 18/24), mostrando que o ganho frente ao `LinearSVC` veio da projeção neural sobre E5, não da dependência temporal.

---

## Testes Unitários (`tests/`)

A suíte `pytest` executa **38 testes** determinísticos em ~26 segundos sem necessidade de baixar pesos do Hugging Face (via injeção de `FakeEncoder` e embeddings sintéticos):

- `tests/test_limpeza.py`: remoção de HTML/scripts/comentários/rodapés, preservação de números/negações/links editoriais, 7 formatos de prefixo editorial, ID 47, validação de esquema e checagem integral no dataset oficial (63 registros).
- `tests/test_indexar_e_buscar.py`: normalização L2, deduplicação por `(titulo, texto)`, filtro de texto curto, preservação de IDs reais no FAISS, remoção de stopwords no BM25, fórmula RRF e fluxo ponta a ponta offline/online.
- `tests/test_classificar.py`: ausência de vazamento de grupos no `StratifiedGroupKFold`, cálculo de margens do `LinearSVC`, validação de todas as saídas CSV e sinalização do ID 47.
- `tests/test_lstm_temporal.py`: monotonicidade do decaimento temporal $g(\Delta t)$, sensibilidade da célula `TimeAwareLSTMCell` a $\Delta t$, *forward/backward* com e sem decaimento, causalidade estrita das janelas e diagnóstico temporal no corpus oficial.

---

## O que funcionou, o que não funcionou e próximos passos

- **O que funcionou bem:** separação offline/online com FAISS persistido; limpeza preservando valores e links editoriais; remoção de stopwords PT-BR no BM25 e exclusão do ID 47 do índice de busca; troca do TF-IDF padrão para `char_wb` 3–5 (+6,3 pp na média de 30 sementes); triagem de revisão editorial por margem + concordância entre modelos fortes (apenas 4/13 alertas, capturando o erro provável do ID 31 e o ruído do ID 47).
- **O que não funcionou / limitações:** nenhuma notícia do acervo liga explicitamente dólar e exportações, limitando a 3ª consulta; o E5 puro ainda confunde polaridade na 2ª consulta (ID 33, queda de desemprego); com apenas 50 rótulos (8–9 por classe), a variância entre partições é de ~3,4 pp; e a ausência de autocorrelação temporal no acervo sintético impede ganhos reais da T-LSTM.
- **O que faria com mais tempo:** (1) criar um pequeno conjunto de julgamentos humanos graduados (0–3) para medir P@3 e nDCG@3 sem viés; (2) calibrar limiar de corte na busca para retornar menos de 3 artigos quando não houver evidência; (3) testar `query decomposition` para consultas compostas (ex.: dólar + exportações); (4) coletar mais notícias rotuladas reais do IBRE para reavaliar a T-LSTM em um fluxo com sazonalidade e ciclos macroeconômicos verdadeiros.

---

## Estrutura de Arquivos

```text
pipeline-ibge-busca-semanatica/
├── Dockerfile                     # Imagem Python 3.14-slim (CPU, usuário não root)
├── compose.yaml                   # Execução via Docker Compose
├── requirements.txt               # Dependências com versões fixadas
├── pytest.ini                     # Configuração da suíte de testes
├── previsoes.csv                  # Entregável Etapa 4 (13 IDs sem categoria)
├── README.md                      # Documentação principal do desafio
├── dados/
│   ├── noticias_brutas.json       # Dados originais do desafio (intocados)
│   └── noticias_limpas.json       # Entregável Etapa 1 (63 notícias tratadas)
├── docs/
│   └── lstm_contexto_temporal.md  # Estudo teórico, referências e ablação T-LSTM
├── scripts/
│   └── rodar_pipeline.sh          # Entrypoint CLI (all|test|run|limpar|indexar|buscar|classificar|temporal)
├── src/
│   ├── config.py                  # Constantes, caminhos, modelo e stopwords PT-BR
│   ├── limpeza.py                 # Etapa 1: auditoria e limpeza HTML
│   ├── indexar.py                 # Etapa 2 (offline): E5 + índice FAISS
│   ├── buscar.py                  # Etapa 3 (online): busca FAISS + BM25 + RRF
│   ├── classificar.py             # Etapa 4: TF-IDF, validação agrupada, 30 sementes e bônus E5
│   ├── lstm_temporal.py           # Estudo temporal: T-LSTM, walk-forward causal e ablação
│   └── pipeline.py                # Orquestrador CLI
├── tests/                         # 38 testes unitários (pytest)
├── indice/                        # Artefatos locais do índice FAISS (ignorado no Git)
└── resultados/                    # CSVs/JSONs detalhados de busca, classificação e temporal
```
