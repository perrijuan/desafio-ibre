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

```mermaid
flowchart TD
    A["dados/noticias_brutas.json<br/>63 notícias brutas (HTML, ruído editorial)"] --> B["<b>Etapa 1 — src/limpeza.py</b><br/>validação de esquema, BeautifulSoup,<br/>normalização Unicode/NFC"]
    B --> C["dados/noticias_limpas.json<br/>63 notícias limpas"]
    B --> D["resultados/checks.csv<br/>flags de auditoria: duplicatas,<br/>texto curto, erros de formato"]

    C --> E["<b>Etapa 2 (offline) — src/indexar.py</b><br/>multilingual-e5-small, prefixo passage:<br/>deduplicação + filtro de texto curto → 60 docs"]
    E --> F["indice/noticias.faiss<br/>IndexIDMap(IndexFlatIP 384)"]
    E --> G["indice/metadados.json<br/>indice/embeddings_e5.npz"]

    F --> H["<b>Etapa 3 (online) — src/buscar.py</b><br/>carrega índice salvo, sem reindexar"]
    G --> H
    H --> I["E5_FAISS (cosseno) · BM25_Limpo · Hibrido_RRF"]
    I --> J["resultados/ranking.csv<br/>top-3 por consulta com score"]

    C --> K["<b>Etapa 4 — src/classificar.py</b><br/>TF-IDF char_wb 3–5 + LinearSVC<br/>StratifiedGroupKFold × 4 · 30 sementes"]
    K --> L["previsoes.csv<br/>13 IDs sem categoria"]
    K --> M["resultados/<br/>validacao · metricas · erros · revisao"]

    C --> N["<b>Estudo temporal — src/lstm_temporal.py</b><br/>TimeAwareLSTMCell, walk-forward causal,<br/>ablação sem histórico"]
    N --> O["resultados/temporal_*.csv<br/>docs/lstm_contexto_temporal.md"]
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
2. **Contexto temporal com Time-Aware LSTM (`src/lstm_temporal.py`):** partimos da constatação de que a LSTM clássica (Hochreiter & Schmidhuber, 1997; portão de esquecimento de Gers et al., 2000) assume intervalo constante entre passos — inadequado para um fluxo de notícias com $\Delta t$ entre 0 e 21 dias. Esboçamos três linhas da literatura para tempo irregular antes de implementar: **T-LSTM** (Baytas et al., KDD 2017), que decompõe $c_{t-1}$ em memória de curto e de longo prazo e aplica decaimento $g(\Delta t) = 1 / \ln(e + \Delta t)$ apenas ao componente de curto prazo; **Time-LSTM** (Zhu et al., IJCAI 2017), com portões temporais $T_1, T_2$ próprios; e **Phased LSTM** (Neil et al., NeurIPS 2016), com portão oscilatório parametrizado por período e fase. Optamos pela T-LSTM por oferecer controle explícito e minimalista do esquecimento em um fluxo curto de eventos. A validação é **walk-forward estritamente causal** (3 blocos expansivos, 24 notícias futuras) com a ablação `Ablacao_Janela1_E5` (mesma arquitetura, janela $W = 1$, sem histórico). O resultado principal é honesto e instrutivo: no acervo sintético (autocorrelação lag-1 de apenas `8,51%`, abaixo do acaso de `16,67%`), a T-LSTM (`75,69%` F1, 18/24) empatou em acurácia com a ablação sem histórico (`74,84%` F1, 18/24), mostrando que o ganho frente ao `LinearSVC` veio da projeção neural sobre E5, não da dependência temporal. Fundamentação completa, equações, comparação das três arquiteturas e análise por bloco em **[`docs/lstm_contexto_temporal.md`](docs/lstm_contexto_temporal.md)**.

---

## Testes Unitários (`tests/`)

### Estratégia de testes

A suíte `pytest` executa **38 casos de teste** (25 funções parametrizadas) de forma **determinística em ~26 segundos**, inteiramente em CPU e **sem baixar pesos do Hugging Face nem depender de rede**. Dois mecanismos tornam isso possível:

- **`FakeEncoder` injetável:** o `SentenceTransformer` real é substituído por um encoder determinístico que gera embeddings sintéticos reproduzíveis, permitindo testar indexação FAISS, busca e o classificador bônus de ponta a ponta sem o modelo de ~470 MB.
- **Corpus oficial como oráculo:** além de fixtures sintéticas, cada módulo é exercitado contra o `dados/noticias_brutas.json` real (63 registros), garantindo que o pipeline íntegro roda sobre o acervo verdadeiro do desafio.

O objetivo não é cobertura de linhas, mas proteger os **invariantes em que um erro silencioso contaminaria os resultados reportados**: vazamento entre treino e validação, quebra de causalidade temporal, perda de IDs reais no índice vetorial e contratos dos arquivos entregáveis.

### O que é testado em cada módulo

- `tests/test_limpeza.py` **(9 funções):** remoção de HTML/scripts/comentários/rodapés; preservação de números, negações e texto de links editoriais; os 7 formatos de prefixo editorial parametrizados; o caso degenerado do ID 47; rejeição de entradas malformadas (7 casos parametrizados), IDs duplicados; e checagem integral dos 63 registros do dataset oficial.
- `tests/test_indexar_e_buscar.py` **(6 funções):** normalização L2 dos embeddings; deduplicação por par `(titulo, texto)`; filtro de texto curto (ID 47); preservação dos IDs originais no `IndexIDMap` do FAISS; remoção de stopwords PT-BR no BM25; fórmula do RRF ignorando scores não positivos; e o fluxo offline→online ponta a ponta (indexar em disco → consultar sem reindexar).
- `tests/test_classificar.py` **(5 funções):** ausência de vazamento de grupos no `StratifiedGroupKFold` (as republicações 9/52 e 32/55 nunca se separam); cálculo das margens do `LinearSVC`; validação dos contratos de todos os CSVs gerados (incluindo `previsoes.csv`); e sinalização correta do ID 47 na fila de revisão — tudo exercitado no corpus oficial com embeddings sintéticos.
- `tests/test_lstm_temporal.py` **(5 funções):** monotonicidade e limitação do decaimento $g(\Delta t)$; sensibilidade da `TimeAwareLSTMCell` ao intervalo $\Delta t$; *forward/backward* com e sem decaimento (ablação limpa); causalidade estrita das janelas (rejeita $\Delta t < 0$); e diagnóstico temporal reproduzível no acervo oficial.

---

## Avaliação Crítica

### O que funcionou

- **Arquitetura offline/online com FAISS persistido:** a separação entre indexação e consulta tornou a busca sub-milissegundo e reproduzível, e a escolha de `IndexFlatIP` sobre vetores L2-normalizados garante similaridade de cosseno exata (100% de recall) no corpus atual — com caminho documentado para `IndexIVFFlat`/`IndexHNSWFlat` em escala.
- **Limpeza orientada por auditoria:** medir antes de tratar (54 notícias com entidades HTML, 11 com `<script>` de telemetria, 7 padrões de cabeçalho editorial) evitou uma limpeza genérica que teria destruído sinais úteis; preservar âncoras de links editoriais, valores numéricos e negações foi decisivo tanto para o BM25 quanto para os embeddings.
- **Tratamento de duplicatas e ruído:** agrupar as republicações exatas (9/52 e 32/55) e excluir o ID 47 (`"Dólar."`) do índice de busca removeu distorções óbvias do top-3 e do TF-IDF; manter o registro preservado nos dados limpos e em `previsoes.csv` mantém a rastreabilidade.
- **`char_wb` 3–5 no TF-IDF:** +6,3 pontos percentuais sobre o TF-IDF de palavras na média de 30 sementes, com o menor desvio-padrão — a captura de radicais morfológicos (*inflação/inflacionário*, *câmbio/cambial*) compensa a ausência de lematizador em português.
- **Validação honesta na Etapa 4:** `StratifiedGroupKFold` impediu vazamento das duplicatas entre treino e validação, e a triagem por margem do SVC + divergência entre modelos independentes sinalizou só 4/13 previsões — capturando exatamente os casos de risco (ID 31 mal classificado, ID 47 degenerado, ID 61 em fronteira real).

### O que não funcionou / limitações

- **Cobertura do acervo na 3ª consulta:** nenhuma das 63 notícias analisa causalmente o efeito do dólar sobre exportações — o motor retorna os vizinhos mais próximos, mas a resposta "ideal" não existe no corpus; em produção isso pediria detecção de *no-answer* em vez de top-3 forçado.
- **Polaridade em embeddings densos:** na 2ª consulta, o E5 ranqueou o ID 33 (*queda da taxa de desemprego*) em 3º por similaridade tópica, ignorando a direção oposta — limitação conhecida de bi-encoders em consultas com negação/polaridade.
- **Variância inerente a 50 rótulos:** com 8–9 exemplos por classe, o desvio entre partições é de ~3,4 pp; diferenças menores que isso entre modelos (ex.: E5 vs TF-IDF em 30 sementes) não sustentam conclusões de superioridade.
- **Ausência de estrutura temporal real:** o acervo sintético é balanceado ao longo do ano (autocorrelação lag-1 de `8,51%` < acaso), então não há como a T-LSTM demonstrar ganho temporal legítimo — a ablação confirmou que todo o ganho observado veio da projeção neural.

### O que melhoraríamos com mais tempo

1. **Gabarito graduado para busca:** construir julgamentos humanos em escala 0–3 para as consultas e medir P@3 e nDCG@3 sem viés de autoavaliação — hoje a avaliação da busca é apenas qualitativa.
2. **Juiz LLM afinado com QLoRA em dados nacionais:** a ideia de um **LLM-as-judge** só é defensável com um modelo calibrado. O caminho seria aplicar **QLoRA** (Dettmers et al., NeurIPS 2023 — adaptadores LoRA sobre um modelo congelado quantizado em 4-bit NF4, viável em GPU de consumidor) sobre um LLM local pequeno, treinando-o em julgamentos de relevância em português: os **triplos do mMARCO-PT** (Bonifacio et al., 2021 — versão PT-BR do MS MARCO com pares consulta/passagem relevante/não relevante) fornecem supervisão fraca em escala, refinada pelo gabarito humano graduado do item 1. Duas ressalvas honestas: (a) o fine-tuning melhora a **estabilidade** do juiz, mas não dispensa a validação por kappa quadrático contra o humano; (b) relaxa a restrição CPU-only do pipeline — aceitável por ser trabalho futuro, não requisito de reprodução.
3. **Camada gerativa (RAG) sobre o motor de busca:** o pipeline atual termina na recuperação; a extensão natural é adicionar geração condicionada aos documentos recuperados (Lewis et al., NeurIPS 2020) — o `E5_FAISS` como *retriever* e um LLM local como gerador com citação obrigatória ao `id` da notícia. O juiz afinado do item 2 pode ser reutilizado como **verificador de fidelidade** (*faithfulness*) das respostas geradas contra o corpus.
4. **Política de abstenção na busca:** calibrar limiar de score ou gap relativo para retornar menos de 3 artigos quando não houver evidência no corpus, em vez de forçar o top-3.
5. **Decomposição de consultas compostas:** tratar consultas multi-aspecto (ex.: dólar *e* exportações) com *query decomposition* + fusão de resultados por aspecto.
6. **Dados reais para o estudo temporal:** reavaliar a T-LSTM em um fluxo real do IBRE com sazonalidade e clusters de agenda (semana do Copom, divulgações encadeadas de IGP-M/IPCA/INCC), onde a hipótese de dependência temporal é testável de fato.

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

---

## Referências e Materiais Consultados

### Artigos e fundamentação teórica

- **Hochreiter, S., & Schmidhuber, J. (1997).** *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780 — base da célula recorrente utilizada no estudo temporal.
- **Gers, F. A., Schmidhuber, J., & Cummins, F. (2000).** *Learning to Forget: Continual Prediction with LSTM*. Neural Computation, 12(10) — portão de esquecimento.
- **Baytas, I. M., et al. (2017).** *Patient Subtyping via Time-Aware LSTM Networks*. KDD '17 — decomposição curto/longo prazo e decaimento $g(\Delta t)$ adotados na `TimeAwareLSTMCell`.
- **Zhu, Y., et al. (2017).** *What to Do Next: Modeling User Behaviors by Time-LSTM*. IJCAI '17 — alternativa com portões temporais avaliada no desenho.
- **Neil, D., Pfeiffer, M., & Liu, S.-C. (2016).** *Phased LSTM*. NeurIPS 29 — alternativa com portão oscilatório avaliada no desenho.
- **Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009).** *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR '09 — fórmula do `Hibrido_RRF` com $k = 60$.
- **Wang, L., et al. (2022).** *Text Embeddings by Weakly-Supervised Contrastive Pre-training* (família E5). arXiv:2212.03533 — fundamentação do modelo de embeddings.
- **Robertson, S., & Zaragoza, H. (2009).** *The Probabilistic Relevance Framework: BM25 and Beyond*. FnTIR 3(4) — base do comparativo lexical `BM25_Limpo`.
- **Dettmers, T., et al. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 36. arXiv:2305.14314 — referência para o trabalho futuro de afinação local do juiz LLM.
- **Bonifacio, L. H., Campiotti, I., Lotufo, R., & Nogueira, R. (2021).** *mMARCO: A Multilingual Version of the MS MARCO Passage Ranking Dataset*. arXiv:2108.13897 — fonte de triplos de relevância em português para o fine-tuning do juiz.
- **Lewis, P., et al. (2020).** *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 33. arXiv:2005.11401 — referência para a extensão gerativa (RAG) sobre o motor de busca.

### Documentação e tutoriais de referência

- **Model card `intfloat/multilingual-e5-small`** (<https://huggingface.co/intfloat/multilingual-e5-small>) — prefixos `passage:`/`query:` e convenções de uso da família E5 adotadas na indexação e na busca.
- **Sentence-Transformers documentation** (<https://www.sbert.net/>) — encoding em CPU, normalização de embeddings e padrões de busca semântica.
- **FAISS wiki** (<https://github.com/facebookresearch/faiss/wiki>) — escolha entre `IndexFlatIP` e índices aproximados, `IndexIDMap` e persistência em disco.
- **scikit-learn User Guide** (<https://scikit-learn.org/stable/user_guide.html>) — `TfidfVectorizer` (`char_wb`, `sublinear_tf`), `Pipeline` para validação cruzada sem vazamento, `StratifiedGroupKFold` e `LinearSVC`/`LogisticRegression`.
- **PyTorch documentation e tutoriais** (<https://pytorch.org/docs/>) — `nn.LSTMCell` como base da `TimeAwareLSTMCell` customizada, `AdamW` e boas práticas de treinamento em CPU.
- **rank-bm25** (<https://github.com/dorianbrown/rank_bm25>) — implementação de referência do `BM25Okapi` usada no comparativo lexical.
- **Beautiful Soup documentation** (<https://www.crummy.com/software/BeautifulSoup/bs4/doc/>) — remoção de scripts/comentários/rodapés preservando texto de links editoriais.
