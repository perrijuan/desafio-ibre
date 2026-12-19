# Busca e classificação de notícias econômicas

O projeto combina Python para limpeza, busca e classificação com R para conferir previsões por ID, descrever o acervo e avaliar os modelos. As notícias são fictícias. As frequências descrevem o conjunto fornecido, sem representar a economia brasileira.

## Como reproduzir

No Webtop configurado, execute `bash /workspace/Compartilhada/rodar-ibre.sh`. O script reaproveita o modelo local e os scripts existentes. Um argumento entre aspas acrescenta uma consulta. As saídas da última execução substituem as anteriores.

Para rodar fora do Webtop, use a raiz deste projeto, Python 3.14, R 4.5 e o pacote jsonlite. Em ambiente virtual, execute os comandos abaixo. A primeira execução requer internet para obter pesos públicos, sem chave paga.

```bash
python -m pip install -r requirements.txt
python busca.py "juros e crédito"
Rscript analise.R
```

## 1. Quais problemas havia nos dados?

DuckDB verifica campos obrigatórios, IDs, nulos e datas. BeautifulSoup remove scripts, cabeçalhos de publicação e rodapés, decodifica entidades e preserva o conteúdo editorial. Normalizamos Unicode e espaços sem retirar acentos, números ou percentuais. Polars verifica por regex se sobraram tags, entidades ou espaços repetidos. Veja [checks.csv](checks.csv) e [dados limpos](dados/limpas.json).

Há 63 IDs, 61 títulos distintos e 13 categorias ausentes. Mantivemos as republicações 9/52 e 32/55 para preservar os IDs. Elas contam nas estatísticas e podem repetir resultados na busca. Na validação, cada par fica na mesma partição. O ID 47 contém só uma palavra no corpo. A mediana é 62 palavras e a metade central vai de 59 a 69.

## 2. Como representar o texto?

O [PTT5 Small](https://huggingface.co/unicamp-dl/ptt5-small-portuguese-vocab) tem vocabulário em português e 60 milhões de parâmetros. Roda em CPU. Concatenamos título e corpo e limitamos a entrada a 512 tokens. Transformers executa o PTT5 congelado. Pooling do Sentence Transformers calcula a média dos estados do encoder sem preenchimento, gerando 512 dimensões. Comparamos com o primeiro estado do decoder. Ele repete o ID 63 em três consultas distintas, apesar dos escores altos. Por isso a busca híbrida usa o encoder.

## 3. Quais notícias a busca recuperou?

A busca híbrida usa a média simples do cosseno semântico e do cosseno TF-IDF de sequências de 3 a 5 caracteres. Cada célula mostra ID e escore. [Resultados completos dos três métodos](experimento.txt).

| Consulta | 1º | 2º | 3º |
|---|---|---|---|
| déficit fiscal e endividamento do governo | 57 (0,4450) | 40 (0,4305) | 60 (0,4137) |
| queda da atividade industrial | 48 (0,4028) | 43 (0,3627) | 38 (0,3521) |
| valorização do dólar e impacto nas exportações | 6 (0,4180) | 18 (0,4124) | 22 (0,4098) |
| aumento do preço da gasolina | 9 (0,4794) | 52 (0,4735) | 17 (0,3449) |

A consulta fiscal cobre orçamento, déficit e dívida. O ID 48 identifica a queda industrial, mas o 43 fala de expansão. A terceira busca recupera câmbio e exportações separadamente, sem demonstrar uma relação causal. Na consulta extra, 9 e 52 repetem a notícia e 17 trata de benefícios previdenciários. Agrupar republicações na exibição e obter avaliações humanas de relevância ajudaria a medir a precisão no top 3. Os escores não representam probabilidades.

## 4. Quanto confiar nas categorias previstas?

Usamos quatro partições estratificadas por categoria e agrupadas por título. Cada notícia rotulada recebe uma previsão fora do treino. O TF-IDF é ajustado somente nos textos de treino de cada partição. O F1 macro dá o mesmo peso aos seis temas e combina precisão e revocação. O R calcula as métricas sobre as 50 previsões reunidas em [validacao.csv](validacao.csv).

| Modelo | F1 macro | Acurácia |
|---|---:|---:|
| TF-IDF de palavras + LinearSVC | 71,24% | 36/50 |
| LSTM + camadas densas | 29,90% | 16/50 |

O SVM acertou 7 de 8 em Contas Públicas e 3 de 9 em Atividade Econômica. Três notícias de atividade foram classificadas como inflação, inclusive a de confiança industrial (19). O modelo acertou os 9 casos de inflação, mas atribuiu esse tema a 14 notícias. O ID 23 ilustra a sobreposição de salários e inflação. Veja [erros](estatisticas/erros_svm.csv).

Depois da avaliação, treinamos com os 50 rótulos e usamos o SVM nas [13 previsões](previsoes.csv). A confiança é limitada pela amostra pequena e por uma única divisão em quatro partes. Não há gabarito para essas 13 notícias. A LSTM só auxilia a triagem. Discordância ou corpo com menos de 30 caracteres sinaliza revisão em 9 casos. A previsão de Atividade Econômica para o ID 47 é especialmente frágil. Com mais dados, repetiria a validação e mediria se a discordância realmente ajuda a localizar erros.

![Distribuição por origem e F1 por tema](estatisticas/analise.png)

O [script em R](analise.R) separa temas originais de previsões, confere IDs e gera tabelas por mês, fonte e classe, matrizes de confusão e [resumo](estatisticas/resumo.txt).

---

# Desafio Técnico — Estágio em Ciência de Dados
**FGV IBRE — Instituto Brasileiro de Economia**

---

## Contexto

O FGV IBRE produz indicadores econômicos de referência para o Brasil — como o IGP-M, o IPC e o ICC — e publica dezenas de notas técnicas por mês. Nesse volume de produção textual, a capacidade de **organizar, buscar e recuperar informação relevante** de forma eficiente é cada vez mais valiosa.

Neste desafio, você vai construir um **mini motor de busca semântico** e um **classificador de temas** aplicados a notícias econômicas. O objetivo não é implementar um sistema de produção, mas demonstrar que você sabe limpar dados textuais, aplicar modelos de linguagem, treinar e avaliar um modelo simples de machine learning e raciocinar sobre os resultados.

---

## Visão Geral

O desafio está dividido em **quatro etapas encadeadas**:

```
                                         ┌─→ [Etapa 2: Embeddings] ─→ [Etapa 3: Busca Semântica]
noticias_brutas.json → [Etapa 1: Limpeza] ┤
                                         └─→ [Etapa 4: Classificação de Temas]
```

Você deve entregar uma solução em Python, além de um `README` explicando suas decisões.

---

## Dados

O arquivo `dados/noticias_brutas.json` contém 63 notícias fictícias sobre a economia brasileira em 2024 (os números e eventos não são reais). Cada entrada tem a seguinte estrutura:

```json
{
  "id": 1,
  "titulo": "...",
  "texto": "texto bruto, como veio da fonte",
  "categoria": "...",
  "data": "YYYY-MM-DD",
  "fonte": "..."
}
```

O campo `texto` foi coletado de páginas web e **não está pronto para uso**: inspecione os dados com atenção antes de escrever qualquer código.

O campo `categoria` é o tema de cada notícia, mas **só está preenchido em parte delas** — nas demais vem como `null`. Ele será usado na Etapa 4.

---

## Etapa 1 — Limpeza e Tratamento de Texto

Transforme os textos brutos em texto limpo, pronto para ser usado nas etapas seguintes. Os dados tratados devem ser salvos localmente.

No seu `README`, descreva o que você encontrou nos dados e as decisões de tratamento que tomou.

---

## Etapa 2 — Geração de Embeddings

Utilize a biblioteca `sentence-transformers` para representar cada texto como um vetor numérico. No seu `README`, justifique o modelo escolhido. O projeto deve rodar na máquina de quem avalia, sem depender de APIs pagas ou chaves de acesso.

---

## Etapa 3 — Motor de Busca Semântico

Implemente uma busca que receba uma consulta em texto livre e retorne os **3 artigos mais relevantes** do corpus, com o respectivo score, com base em similaridade semântica. Valide seu motor com as queries abaixo:

```
"déficit fiscal e endividamento do governo"
"queda da atividade industrial"
"valorização do dólar e impacto nas exportações"
```

Teste também **uma query de sua escolha** e comente os resultados.

---

## Etapa 4 — Classificação de Temas

Parte do acervo está sem tema (`categoria: null`). Usando `scikit-learn`, construa um classificador que preveja a categoria dessas notícias a partir do texto, representado via **TF-IDF**. A escolha do modelo é sua.

Avalie o modelo de forma criteriosa antes de aplicá-lo, justificando suas escolhas de validação e de métricas, e analise onde ele erra.

Depois, salve as previsões para as notícias sem categoria em um arquivo `previsoes.csv` (ou `.json`) com as colunas `id` e `categoria_prevista`. Comente no `README` o que você achou desse resultado e o quanto confia nele.

Não esperamos acurácia altíssima — o conjunto é pequeno. O que importa é o método, a honestidade na avaliação e a qualidade da análise.

*Bônus (opcional):* explore outras formas de representar o texto.

---

## Entregáveis

Crie um repositório público no GitHub com a sua solução contendo:

- Código Python cobrindo as quatro etapas (organizado da forma que preferir)
- O arquivo de dados limpos gerado na Etapa 1
- Um arquivo de dependências (`requirements.txt` ou equivalente)
- O arquivo `previsoes.csv` (ou `.json`) gerado na Etapa 4
- Um `README.md` explicando suas decisões, como rodar o projeto, os resultados obtidos (saída das queries e métricas da classificação) e uma avaliação crítica: o que funcionou, o que não funcionou e o que você melhoraria com mais tempo

**A solução deve ser facilmente reproduzível:** qualquer pessoa deve conseguir clonar o repositório e executar o pipeline do zero sem dificuldades.

> **Não é necessário** incluir o arquivo de embeddings no repositório se ele for muito grande. Basta garantir que o script da Etapa 2 seja reproduzível.

---

## Instruções de Entrega

1. Crie um repositório **público** no GitHub com a sua solução
2. Certifique-se de que o repositório contém todos os entregáveis listados acima
3. Preencha o formulário de entrega com seu nome, e-mail e o link do repositório:

**👉 [Formulário de Entrega](https://forms.office.com/r/vuaGLA1qLy)**

**Prazo:** conforme comunicado no processo seletivo.

---

Boa sorte!
