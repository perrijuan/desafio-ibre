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

DuckDB verifica campos obrigatórios, IDs, nulos e datas. BeautifulSoup remove scripts, cabeçalhos de publicação e rodapés, decodifica entidades e preserva o conteúdo editorial. Normalizamos Unicode e espaços sem retirar acentos, números ou percentuais. Polars verifica por regex se sobraram tags, entidades ou espaços repetidos. Veja [checks.csv](checks.csv) e [dados limpos](limpas.json).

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