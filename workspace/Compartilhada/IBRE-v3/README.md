# IBRE V3 | Triagem de notícias por tema

Abra [o diagrama de sequência UML](diagrama.html) ou [o SVG](fluxo.svg). O [Mermaid editável](fluxo.mmd) descreve o caminho da classificação. A busca PTT5 e o painel em R da V2 continuam separados. Esta triagem avalia o tema atribuído a cada notícia. Ela não mede relevância para uma consulta.

No Webtop com as dependências instaladas, execute o fluxo completo com o primeiro comando ou só o MLP sobre as saídas da V2 com o segundo.

```bash
bash /workspace/Compartilhada/IBRE-v3/rodar-v3.sh
python /workspace/Compartilhada/IBRE-v3/filtro_mlp.py
```

## Escolha do modelo

A entrada é TF-IDF de título e corpo. Uma camada oculta de 16 neurônios ReLU alimenta seis saídas softmax. Usamos L-BFGS, regularização L2 com alpha 0,1 e inicialização fixa 42. Uma camada pequena limita o custo. Com 50 notícias rotuladas, os pesos ainda podem se ajustar demais ao vocabulário. O MLP não recebe rótulos de erro. A fila usa a saída da classe indicada pelo SVM em ordem crescente, mesmo quando os dois classificadores concordam. O escore não é uma probabilidade calibrada de acerto.

## O filtro encontra mais erros?

Cada uma das 30 divisões agrupa títulos iguais em quatro partições e ajusta o TF-IDF apenas no treino. Em cada divisão, ordenamos as 50 previsões fora do treino e contamos os erros do SVM entre os 10 primeiros casos. Comparamos ao menor intervalo entre os dois maiores escores do SVM. Unir escores de partições diferentes pressupõe escalas comparáveis. Não há teste externo.

| Método de priorização | Erros encontrados por 10 revisões, em média |
|---|---:|
| Aleatório, expectativa para 12,7 erros em 50 | 2,54 |
| Menor margem do SVM | 5,93 |
| Menor apoio do MLP à classe do SVM | 6,40 |

O MLP venceu em 15 divisões, empatou em 10 e perdeu em 5. A vantagem média de 0,47 erro por 10 revisões é exploratória. As mesmas notícias aparecem nas 30 divisões. O F1 macro médio foi 74,33% para SVM e 73,77% para MLP. Mantemos o SVM como classificador principal.

## Como usar a fila

[fila_mlp.csv](fila_mlp.csv) preserva os 13 IDs. O orçamento inicial de três revisões aproxima os 20% do experimento. Corpos com menos de 30 caracteres sempre recebem alerta. Nenhum texto rotulado era tão curto, então a regra é uma precaução editorial. A categoria continua em previsoes.csv. Priorize 47, 31 e 4. A classificação real desses artigos é desconhecida.

[Comparação por divisão](comparacao_mlp.csv) · [Validação da semente 42](validacao_mlp.csv) · [Código Python](filtro_mlp.py)

## Referências de projeto

- [Classificação de documentos com atributos esparsos](https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html) orientou o uso de TF-IDF e a comparação com um classificador linear.
- [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html) documenta o otimizador e a arquitetura.
- [SelectiveNet, Geifman e El-Yaniv, 2019](https://proceedings.mlr.press/v97/geifman19a.html) motivou a avaliação da triagem sob orçamento limitado. Aqui a regra é aplicada após o treino, sem reproduzir a arquitetura SelectiveNet.

## Histórico da análise V2
# IBRE | Revisão da execução de 19/12 às 14h38

Abra painel.html no navegador. A pasta original contém os arquivos da execução auditada. Para reproduzir no Webtop configurado, execute `bash /workspace/Compartilhada/IBRE-v3/rodar-v2.sh`. Na primeira execução sem cache local, o PTT5 é baixado do Hugging Face. Para aproveitar o cache do Webtop, use a pasta /workspace/ptt5. Python 3.14, requirements.txt, R e jsonlite são necessários.

O painel registra a interpretação desta execução. Com outros dados ou modelos, revise os comentários, consultas e valores narrados antes de divulgar. O código testa a correspondência dos IDs e exige que os textos corrigidos preservem o conteúdo após os prefixos. Os originais ficam intactos. A primeira divisão usa a semente 42. Consulte execucao.txt para os resultados do encoder, decoder, busca híbrida e busca com títulos distintos. Os modelos são exploratórios e a relevância foi examinada qualitativamente.
