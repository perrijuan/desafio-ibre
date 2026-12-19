# Experimento IBRE

No terminal do Webtop, rode `cd /workspace/desafio` e depois `python busca.py "sua consulta"`. Para executar em ambiente novo, instale com `python -m pip install -r requirements.txt`. O primeiro uso baixa os pesos públicos do PTT5 Small se não estiverem em ../ptt5. Testado em CPU. Para executar só os checks, use `python limpeza.py`.

DuckDB confere nulos, datas e IDs. BeautifulSoup remove scripts e elementos editoriais. Polars sinaliza resíduos de HTML, espaços, textos curtos e títulos repetidos em checks.csv. Mantemos todos os IDs. Os 13 nulos em categoria são esperados.

O PTT5 Small tem vocabulário em português e 60 milhões de parâmetros. Comparamos a média dos estados do encoder sem padding com o primeiro estado do decoder. A extração usa Transformers e o cosseno usa sentence-transformers.util. A busca híbrida calcula a média dos cossenos do encoder e do TF-IDF de caracteres. Consulte experimento.txt para IDs e scores. O decoder repete o artigo 63 em três consultas. A híbrida acerta a queda industrial no ID 48, mas traz expansão no ID 43. A busca por gasolina repete 9 e 52. Falta avaliar relevância com julgamentos humanos.

O classificador usa título e corpo. Quatro partições estratificadas agrupam títulos iguais. TF-IDF é ajustado dentro de cada treino. F1 macro sobre as previsões fora do treino dá o mesmo peso a cada classe. LinearSVC obteve 0,712 e LSTM com duas camadas densas sobre o encoder congelado obteve 0,299. Uma única divisão em quatro partes com 50 exemplos traz incerteza. A LSTM só sugere revisão por discordância. Não há rótulos para confirmar erros nos 13 casos de previsoes.csv. O texto do ID 47 é curto demais para confiar na previsão.
