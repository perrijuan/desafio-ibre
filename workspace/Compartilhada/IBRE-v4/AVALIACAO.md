# Experimento opcional | 3 e 5 exemplos

## Protocolo

A mesma LLM local avalia cada par único de consulta e notícia. São quatro consultas, quatro métodos e três posições. As 48 posições contêm 22 pares distintos. Cada par recebe dois julgamentos, totalizando 44. Reutilizar o julgamento do par evita que o mesmo texto receba notas diferentes só por aparecer em outro método. O algoritmo de busca, a posição, o ID e a categoria ficam ocultos. A ordem é embaralhada com semente 42.

O Qwen2.5 3B recebe temperatura zero, semente 42 e um esquema JSON para nota e motivo. O prompt de 3 exemplos inclui resposta direta, texto sem relação e direção contrária. O de 5 mantém os três e acrescenta resposta parcial e uma paráfrase direta. São exemplos sintéticos, separados das consultas avaliadas. A comparação mede o efeito desses dois conjuntos específicos. Com cinco exemplos também muda a cobertura da escala. O grupo de 3 não tem demonstração de nota 2.

| Nota | Critério |
|---|---|
| 0 | Sem relação |
| 1 | Relação tangencial ou movimento oposto |
| 2 | Parte essencial da consulta |
| 3 | Resposta direta |

A chave de cache no DuckDB inclui consulta, ID, título, corpo, mensagens, parâmetros e digest do modelo. O arquivo juiz.csv exporta só os pares da rodada atual. O banco pode ser reconstruído pelo script e não é necessário para ler o painel.

## Métricas

- P@3 é a fração das três notícias com nota pelo menos 2.
- MRR@3 é a média do inverso da primeira posição relevante. Vale zero quando nenhuma das três é relevante.
- nDCG@3 usa ganho de 2 elevado à nota menos 1 e desconto logarítmico. O ideal usa os três maiores ganhos entre os pares julgados daquela consulta. Consultas sem ganho ideal são indefinidas e ficam fora da média de nDCG.
- A concordância simples conta quantas notas são idênticas nos dois prompts. Ela não comprova correção.
- Para conferir concordância humana, preencha a coluna nota_humana em humano.csv antes de consultar as notas da LLM. Rode Rscript metricas.R. O script calcula kappa com pesos quadráticos para cada prompt nos pares avaliados, desde que exista variação suficiente. Nunca preencha com a própria nota do modelo.

O conjunto de avaliação foi formado pelos próprios top 3. Não há julgamentos exaustivos das 61 notícias por consulta. Por isso não estimamos recall do acervo inteiro. Com quatro consultas, a comparação é descritiva. Não há base para declarar superioridade estatística.

## Execução no ambiente configurado

No PowerShell, na pasta deste arquivo, o Compose abaixo pressupõe a rede externa ibre-webtop_default já criada. O serviço Ollama não publica portas no Windows. Antes de baixar pesos, confira o espaço livre na unidade que armazena o disco virtual do Docker e na pasta do projeto.

```powershell
docker compose -f juiz.compose.yaml up -d
docker compose -f juiz.compose.yaml exec -T ollama ollama pull qwen2.5:3b
```

No terminal do Webtop, para executar o case, a análise estatística e a avaliação opcional, respectivamente

```bash
cd /workspace/Compartilhada/IBRE-v4
bash rodar.sh caso
bash rodar.sh estatisticas
bash rodar.sh juiz
```

O comando juiz chama o Ollama pelo nome de serviço, executa o R e atualiza painel.html. Para outro servidor local, defina OLLAMA_HOST incluindo o protocolo. O modelo deve estar instalado. A API local recebe as notícias. O Selenium é um teste separado de ponta a ponta da apresentação dos resultados.

## Teste com Selenium

No PowerShell da pasta, rode .\testar-painel.ps1. O teste usa Chrome Headless Shell e ChromeDriver 159.0.8154.112 já instalados no diretório D:\docker\ibre-local e Selenium 4.55.0. Não precisa de navegador gráfico nem de Selenium Grid. Os binários são externos ao ZIP. Em outro computador, instale selenium, baixe o par correspondente do [Chrome for Testing](https://googlechromelabs.github.io/chrome-for-testing/) e defina BROWSER_DIR como pasta que contém os diretórios chrome-headless-shell-win64 e chromedriver-win64. Em Linux, use os respectivos diretórios linux64 com suporte ao sandbox do navegador. Execute python selenium_local.py com o painel já gerado.

## Leitura

Abra respostas.html para as quatro respostas e painel.html para comparar os métodos. ranking.csv guarda os resultados anteriores ao juiz. juiz.csv contém as notas por par. por_consulta.csv e metricas_busca.csv contêm as métricas detalhadas e as médias. divergencias.csv mostra as justificativas que acompanharam notas diferentes. A classificação de tema e a nota de relevância respondem a perguntas diferentes. O juiz não altera previsoes.csv nem o ranking.