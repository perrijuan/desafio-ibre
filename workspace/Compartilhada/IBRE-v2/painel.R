ler <- function(f) read.csv(paste0(f,".csv"),fileEncoding="UTF-8")
z <- ler("repeticoes")
a <- subset(z,versao=="original")
b <- subset(z,versao=="corrigida")
stopifnot(all(a$semente==b$semente))
print(summary(b$f1-a$f1))
print(sum(b$f1>a$f1))
e <- ler("estabilidade")
e <- e[order(e$votos),]
fmt <- function(x) sprintf("%.1f%%",100*x)
html <- function(...) cat(...,sep="")
sink("painel.html")
html('<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>IBRE · Auditoria</title>
<style>body{background:#eff3f6;color:#183346;font:16px/1.55 system-ui;margin:0}main{max-width:1050px;margin:auto;padding:3vw}header,section{padding:26px 4%;border-radius:16px;margin:16px 0;background:white;overflow:auto}header{background:#123047;color:white}h1{font-size:clamp(28px,4vw,44px);line-height:1.15;margin:18px 0}h2{margin:0 0 14px;font-size:23px}small{letter-spacing:2px;font-weight:bold;color:#7fe0d2}b,a{color:#067369}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;padding:10px;border-bottom:1px solid #dae4ea}th{background:#edf6f7}td:first-child{font-weight:bold}i{display:block;height:7px;background:#098675;border-radius:4px}button{padding:9px 13px;border-radius:7px;border:1px solid #087666;background:white;color:#087666;cursor:pointer}details{margin:15px 0}summary{cursor:pointer;font-weight:bold}p{max-width:85ch}svg{min-width:560px}img{width:100%}</style><main>
<header><small>IBRE &nbsp; / &nbsp; AUDITORIA DO ACERVO FICTÍCIO</small><h1>Uma previsão mudou após a limpeza</h1>63 notícias &nbsp; · &nbsp; 50 rotuladas &nbsp; · &nbsp; 13 previstas &nbsp; · &nbsp; 30 divisões de validação</header>
<section><h2>01 &nbsp; O que mudou nos dados</h2><p>Os testes originais passaram mesmo com datas e créditos editoriais no início de 36 textos. Sete formatos foram tratados. Conferimos os IDs e metadados contra o JSON bruto e verificamos que o restante de cada corpo foi preservado.</p>
<p>O ID 47 passou de Atividade Econômica para Setor Externo e Câmbio. O corpo contém apenas “Dólar.”. A mudança veio do ajuste do modelo aos outros textos. O ID 47 continua sem informação suficiente para confirmar o tema.</p><a href="cabecalhos.csv">Ver os 36 trechos removidos</a></section>
<section><h2>02 &nbsp; Quanto o resultado depende da divisão?</h2><table><tr><th>TF-IDF + SVM</th><th>Primeira divisão</th><th>Mediana</th><th>Percentis 10 a 90</th></tr>')
for (k in list(a,b)) html('<tr><td>',k$versao[1],'</td><td>',fmt(k$f1[1]),'</td><td>',fmt(median(k$f1)),'</td><td>',fmt(quantile(k$f1,.1)),' a ',fmt(quantile(k$f1,.9)),'</td></tr>')
html('</table><p>F1 macro nas mesmas 30 divisões. Cada posição compara uma divisão antes e depois da correção. <b>Verde indica a versão corrigida</b> e cinza, a original.</p><svg viewBox="0 0 940 240" width="100%">')
y <- function(x) 210-180*(x-.55)/.35
for (k in seq(.55,.90,.05)) html('<text x="0" y="',y(k)+5,'" font-size="13">',round(k*100),'%</text><path d="M45 ',y(k),'h890" stroke="#e1e9ee"/>')
for(j in 1:nrow(a)){
 x <- 35+29*j
 html('<g><title>Divisão ',j,' · ',fmt(a$f1[j]),' · ',fmt(b$f1[j]),'</title><path d="M',x,' ',y(a$f1[j]),' V',y(b$f1[j]),'" stroke="#a3b4be" stroke-width="2"/><circle cx="',x,'" cy="',y(a$f1[j]),'" r="4" fill="#8696a3"/><circle cx="',x,'" cy="',y(b$f1[j]),'" r="5" fill="#087666"/><text x="',x,'" y="232" text-anchor="middle" font-size="12">',j,'</text></g>')
}
html('</svg><p>A versão corrigida superou a anterior em ',sum(b$f1>a$f1),' das 30 divisões. As amostras se sobrepõem. A faixa descreve variação entre divisões, sem estabelecer superioridade ou um intervalo de confiança.</p>
<details><summary>Como calculamos</summary>Quatro partições estratificadas por divisão, sementes 42 a 71. Títulos iguais ficam juntos. O vocabulário é ajustado em cada treino. O F1 macro é a média dos seis F1 por classe, calculados com todas as previsões fora do treino em cada divisão. A LSTM foi avaliada somente na primeira divisão.</details></section>
<section><h2>03 &nbsp; Qual notícia revisar primeiro?</h2><p>Comece pelo ID 31. Só 68 de 120 ajustes repetiram a previsão final. O ID 33 também merece leitura, mesmo com concordância dos modelos. O número de votos mede estabilidade ao variar o treino, sem estimar a probabilidade de acerto.</p>
<button onclick="document.querySelectorAll(&quot;.estavel&quot;).forEach(r=>r.hidden=!r.hidden)">Ocultar ou mostrar casos com 100 votos ou mais</button>
<table><tr><th>ID</th><th>Notícia</th><th>Previsão final</th><th>Votos</th><th>Outra classe mais frequente</th></tr>')
for(j in 1:nrow(e)) html('<tr class="',if(e$votos[j]>=100)"estavel" else "rever",'"><td>',e$id[j],'</td><td>',e$titulo[j],'</td><td>',e$prevista[j],'</td><td style="min-width:85px">',e$votos[j],'/120<i style="width:',fmt(e$votos[j]/120),'"></i></td><td>',e$alternativa[j],'</td></tr>')
html('</table></section><section><h2>04 &nbsp; A LSTM ajuda na revisão?</h2><p>Na execução original, revisar as 31 divergências encontraria 9 dos 14 erros do SVM. A taxa de erro nos casos sinalizados foi 29%, perto dos 28% do conjunto inteiro. Após a limpeza, revisar 29 divergências encontraria 11 dos 15 erros. Quatro erros passariam despercebidos. São poucos exemplos para adotar a discordância como critério único.</p><img src="estatisticas/analise.png" alt="Distribuição dos temas e F1 por classe"><p>Atividade Econômica teve 2 acertos em 9. Três casos foram confundidos com Inflação. <a href="estatisticas/erros_svm.csv">Inspecionar os 15 erros</a></p></section>
<section><h2>05 &nbsp; O que a busca ainda erra</h2><p>A busca híbrida combina os cossenos do encoder PTT5 e do TF-IDF de caracteres em pesos iguais. A tabela mostra os três IDs após agrupar títulos repetidos. A leitura é qualitativa.</p><table><tr><th>Consulta</th><th>IDs</th><th>Leitura crítica</th></tr>
<tr><td>Déficit e dívida</td><td>57, 40, 54</td><td>O 40 aborda déficit. O 54 trata de superávit e o 60, sobre dívida, saiu dos três primeiros.</td></tr>
<tr><td>Queda industrial</td><td>48, 43, 38</td><td>O 48 é direto. O 43 fala em expansão, sentido oposto.</td></tr>
<tr><td>Dólar e exportações</td><td>18, 6, 22</td><td>Os temas aparecem separadamente. A relação entre eles precisa ser conferida no corpo.</td></tr>
<tr><td>Preço da gasolina</td><td>52, 17, 42</td><td>A repetição do 9 foi evitada. O 17 trata de previdência e ilustra a baixa relevância das posições seguintes.</td></tr></table><p><a href="execucao.txt">Títulos e pontuações</a> · <a href="original/execucao.txt">Execução original</a></p></section></main></html>')
sink()
