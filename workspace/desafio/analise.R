options(encoding="UTF-8")
d <- jsonlite::fromJSON("dados/limpas.json")
ler <- function(x) read.csv(paste0(x,".csv"), fileEncoding="UTF-8", stringsAsFactors=FALSE)
p <- ler("previsoes")
v <- ler("validacao")
r <- ler("revisao")
sem <- is.na(d$categoria)
stopifnot(!anyDuplicated(d$id), !anyDuplicated(v$id), !anyDuplicated(p$id),
          !anyDuplicated(r$id), setequal(p$id,d$id[sem]), setequal(v$id,d$id[!sem]),
          setequal(p$id,r$id),all(v$real==d$categoria[match(v$id,d$id)]),
          all(p$categoria_prevista==r$categoria_prevista[match(p$id,r$id)]))
dir.create("estatisticas",showWarnings=FALSE)
salvar <- function(x,n) write.csv(x,file.path("estatisticas",paste0(n,".csv")),row.names=FALSE)
classes <- sort(unique(v$real))
stopifnot(all(c(v$svm,v$lstm,p$categoria_prevista) %in% classes))
contar <- function(x) as.integer(table(factor(x,levels=classes)))
temas <- data.frame(tema=classes,observadas=contar(v$real),previstas=contar(p$categoria_prevista))
salvar(temas,"temas")
palavras <- lengths(strsplit(trimws(d$texto),"[[:space:]]+"))
mes <- substr(d$data,1,7)
salvar(as.data.frame(table(mes,origem=ifelse(sem,"sem tema","rotulada"))),"meses")
salvar(as.data.frame(table(fonte=d$fonte)),"fontes")
salvar(data.frame(id=d$id,palavras,mes,origem=ifelse(sem,"prevista","original")),"acervo")
avaliar <- function(m){
  cm <- table(real=factor(v$real,classes),prevista=factor(v[[m]],classes))
  salvar(data.frame(tema=classes,as.data.frame.matrix(cm),check.names=FALSE),paste0("confusao_",m))
  tp <- diag(cm)
  data.frame(modelo=m,tema=classes,n=rowSums(cm),precisao=tp/pmax(1,colSums(cm)),
             revocacao=tp/rowSums(cm),f1=2*tp/(rowSums(cm)+colSums(cm)))
}
metricas <- rbind(avaliar("svm"),avaliar("lstm"))
salvar(metricas,"metricas")
erros <- v[v$real!=v$svm,]
erros$titulo <- d$titulo[match(erros$id,d$id)]
salvar(erros,"erros_svm")
resumo <- capture.output({
  cat("Acervo fictício do IBRE | Estatísticas descritivas\n")
  cat(nrow(d),"notícias,",length(unique(d$titulo)),"títulos distintos,",sum(sem),"sem categoria original.\n")
  cat("Palavras por corpo de notícia, incluindo republicações\n")
  print(summary(palavras))
  print(temas,row.names=FALSE)
  cat("Validação agrupada em quatro partes. F1 macro e acurácia\n")
  for(m in c("svm","lstm")) cat(m,round(mean(metricas$f1[metricas$modelo==m]),4),mean(v[[m]]==v$real),"\n")
  print(metricas,digits=3,row.names=FALSE)
  cat(sum(as.logical(r$revisar)),"previsões para revisão em",nrow(p),". A sinalização não comprova erro.\n")
})
writeLines(resumo,"estatisticas/resumo.txt")
writeLines(resumo)
png("estatisticas/analise.png",width=1700,height=1080,res=150)
par(mfrow=c(2,1),mar=c(3,12,3,2),las=1,col.main="#142E45",cex.axis=.88)
cores <- c("#087666","#3261AC")
barras <- function(a,b,titulo,lim,legenda){
  barplot(rbind(a,b),names.arg=classes,horiz=TRUE,beside=TRUE,col=cores,
          border=NA,xlim=c(0,lim),main=titulo,cex.names=.85)
  legend("bottomright",legenda,fill=cores,bty="n",cex=.8)
}
barras(temas$observadas,temas$previstas,"Notícias por tema e origem do rótulo",14,c("Original","Previsão"))
barras(metricas$f1[metricas$modelo=="svm"],metricas$f1[metricas$modelo=="lstm"],
       "F1 por tema nas 50 notícias rotuladas",1.35,c("SVM","LSTM"))
invisible(dev.off())