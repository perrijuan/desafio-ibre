r <- read.csv("ranking.csv")
j <- read.csv("juiz.csv")
key <- c("consulta","id")
pares <- unique(r[key])
stopifnot(!anyDuplicated(j[c(key,"shots")]), all(j$nota %in% 0:3),nrow(j)==2*nrow(pares))
comp <- merge(subset(j,shots==3),subset(j,shots==5),by=key)
stopifnot(nrow(comp)==nrow(pares),nrow(merge(comp,pares,by=key))==nrow(pares))
write.csv(comp[comp$nota.x!=comp$nota.y,c(key,"nota.x","nota.y","motivo.x","motivo.y")],"divergencias.csv",row.names=FALSE)
cat("Acordo entre prompts",sum(comp$nota.x==comp$nota.y),"de",nrow(comp),"pares\n")
a <- merge(r,j,by=key)
stopifnot(nrow(a)==2*nrow(r))
dcg <- function(z) sum((2^z-1)/log2(seq_along(z)+1))
tab <- do.call(rbind,lapply(split(a,list(a$consulta,a$shots,a$metodo)),function(x){
 x <- x[order(x$posicao),]
 stopifnot(nrow(x)==3,all(x$posicao==1:3))
 pool <- j$nota[j$consulta==x$consulta[1]&j$shots==x$shots[1]]
 ideal <- dcg(head(sort(pool,decreasing=TRUE),3))
 ranks <- which(x$nota>=2)
 data.frame(consulta=x$consulta[1],shots=x$shots[1],metodo=x$metodo[1],P3=length(ranks)/3,
  RR3=if(length(ranks))1/min(ranks) else 0,NDCG3=if(ideal>0)dcg(x$nota)/ideal else NA_real_)
}))
write.csv(tab,"por_consulta.csv",row.names=FALSE)
m <- aggregate(tab[c("P3","RR3","NDCG3")],tab[c("shots","metodo")],function(z) mean(z,na.rm=TRUE))
names(m)[4] <- "MRR3"
write.csv(m,"metricas_busca.csv",row.names=FALSE)
print(m)
h <- read.csv("humano.csv")
stopifnot(!anyDuplicated(h[key]))
for(n in c(3,5)){
 x <- merge(subset(j,shots==n),h,by=key)
 x <- x[!is.na(x$nota_humana),]
 if(nrow(x)>1){
  stopifnot(all(x$nota_humana %in% 0:3))
  p <- table(factor(x$nota,0:3),factor(x$nota_humana,0:3))/nrow(x)
  w <- outer(0:3,0:3,"-")^2
  den <- sum(w*outer(rowSums(p),colSums(p)))
  cat("Kappa quadrático humano",n,"shots",nrow(x),"pares",if(den>0)1-sum(w*p)/den else NA_real_,"\n")
 }
}