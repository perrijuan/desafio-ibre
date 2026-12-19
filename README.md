# Laboratório FGV IBRE — Ubuntu LXQt

Repositório privado do desafio, com Docker Compose, código, dados fictícios e resultados. O ambiente gráfico atual é LXQt; `compose.mate.yaml` é a alternativa MATE. Os dados e scripts de diferentes versões estão em `workspace/Compartilhada/`, incluindo `IBRE-v4/`.

## Baixar e executar

Clone a branch `desafio-ibre` deste repositório privado com uma conta autorizada, entre na pasta clonada e execute os comandos abaixo. São necessários Docker Desktop com Compose, conexão à internet e espaço para imagens, dependências e modelos.

```bash
docker compose up -d --build --wait
docker compose exec -T webtop bash /workspace/Compartilhada/rodar-ibre.sh
```

O processamento gera arquivos em `workspace/Compartilhada/`; substitui resultados anteriores. O primeiro processamento baixa pesos públicos do PTT5. Os pesos grandes de modelos e os downloads do Chrome/ChromeDriver não estão no Git; não são necessários para o processamento básico. Os modelos da versão v4 são baixados do Hugging Face na primeira execução e requerem internet. Para reproduzir v4, instale suas dependências conforme `workspace/Compartilhada/IBRE-v4/README.md`; o pacote adicional `rank-bm25` não integra a imagem básica. O juiz local e os testes de navegador são opcionais e têm requisitos adicionais.

O volume Docker de perfil/cache não é um backup dos dados da máquina de origem. A pasta `workspace/` clonada contém os arquivos versionados; pesos e caches são obtidos novamente. Leia `workspace/Compartilhada/IBRE-v4/AVALIACAO.md` para a avaliação opcional.

Execute na pasta deste arquivo:

    docker compose up -d --build --wait
    docker compose ps

Se o usuário não tiver acesso ao socket Docker, use `sudo docker compose` nos comandos. O primeiro build baixa a imagem LinuxServer e as dependências de ciência de dados para CPU.

Abra https://127.0.0.1:3301/. O certificado é autoassinado; confirme que o endereço é o loopback. A porta não fica exposta à rede. Não publique este ambiente sem configurar autenticação e TLS adequados.

`workspace/` no host corresponde a `/workspace` no desktop. O volume nomeado mantém o perfil do usuário e o cache do Hugging Face em `/config`.

Teste rápido:

    docker compose exec -T --user abc webtop /opt/ibre/bin/python /workspace/smoke.py

Para baixar e testar também os pesos públicos do modelo fixado:

    docker compose exec -T --user abc webtop /opt/ibre/bin/python /workspace/smoke.py --embeddings

Esses testes não são a resolução do processo seletivo. O roteiro de implementação está em `relatorio-ibre.pdf`.

Para parar sem apagar dados: `docker compose stop`. Não use `down -v` se quiser manter o perfil e o cache.
