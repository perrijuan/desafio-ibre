# Contexto Temporal com LSTM e Time-Aware LSTM (T-LSTM) na Classificação de Notícias Econômicas

Este documento detalha a fundamentação matemática, o desenho arquitetural, as referências acadêmicas e a validação experimental do módulo `src/lstm_temporal.py`, desenvolvido como estudo complementar ao desafio técnico de Ciência de Dados do **FGV IBRE**.

---

## 1. Motivação: por que estudar contexto temporal em notícias econômicas?

Classificadores de texto convencionais (como TF-IDF + LinearSVC ou embeddings estáticos + regressão logística) tratam cada notícia $x_t$ como uma observação independente e identicamente distribuída (i.i.d.). Em fluxos reais de imprensa econômica, porém, as matérias chegam como uma **sequência cronológica com intervalos irregulares** $\Delta t = t_i - t_{i-1}$:

- **Ciclos macroeconômicos e agenda de divulgações:** reuniões do Copom, divulgações mensais de IPCA/IGP-M/PNAD Contínua e períodos de estresse cambial geram ondas temáticas concentradas em janelas de poucos dias.
- **Irregularidade temporal:** pode haver múltiplas notícias no mesmo dia ($\Delta t = 0$) seguidas de intervalos de semanas sem publicação relevante sobre um tema ($\Delta t \gg 1$).
- **Desvanecimento do contexto:** uma notícia publicada ontem sobre juros tem muito mais chance de compartilhar contexto com a pauta de hoje do que uma notícia publicada há 20 dias.

O objetivo do experimento em `src/lstm_temporal.py` é responder empiricamente a duas perguntas:

1. Como adaptar uma **LSTM** para modelar sequências de notícias com **intervalos irregulares de tempo** sem vazamento futuro?
2. No acervo específico do desafio (63 notícias fictícias de 2024), o contexto temporal realmente agrega sinal preditivo quando comparado a classificadores estáticos sob validação estritamente causal?

---

## 2. Fundamentação Teórica e Referências

### 2.1 LSTM padrão e o portão de esquecimento

A arquitetura **Long Short-Term Memory** (Hochreiter & Schmidhuber, 1997) introduziu a célula de memória $c_t$ com fluxo aditivo de gradiente para superar o desvanecimento de gradientes em redes recorrentes. Posteriormente, Gers, Schmidhuber & Cummins (2000) adicionaram o **portão de esquecimento** (*forget gate* $f_t$), permitindo que a célula redefina seu estado em fluxos contínuos:

$$
\begin{aligned}
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) \\
 i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) \\
 o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) \\
\tilde{c}_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

**Limitação em fluxos de notícias:** a LSTM clássica assume implicitamente que o intervalo entre o passo $t-1$ e o passo $t$ é constante. Dois artigos separados por 0 dias e dois artigos separados por 21 dias sofrem exatamente a mesma dinâmica de transição.

### 2.2 Time-Aware LSTM (T-LSTM — Baytas et al., KDD 2017)

Para lidar com intervalos irregulares sem descartar a memória de longo prazo, adotamos a formulação da **Time-Aware LSTM (T-LSTM)** proposta por Baytas et al. (2017). Antes de aplicar os portões usuais da LSTM, o estado de célula anterior $c_{t-1}$ é decomposto em dois subespaços — memória de curto prazo $c_{t-1}^S$ e memória de longo prazo $c_{t-1}^T$ — e apenas o componente de curto prazo sofre decaimento em função do tempo decorrido $\Delta t$:

$$
\begin{aligned}
c_{t-1}^S &= \tanh(W_d c_{t-1} + b_d) \qquad &&\text{(componente de curto prazo)} \\
c_{t-1}^T &= c_{t-1} - c_{t-1}^S \qquad &&\text{(componente de longo prazo)} \\
\hat{c}_{t-1}^S &= g(\Delta t) \cdot c_{t-1}^S \qquad &&\text{(decaimento pelo intervalo em dias)} \\
c_{t-1}^* &= c_{t-1}^T + \hat{c}_{t-1}^S \qquad &&\text{(memória ajustada no tempo)}
\end{aligned}
$$

A função de decaimento monotonicamente decrescente utilizada em `src/lstm_temporal.py` é:

$$
g(\Delta t) = \frac{1}{\ln(e + \max(\Delta t, 0))}
$$

Com essa escolha:
- Quando $\Delta t = 0$ (notícias do mesmo dia), $g(0) = 1 / \ln(e) = 1,0$: a memória de curto prazo é integralmente preservada.
- Quando $\Delta t = 3$ dias (mediana do corpus), $g(3) \approx 0,574$.
- Quando $\Delta t = 21$ dias (máximo do corpus), $g(21) \approx 0,316$: o contexto imediato é atenuado sem apagar a memória estrutural de longo prazo $c_{t-1}^T$.

Por fim, a célula substitui $c_{t-1}$ por $c_{t-1}^*$ na atualização padrão: $c_t = f_t \odot c_{t-1}^* + i_t \odot \tilde{c}_t$.

### 2.3 Alternativas na literatura para sequências com tempo irregular

| Arquitetura | Referência | Mecanismo temporal | Quando preferir |
|---|---|---|---|
| **T-LSTM** | Baytas et al. (KDD 2017) | Decomposição de $c_{t-1}$ em curto/longo prazo + decaimento $g(\Delta t)$ | Fluxos irregulares com poucos eventos e necessidade de controle explícito do esquecimento (adotada aqui) |
| **Time-LSTM** | Zhu et al. (IJCAI 2017) | Portões de tempo específicos ($T_1, T_2$) modulando entrada e estado | Sequências longas de ações/recomendações com forte separação entre interesse imediato e histórico |
| **Phased LSTM** | Neil, Pfeiffer & Liu (NeurIPS 2016) | Portão oscilatório $k_t$ parametrizado por período $\tau$, fase $s$ e razão de abertura $r_{\text{on}}$ | Séries assíncronas muito longas ($> 1000$ passos) ou fusão de sensores/indicadores em frequências diferentes |

---

## 3. Arquitetura Implementada (`src/lstm_temporal.py`)

Para evitar sobreajuste em um acervo pequeno (50 notícias rotuladas; 48 únicas), o modelo foi desenhado com capacidade controlada e conexão residual da notícia atual:

1. **Representação de entrada:** embeddings congelados do `intfloat/multilingual-e5-small` (384 dimensões, prefixo `query:`, reutilizados de `indice/embeddings_e5.npz`).
2. **Ordenação determinística e janelas estritamente causais:** os documentos são ordenados por `(data, id)`. Para cada instante $t$, construímos uma janela de tamanho $W = 5$ contendo apenas $[t - W + 1, \dots, t]$ com seus intervalos $\Delta t_k = (\text{data}_k - \text{data}_{k-1})$ em dias (e $\Delta t_0 = 0$). A função `construir_janelas_causais` rejeita qualquer violação cronológica ($\Delta t < 0$).
3. **Projeção compacta (`self.proj`):** `Linear(384, 24) -> LayerNorm(24) -> Tanh -> Dropout(0.25)`.
4. **Recorrência (`TimeAwareLSTMCell`):** dimensão oculta `hidden_dim = 24`. A mesma classe suporta o modo `usar_decaimento_temporal=False` (forçando $\Delta t = 0$, o que reduz a célula à dinâmica sem decaimento temporal para ablação limpa).
5. **Cabeça de classificação com atalho residual:** concatena a projeção da notícia atual $x_t'$ com o estado oculto final $h_t$ (`Linear(48, 6)`), evitando que o contexto histórico sobrescreva o conteúdo da própria notícia.

---

## 4. Diagnóstico Temporal do Acervo FGV IBRE

Antes de treinar qualquer modelo recorrente, `diagnosticar_estrutura_temporal` mede se existe estrutura temporal explorável nos dados (`resultados/temporal_diagnostico.json`):

- **Período coberto:** `2024-03-20` a `2024-12-03` (amplitude de **258 dias**, 63 notícias).
- **Intervalos $\Delta t$ entre notícias consecutivas:** mínimo = `0` dias (`9` pares publicados no mesmo dia), mediana = `3,0` dias, média = `4,16` dias, máximo = `21` dias.
- **Autocorrelação temática (baseline aleatório para 6 classes balanceadas = `16,67%`):**
  - **50 notícias rotuladas (49 transições):** mesma classe no passo imediatamente anterior (lag-1) em **6/49 (`12,24%`)**; presente nos 3 artigos anteriores em **11/49 (`22,45%`)**.
  - **48 notícias rotuladas únicas (47 transições, removendo duplicatas do mesmo dia 9/52 e 32/55):** lag-1 cai para **4/47 (`8,51%`)**; presente nos 3 anteriores em **10/47 (`21,28%`)**.

**Diagnóstico prévio:** a persistência temática lag-1 nos 48 artigos únicos (`8,51%`) é **inferior ao acaso (`16,67%`)**. Como o acervo é fictício e balanceado artificialmente ao longo do ano, não há ondas temáticas fortes como em um noticiário econômico real. Isso já antecipa que qualquer modelo temporal precisa passar por um **teste de ablação rigoroso** para não confundir ganho de capacidade da rede neural com ganho temporal.

---

## 5. Validação Walk-Forward Causal e Ablação

Em problemas temporais, validação cruzada aleatória (`KFold`) vaza informação do futuro para o passado. Por isso, `executar_experimento_temporal` aplica **validação walk-forward expansiva** sobre os 48 artigos rotulados únicos em ordem cronológica, avaliando **24 previsões futuras** em 3 blocos sequenciais de 8 notícias:

- **Bloco 1:** treino `0..23` (24 artigos) $\rightarrow$ teste `24..31` (`2024-08-30` a `2024-09-30`)
- **Bloco 2:** treino `0..31` (32 artigos) $\rightarrow$ teste `32..39` (`2024-10-07` a `2024-10-28`)
- **Bloco 3:** treino `0..39` (40 artigos) $\rightarrow$ teste `40..47` (`2024-10-30` a `2024-11-18`)

Para isolar o efeito real do histórico temporal, incluímos a **`Ablacao_Janela1_E5`**: exatamente a mesma arquitetura neural, otimizador (`AdamW`, 80 épocas) e sementes, mas com **janela = 1** (vendo apenas a notícia atual, sem nenhum histórico anterior).

### Resultados consolidados (24 notícias futuras — `resultados/temporal_comparacao.csv`)

| Modelo | Janela | Usa $\Delta t$ | Acertos | Acurácia | F1 Macro |
|---|---:|:---:|---:|---:|---:|
| `LSTM_Padrao_Temporal` | 5 | Não | 19/24 | 79,17% | **79,38%** |
| `TLSTM_Temporal` | 5 | Sim | 18/24 | 75,00% | 75,69% |
| `Ablacao_Janela1_E5` (sem histórico) | 1 | Não | 18/24 | 75,00% | 74,84% |
| `LinearSVC_Estatico_TFIDF` (`char_wb` 3–5) | 1 | Não | 17/24 | 70,83% | 70,28% |
| `LinearSVC_Estatico_E5` | 1 | Não | 16/24 | 66,67% | 65,99% |

### Desempenho por bloco temporal (`resultados/temporal_blocos.csv`)

| Bloco (período de teste) | `TLSTM_Temporal` | `LSTM_Padrao_Temporal` | `Ablacao_Janela1_E5` | `LinearSVC_E5` | `LinearSVC_TFIDF` |
|---|---:|---:|---:|---:|---:|
| Bloco 1 (`2024-08-30..2024-09-30`) | 0,7333 | 0,8667 | 0,8667 | 0,7000 | **1,0000** |
| Bloco 2 (`2024-10-07..2024-10-28`) | **0,7778** | **0,7778** | 0,6111 | 0,6111 | 0,5833 |
| Bloco 3 (`2024-10-30..2024-11-18`) | 0,7778 | 0,7778 | **0,8056** | 0,6389 | 0,5111 |

---

## 6. Leitura Crítica e Decisão de Engenharia

1. **O que a ablação provou:** olhar apenas `TLSTM_Temporal` (`75,69%`) contra `LinearSVC_Estatico_E5` (`65,99%`) levaria à conclusão equivocada de que o contexto temporal trouxe +9,7 pontos percentuais. Quando comparamos com `Ablacao_Janela1_E5` (`74,84%`, mesmos 18/24 acertos da T-LSTM), fica claro que **quase todo o ganho veio da camada de projeção não linear (`LayerNorm + Tanh + Dropout`) sobre os embeddings E5** quando treinada com poucos exemplos (24–40 artigos), e não da dependência sequencial entre matérias.
2. **Consistência com o diagnóstico:** a diferença entre `LSTM_Padrao_Temporal` (19/24) e `Ablacao_Janela1_E5` (18/24) é de apenas **1 artigo** em 24 — totalmente compatível com a autocorrelação lag-1 de `8,51%` medida antes da modelagem.
3. **Por que o classificador principal continua sendo TF-IDF + LinearSVC:** além de atender diretamente ao requisito da Etapa 4 do desafio, ele é determinístico, interpretável, não depende da ordem de chegada das notícias sem rótulo e alcança `86,12%` de F1 macro em 4 folds (`80,66% ± 3,28%` em 30 sementes).
4. **Onde a T-LSTM faz sentido em produção no FGV IBRE:**
   - **Acervos reais de maior volume** (centenas ou milhares de notas/notícias por ano), onde eventos macroeconômicos de fato criam clusters temporais (ex.: semana do Copom, divulgação sequencial de IGP-M/IPCA/INCC, choques cambiais).
   - **Fusão texto + séries econômicas:** combinar o embedding da notícia $x_t$ com variações recentes de indicadores (Selic, câmbio, IPCA) como variáveis exógenas na entrada da célula T-LSTM.
   - **Detecção de mudança de regime / sentimento temporal:** acompanhar a evolução do tom das notas ao longo de um ciclo monetário, onde a história recente realmente altera a interpretação de uma manchete curta.

---

## 7. Referências Bibliográficas

1. **Hochreiter, S., & Schmidhuber, J. (1997).** *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780. <https://doi.org/10.1162/neco.1997.9.8.1735>
2. **Gers, F. A., Schmidhuber, J., & Cummins, F. (2000).** *Learning to Forget: Continual Prediction with LSTM*. Neural Computation, 12(10), 2451–2471. <https://doi.org/10.1162/089976600300015015>
3. **Baytas, I. M., Xiao, C., Zhang, X., Wang, F., Jain, A. K., & Zhou, J. (2017).** *Patient Subtyping via Time-Aware LSTM Networks*. Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '17), 65–74. <https://doi.org/10.1145/3097983.3097997>
4. **Zhu, Y., Li, H., Liao, Y., Wang, B., Guan, Z., Liu, H., & Cai, D. (2017).** *What to Do Next: Modeling User Behaviors by Time-LSTM*. Proceedings of the 26th International Joint Conference on Artificial Intelligence (IJCAI '17), 3602–3608. <https://doi.org/10.24963/ijcai.2017/504>
5. **Neil, D., Pfeiffer, M., & Liu, S.-C. (2016).** *Phased LSTM: Accelerating Recurrent Network Training for Long or Event-based Sequences*. Advances in Neural Information Processing Systems 29 (NeurIPS 2016), 3882–3890. <https://papers.nips.cc/paper/6310-phased-lstm-accelerating-recurrent-network-training-for-long-or-event-based-sequences>
