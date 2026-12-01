# Detecção inteligente de falhas em redes de sensores hidrológicos com aprendizado não supervisionado

**Estudo aplicado à Região Hidrográfica do Guaíba, com telemetria da Defesa Civil RS**

Trabalho final — Internet das Coisas e Aplicações de IA (Big Data)

Autoria: Abner Nunes Netto, Luiza Piroli Haas, Pedro Correa de Azevedo e Vinicius Lima da Silva · Repositório: https://github.com/luhaas/iot-hidrologia-guaiba

---

## Resumo

Dados de sensores só sustentam decisões se o sensor e o enlace de comunicação forem confiáveis. Este trabalho avalia se algoritmos **não supervisionados** (Isolation Forest, Local Outlier Factor e Autoencoder) conseguem identificar falhas em sensores de nível de rio, sem rótulos históricos de defeito. Usamos **telemetria real de 12 estações** da Rede Hidrometeorológica da Defesa Civil RS (leituras a cada 5 min, ~85 dias, 6 bacias da Região Hidrográfica do Guaíba). Como não há falhas rotuladas, a validação combina **falhas sintéticas injetadas apenas no período de teste** (spike, valor congelado, drift, ruído e ausência) com uma análise de anomalias nos dados reais. A solução inclui um pipeline de **streaming MQTT** (publicador → broker → detector online) e um dashboard em Streamlit.

Principais resultados: (i) spikes são detectados de forma consistente (recall por evento de 88–98%); (ii) ruído é detectado razoavelmente (49–88%); (iii) drift e valor congelado são difíceis (recall por evento de 24–65% e 18–56%), com muitos falsos positivos; (iv) o PR-AUC médio dos modelos (0,23–0,28) é cerca de 2 a 2,6 vezes o de um classificador aleatório (0,106), ou seja, a abordagem tem sinal, mas está longe de ser uma solução pronta para operação; (v) a análise dos dados revelou falhas reais de sensor e de comunicação, entre elas um valor sentinela de _datalogger_ (INT32_MAX/100) e uma lacuna real de 79,6 h.

---

## 1. Contextualização

### 1.1 Problema

Estações hidrológicas medem nível, vazão e chuva e transmitem os dados por telemetria. A utilidade dessas séries depende da confiabilidade do sensor, da transmissão e do armazenamento. Falhas como **valores congelados**, **picos espúrios**, **desvios graduais (drift)**, **ruído excessivo** e **interrupções de comunicação** comprometem análises e decisões baseadas nas medições. Em redes com dezenas de estações, a inspeção manual não escala, e historicamente **não existem rótulos completos** indicando quando um sensor falhou.

**Pergunta de pesquisa:** como técnicas de aprendizado não supervisionado podem identificar falhas e comportamentos anormais em dados de redes de monitoramento hidrológico da Região Hidrográfica do Guaíba?

### 1.2 Justificativa e relevância

A Região Hidrográfica do Guaíba concentra bacias e corpos hídricos relevantes para o Rio Grande do Sul e está sujeita a eventos hidrológicos extremos. A qualidade das medições é essencial para o acompanhamento ambiental e para a operação de sistemas de monitoramento e alerta. Os dados públicos e abertos da Defesa Civil RS permitem estudar o problema **sem adquirir hardware**, usando estações reais como camada de sensoriamento IoT.

A solução **não prevê enchentes nem substitui sistemas oficiais de alerta**. O foco é a *qualidade da medição*: apontar leituras suspeitas para que uma pessoa avalie.

### 1.3 Objetivos

**Geral:** desenvolver e avaliar uma solução de Machine Learning que detecte falhas e anomalias em dados de sensores hidrológicos do Guaíba, usando dados públicos.

**Específicos:** (1) integrar dados públicos de telemetria; (2) analisar sua qualidade e comportamento temporal; (3) detectar falhas de sensor; (4) comparar algoritmos de detecção de anomalias; (5) avaliar o efeito de variáveis temporais, de chuva e de correlação entre estações; (6) disponibilizar visualização e detecção em tempo real.

### 1.4 Diferenças em relação à proposta inicial

A proposta previa ANA, SEMA/RS, SGB e Defesa Civil, PostgreSQL e MQTT como trabalho futuro. Na implementação:

| Proposta | Implementado | Motivo |
|---|---|---|
| ANA, SEMA, SGB + Defesa Civil | **Só Defesa Civil RS** | Única fonte com telemetria de 5 min, API estruturada e estações com identificador, coordenadas e bacia; as séries convencionais da ANA/SEMA têm frequência diária e não são telemetria IoT |
| 5–10 estações | 12 estações | Cobertura de 6 bacias |
| MQTT como trabalho futuro | **MQTT no escopo** | Dá ao projeto o fluxo IoT completo (sensor → broker → detecção online) |
| PostgreSQL | Parquet | Suficiente para o volume; menos infraestrutura |
| Autoencoder em PyTorch | Autoencoder denso em scikit-learn (`MLPRegressor`) | Simplicidade; mesma ideia (erro de reconstrução) |

---

## 2. Arquitetura e metodologia

### 2.1 Arquitetura

```mermaid
flowchart LR
    A["Defesa Civil RS<br/>API GraphQL (5 min)"] --> B["Ingestão<br/>cache em data/raw"]
    B --> C["Limpeza + Parquet<br/>grade de 5 min, sem imputação"]
    C --> D["Atributos causais<br/>+ referência entre estações"]
    D --> E["Isolation Forest · LOF · Autoencoder"]
    F["Injeção de falhas<br/>(somente no teste)"] --> E
    E --> G["Métricas e ablações"]
    C --> P["Publicador MQTT<br/>(replay da telemetria)"] --> M(("Mosquitto")) --> S["Assinante<br/>detector online"]
    S --> H["Dashboard Streamlit"]
    G --> H
```

| Camada | Tecnologia | Responsabilidade |
|---|---|---|
| Sensoriamento | Estações da Defesa Civil RS (nível do rio, chuva) | Fonte real de telemetria |
| Ingestão | Python, `requests`, GraphQL | Baixar histórico respeitando o limite da API |
| Processamento | pandas, NumPy, Parquet | Padronizar, preservar lacunas, gerar atributos |
| Mensageria | MQTT (Mosquitto em Docker, `paho-mqtt`) | Transportar leituras e alertas |
| IA | scikit-learn (Isolation Forest, LOF, MLP-Autoencoder) | Pontuar anomalias |
| Visualização | Streamlit, Plotly | Mapa, séries, métricas, tempo real |

### 2.2 Dados

**Fonte:** API GraphQL da Rede Hidrometeorológica da Defesa Civil RS. Duas consultas fixas (`tags_data`, estado atual de todas as estações, e `historic`, série de uma estação) e **histórico limitado a 3 meses**. A documentação cita 120 requisições/min por IP, mas na prática o limite observado foi de **15 requisições/min**; o cliente espaça as chamadas e espera o tempo informado pela API quando recebe `TOO_MANY_REQUESTS`.

**Seleção:** das 130 estações da rede, 64 pertencem a bacias da Região Hidrográfica do Guaíba e têm sensor de nível. Foram baixadas 12, de 6 bacias:

| Estação | Local | Bacia |
|---|---|---|
| DCRS-00001 | Igrejinha | Sinos |
| DCRS-00070 | São Leopoldo | Sinos |
| DCRS-00119 | Esteio | Sinos |
| DCRS-00012 | Montenegro | Rio Caí |
| DCRS-00069 | Bom Princípio | Rio Caí |
| DCRS-00044 | Viamão – Itapuã | Lago Guaíba |
| DCRS-00054 | Barra do Ribeiro | Lago Guaíba |
| DCRS-00076 | Eldorado do Sul | Lago Guaíba |
| DCRS-00032 | Charqueadas | Baixo Jacuí |
| DCRS-00093 | São Jerônimo | Baixo Jacuí |
| DCRS-00120 | Gravataí | Rio Gravataí |
| DCRS-00104 | Arroio do Meio/Lajeado | Taquari-Antas |

**Período:** 2026-09-05 15:10 a 2026-11-28 15:05 (24.192 passos de 5 min por estação). **Variáveis:** nível do rio (principal) e chuva por bloco de 5 min (complementar).

**Limpeza:** grade fixa de 5 min; duplicatas removidas; **lacunas não são imputadas** (ausência de leitura é informação sobre o enlace, não uma leitura incorreta); valores fisicamente implausíveis (nível fora de [−50; 2000] m ou chuva fora de [0; 200] mm/5 min) viram ausência e são contabilizados.

### 2.3 Metodologia de desenvolvimento

1. **Descoberta de dados:** teste da API, inventário das estações candidatas.
2. **Ingestão e preparação:** download com cache, limpeza e Parquet.
3. **Análise de qualidade:** ausências, duplicatas, lacunas, repetição de valores, valores implausíveis.
4. **Atributos:** janelas causais (só passado), iguais em lote e em streaming.
5. **Modelagem:** um modelo por estação, treinado só com dados anteriores ao teste.
6. **Validação:** falhas sintéticas no teste, métricas, ablações e análise dos dados reais.
7. **IoT/streaming e dashboard.**

### 2.4 Atributos

| Atributo | Descrição |
|---|---|
| `d_nivel` | Diferença entre leituras consecutivas |
| `d_1h` | Variação do nível em 1 h |
| `std_1h`, `std_6h` | Desvio-padrão do nível em 1 h e 6 h |
| `dev_24h` | Desvio em relação à média das últimas 24 h |
| `const_run` | Quantos passos seguidos o valor se repetiu exatamente |
| `chuva_1h`, `chuva_6h` | Chuva acumulada |
| `ref_d_nivel`, `ref_d_1h`, `ref_dev_24h` | Atributo da estação, padronizado pelo desvio-padrão de treino, **menos a mediana das demais estações** no mesmo instante |

Os atributos de referência isolam o que é próprio do sensor do que é comum ao regime hidrológico regional (por exemplo, uma subida causada por uma frente de chuva afeta várias estações; um spike de sensor, só uma).

### 2.5 Modelos

| Modelo | Abordagem | Configuração |
|---|---|---|
| Isolation Forest | Isolamento por árvores aleatórias | 200 árvores |
| LOF | Densidade local (modo *novelty*) | 35 vizinhos; treino subamostrado a 8.000 pontos |
| Autoencoder | MLP encoder–decoder (n→3→n, tanh), erro de reconstrução como score | Parada antecipada |

Todos usam `RobustScaler` ajustado no treino. Um modelo é treinado **por estação**, porque cada estação tem escala e dinâmica próprias (por exemplo, estações do lago vs. de rio).

### 2.6 Protocolo de validação

- **Divisão temporal, sem embaralhar:** treino = 70% iniciais (até 2026-11-03 10:20); teste = 30% finais (~25 dias). Dentro do treino, os últimos 20% (a partir de 2026-10-22 16:05) formam uma **janela de validação** usada apenas para calibrar o limiar.
- **Limiar:** quantil 99% dos scores na janela de validação. Calibrar nos próprios dados de ajuste daria limiares otimistas, o que ocorreu no LOF numa primeira versão, com ~24% de falsos positivos.
- **Falhas injetadas só no teste, depois da divisão** (os testes automatizados verificam que o treino permanece intacto). Severidade em unidades de `s1h` (desvio-padrão das variações de 1 h no treino), o que torna as falhas comparáveis entre estações:

| Falha | Descrição | Duração | Eventos/estação |
|---|---|---|---|
| Spike | Salto isolado de ±6–12 `s1h` | 1–2 passos | 8 |
| Stuck-at | Valor congelado | 3–12 h | 2 |
| Drift | Rampa gradual de ±6–12 `s1h` | 6–24 h | 2 |
| Noise | Ruído gaussiano | 3–12 h | 2 |
| Missing | Ausência de leituras | 1–12 h | 2 |

  Isso resulta em **10,6% dos pontos de teste com falha de medição** e 2,3% de ausências. Numa primeira versão, 54% do teste era falha, o que tornava as métricas pouco informativas; por isso a densidade foi reduzida.
- **Ausência tratada por regra**, não por ML: um ponto sem leitura é marcado como falha de comunicação. O recall é de 100% por construção; a taxa de falso positivo é praticamente a das ausências reais.
- **Métricas:** Precision, Recall, F1 (no limiar), **PR-AUC** (independente de limiar), taxa de falsos positivos (leituras normais sinalizadas), **recall por evento** (fração de eventos com pelo menos um ponto sinalizado) e tempos. **3 repetições** com sementes distintas de injeção × 12 estações.

---

## 3. Desenvolvimento e funcionalidades

Estrutura do código (`src/hidro/`):

| Módulo | Função |
|---|---|
| `ingest/defesacivil.py` | Cliente GraphQL com tratamento do limite de taxa |
| `prep/clean.py`, `prep/features.py` | Limpeza, relatório de qualidade, atributos causais e de referência |
| `faults/inject.py` | Injeção de spike, stuck-at, drift, noise e missing com rótulos |
| `models/detectors.py` | Interface única `fit`/`score` para os três modelos |
| `eval/run_experiments.py`, `eval/metrics.py` | Experimentos, ablações, métricas |
| `stream/detector.py`, `publisher.py`, `subscriber.py` | Detecção online via MQTT |
| `stream/store.py`, `stream/config.py`, `stream/train.py` | Persistência dos eventos em SQLite, configuração por variáveis de ambiente e treino rápido dos modelos do streaming |
| `Dockerfile`, `docker-compose.yml` | Stack completa em containers: broker, treino, assinante e dashboard |
| `app/dashboard.py` | Dashboard Streamlit |
| `tests/test_pipeline.py`, `tests/test_stream.py` | Testes: rótulos de injeção, não sobreposição, causalidade dos atributos, treino intacto, paridade lote × streaming e gravação no SQLite |

### 3.1 Funcionalidades

1. **Consulta e qualidade das estações:** relatório de ausências, duplicatas, lacunas, trechos repetidos e valores implausíveis por estação.
2. **Detecção por IA:** três modelos com scores por leitura e comparação entre eles.
3. **Streaming MQTT.** O publicador reproduz a telemetria no tópico `guaiba/<estacao>/nivel` (payload JSON), com falhas injetáveis ao vivo (`--fault tipo:estacao:tick:duracao`). O assinante mantém um buffer por estação, calcula os **mesmos atributos** do treino, pontua com o Isolation Forest e publica alertas em `guaiba/<estacao>/alerta`. Também vigia **silêncio de comunicação** (sem mensagem por ≥15 min). Leituras e alertas são gravados em **SQLite** (tabelas `execucoes`, `leituras` e `alertas`, em modo WAL para o dashboard ler enquanto o assinante escreve), e cada execução recebe um id, preservando o histórico das demonstrações.
4. **Dashboard** com cinco abas (a de tempo real se atualiza sozinha a cada 2 s, lendo o SQLite): mapa das estações, séries com pontos sinalizados e falhas injetadas, comparação de modelos e ablações, qualidade dos dados e tempo real. A interface distingue *anomalia detectada* (suspeita) de falha confirmada; **nenhuma falha é dada como confirmada**, pois não há fonte externa de confirmação.

### 3.2 Implantação em containers

A solução inteira sobe com `docker compose up -d --build`: o broker **Mosquitto** (com *healthcheck*), um serviço `train` que treina uma vez os Isolation Forest do streaming (`python -m hidro.stream.train`, que reproduz exatamente os modelos de `run_experiments`, sem alterar `results/`), o **assinante** e o **dashboard** (porta 8501). O **publicador** é disparado sob demanda (`docker compose run --rm publisher`). Todos os serviços Python usam a mesma imagem; modelos e banco ficam em volumes nomeados, e o endereço do broker vem de variáveis de ambiente (`MQTT_HOST`, `MQTT_PORT`, `HIDRO_DB`), então o mesmo código roda localmente e em containers. O assinante tenta reconectar ao broker caso suba antes dele.

Na execução da demonstração em containers, as 4.705 mensagens publicadas geraram 3.445 leituras pontuadas (as demais estão no aquecimento do buffer ou têm atributos incompletos), o mesmo número obtido passando as leituras diretamente ao detector, sem broker: nenhuma mensagem foi perdida a 5 passos/s.

### 3.3 Demonstração em tempo real

Replay de 400 passos de 12 estações, com três falhas injetadas ao vivo:

| Falha ao vivo | Resultado |
|---|---|
| Stuck-at de 80 passos (6,7 h) em DCRS-00093 | 57 de 74 leituras da janela sinalizadas; 0,9% de sinalizações fora da janela |
| Spike em DCRS-00012 | Sinalizado na leitura do spike (score 0,737 > limiar 0,591) e na leitura seguinte |
| Silêncio de 60 passos em DCRS-00070 | Alerta de comunicação 15 min após a última mensagem |

O assinante também apontou, sem injeção, a **lacuna real de comunicação da DCRS-00104**.

Dois problemas encontrados durante a demonstração, ambos corrigidos: (i) com QoS 0 e publicação a 20 ticks/s (240 msg/s), o assinante, mais lento, **perdeu mensagens**; o padrão passou a 5 ticks/s; (ii) usar atributos de referência de estações com leituras de instantes diferentes distorcia os scores; agora só se usa referência com leitura em até 10 min.

---

## 4. Análise de resultados

### 4.1 Qualidade dos dados

Das 12 estações, tabela completa em `results/qualidade_estacoes.csv`. Destaques:

| Estação | % ausente (nível) | Maior lacuna | Maior trecho repetido | % de passos repetindo o valor |
|---|---|---|---|---|
| Demais (9 estações) | 0,1–1,2% | 0,25–5,3 h | 2–24 h | 44–86% |
| DCRS-00104 (Lajeado) | **8,0%** | **79,6 h** | 12,4 h | 30% |
| DCRS-00119 (Esteio) | 1,6% | 19,3 h | **55,3 h** | 84% |
| DCRS-00044 (Itapuã) | 0,1% | 0,25 h | 3,4 h | 63% |

Achados:

- **Falha real de sensor:** DCRS-00044 registrou **uma leitura de 21.474.836,47 m** em 2026-10-31 18:15, o valor **INT32_MAX/100**, típico de erro de *datalogger*. Uma média simples ou a escala dos modelos seriam destruídas por esse ponto; ele é mascarado na limpeza e registrado.
- **Falha real de comunicação:** DCRS-00104 teve 7 lacunas de ≥1 h, uma delas de 79,6 h.
- **Repetição natural de valores:** o nível é reportado com resolução de 0,01 m e, em períodos calmos, repete o mesmo valor por horas. Em 10 das 12 estações, entre 62% e 86% dos passos repetem a leitura anterior, e há trechos repetidos de 55 h (DCRS-00119) e 24 h (DCRS-00120). **Isso limita fundamentalmente a detecção de valor congelado**: um sensor congelado por 6 h é indistinguível de um rio estável.
- Não houve registros duplicados em nenhuma estação.

![Maior trecho com valor repetido por estação](figuras/repeticao_natural.png)

### 4.2 Comparação dos modelos

Atributos completos, média sobre 12 estações × 3 repetições (desvio-padrão entre parênteses). Taxa de falha de medição no teste: 10,6%, ou seja, **PR-AUC de um classificador aleatório ≈ 0,106**.

| Modelo | Precision | Recall | F1 | PR-AUC | Falsos positivos | Tempo de treino (s) |
|---|---|---|---|---|---|---|
| Isolation Forest | 0,307 (0,19) | 0,128 (0,18) | 0,152 (0,16) | **0,275** (0,12) | **0,029** | 0,11 |
| LOF | 0,237 (0,12) | **0,223** (0,14) | **0,218** (0,13) | 0,231 (0,09) | 0,076 | 0,06 |
| Autoencoder | 0,257 (0,17) | 0,109 (0,10) | 0,137 (0,11) | 0,227 (0,08) | 0,034 | 0,98 |

Interpretação:

- O **Isolation Forest** tem o maior PR-AUC e o menor falso positivo; o **LOF** tem maior recall e F1, ao custo de mais falsos positivos (7,6%). O melhor modelo muda com a estação: Isolation Forest vence em 7 das 12, LOF em 4 e Autoencoder em 1 (PR-AUC).
- A **variabilidade entre estações é grande** (PR-AUC médio do Isolation Forest de 0,14 a 0,57 entre estações) e maior que a diferença entre os modelos; com 12 estações e 3 repetições, **as diferenças de PR-AUC entre os três modelos não devem ser tratadas como conclusivas**.
- Todos os modelos treinam em menos de 1 s por estação, viáveis para execução em borda.

![Série de teste com falhas injetadas e sinalizações](figuras/serie_deteccao.png)

### 4.3 Desempenho por tipo de falha

Recall por evento (atributos completos):

| Falha | Isolation Forest | LOF | Autoencoder |
|---|---|---|---|
| Spike | **0,976** | 0,875 | 0,948 |
| Noise | 0,694 | **0,875** | 0,486 |
| Drift | 0,431 | **0,653** | 0,236 |
| Stuck-at | 0,181 | **0,556** | 0,403 |

PR-AUC por tipo (Isolation Forest / LOF / Autoencoder): spike 0,42 / 0,27 / 0,36; noise 0,15 / 0,11 / 0,10; drift 0,15 / 0,10 / 0,09; stuck-at 0,09 / 0,14 / 0,15.

- **Spikes** são o caso fácil: variações bruscas são exatamente o que os atributos `d_nivel`/`d_1h` capturam.
- **Drift e stuck-at** são difíceis: o drift de poucas `s1h` ao longo de horas se confunde com variação hidrológica real, e o valor congelado se confunde com a repetição natural (seção 4.1). O recall por evento do LOF é maior, mas com mais falsos alarmes: o PR-AUC por tipo desses casos é baixo (0,09–0,15) para todos.
- O recall por evento é menos exigente que o por ponto (basta sinalizar um ponto do evento), então não é diretamente comparável com o recall pontual da tabela anterior.

![Recall por tipo de falha](figuras/recall_por_tipo.png)

### 4.4 Ablação: o que ajuda a detectar?

PR-AUC médio:

| Atributos | Isolation Forest | LOF | Autoencoder |
|---|---|---|---|
| Temporais | 0,306 | 0,210 | 0,218 |
| Temporais + chuva | 0,249 | 0,218 | 0,219 |
| Temporais + referência entre estações | **0,308** | 0,225 | **0,239** |
| Completo | 0,275 | **0,231** | 0,227 |

- **Correlação entre estações:** efeito pequeno e positivo para os três modelos (+0,002 a +0,021 de PR-AUC), dentro do ruído. Não há evidência forte de que reduza falsos positivos nesta configuração.
- **Chuva:** **piorou** o Isolation Forest (−0,057) e não ajudou os demais. Uma explicação plausível, não testada aqui, é que a chuva acrescenta dimensões sem relação direta com as falhas de sensor injetadas, o que dilui o isolamento.
- Como o desvio-padrão entre estações (0,08–0,12) é maior que essas diferenças, **o resultado correto é "sem efeito claro"**, não uma conclusão de que chuva ou referência são inúteis em geral.

![Ablação](figuras/ablacao.png)

### 4.5 Falha de sensor ou evento hidrológico real? Anomalias nos dados reais

Aplicando o Isolation Forest (atributos temporais) ao teste **sem injeção**, ~0,0–5,7% das leituras por estação são sinalizadas. Para tentar separar sensor de hidrologia, comparamos a proporção das sinalizações com chuva nas 6 h anteriores (≥1 mm) com a proporção geral do período:

| Padrão | Estações | Leitura |
|---|---|---|
| Sinalizações concentradas em chuva (64–100% vs 10–16% do período) | DCRS-00001, 00044, 00069, 00070 | Provável resposta hidrológica real (subidas por chuva), não defeito |
| Sinalizações **sem relação com chuva** (1–7% vs 6–12%) | DCRS-00012, 00093, 00120 (e 00032) | **Suspeitas de comportamento de sensor a investigar** |
| Quase nenhuma sinalização | DCRS-00119 (1 leitura), 00054 (6 leituras) | Série estável ou limiar conservador |

Essas são **suspeitas, não confirmações de defeito**: sem verificação em campo ou registro de manutenção, não é possível classificar. Em DCRS-00104, a lacuna de 79,6 h aparece como falha de comunicação (regra), não como anomalia do modelo.

### 4.6 Respostas às perguntas da proposta

| Pergunta | Resposta com os dados deste estudo |
|---|---|
| Quais estações têm mais leituras suspeitas? | DCRS-00120 (5,7%), 00069 (4,8%), 00032 (3,7%), 00044 (3,5%) |
| Há sensores com valores constantes por muito tempo? | Sim: DCRS-00119 (55 h) e 00120 (24 h) — mas parte é repetição natural de rio estável |
| Quais falhas são mais fáceis de identificar? | Spike ≫ ruído > drift ≈ stuck-at |
| A comparação entre estações reduz falsos positivos? | Efeito pequeno e inconclusivo (+0,002 a +0,021 de PR-AUC) |
| As variáveis meteorológicas melhoram a detecção? | Não nesta configuração (pioram o Isolation Forest) |

---

## 5. Conclusões e lições aprendidas

### 5.1 Conclusões

1. **Viabilidade:** é possível obter telemetria pública de 5 min, montar um pipeline reprodutível e detectar falhas sem rótulos. Os dados públicos já continham falhas reais (valor sentinela, lacunas de comunicação).
2. **Alcance dos modelos:** spikes são bem detectados; ruído razoavelmente; **drift e valor congelado, mal**. O PR-AUC (~0,23–0,28) é de 2 a 2,6 vezes o acaso, evidência de sinal, não de solução operacional.
3. **Comparação:** sem vencedor claro; o Isolation Forest foi melhor em PR-AUC e falsos positivos, o LOF em recall e F1, e a variabilidade entre estações supera a diferença entre os modelos.
4. **Atributos:** a referência entre estações teve efeito pequeno e positivo; a chuva não ajudou.
5. **IoT:** o fluxo MQTT detectou falhas injetadas ao vivo e silêncios de comunicação, com treino em segundos por estação, adequado a processamento em borda.

### 5.2 Limitações

- **Validação por falhas sintéticas.** Não há falhas reais rotuladas; as falhas injetadas têm forma e severidade escolhidas por nós, e os resultados dependem delas. Em particular, a severidade do drift (6–12 `s1h`) pode ser baixa demais para ser distinguível de variação natural.
- **Janela curta:** a API só retém 3 meses; o teste cobre ~25 dias contínuos e o treino ~59 dias. O treino pode conter eventos reais atípicos (não foram removidos). Não se avaliou sazonalidade.
- **Cheias reais** podem ser sinalizadas como anomalias; apenas a ausência de relação com chuva sugere defeito.
- **Dados telemétricos nem sempre homologados**; mudanças de instrumentação não são conhecidas.
- **Referência entre estações** usa vizinhas sem falha; em produção várias estações podem falhar juntas.
- **Um único limiar (quantil 99%)** e um único ponto de operação; não se avaliou o custo de falsos alarmes.
- **Streaming simulado:** é um replay de dados históricos, não ingestão contínua; o assinante é mais lento que taxas altas de publicação.
- **Reprodutibilidade dos números:** como a API só devolve os últimos 3 meses, uma nova execução usa outro período e produz números diferentes. Os Parquet e os resultados usados aqui estão versionados.
- O estudo usa só a Defesa Civil RS.

### 5.3 Lições aprendidas

1. **Verifique a API antes de planejar:** o limite real (15 req/min) era menor que o documentado (120/min) e quebrou a primeira versão do download paralelo.
2. **Calibre o limiar em dados não usados no ajuste:** o LOF parecia ter 24% de falsos positivos por causa de scores otimistas em dados já vistos.
3. **Cuidado com a densidade de falhas injetadas:** com 54% do teste em falha, as métricas eram pouco informativas.
4. **Olhe os dados antes dos modelos:** a análise de qualidade encontrou o valor sentinela e a repetição natural, que explicam resultados que de outra forma pareceriam defeitos do modelo.
5. **Atributos causais** permitiram usar exatamente o mesmo código em lote e em streaming.
6. **QoS 0 perde mensagens** quando o consumidor é mais lento; em produção, usar QoS 1 ou controle de taxa.

### 5.4 Trabalhos futuros

- Incluir ANA/SEMA/SGB e séries longas para treinar com mais de um regime hidrológico.
- Validar com registros de manutenção ou falhas confirmadas, se disponíveis.
- Modelos de séries temporais (LSTM-Autoencoder, previsão do nível com resíduo como score).
- Detectores específicos para valor congelado que considerem a repetição natural de cada estação.
- Detecção de falhas simultâneas em várias estações e integração com sistemas oficiais.
- MQTT com QoS 1, autenticação e dispositivos reais (ex.: ESP32 com sensor ultrassônico).

---

## Reprodutibilidade

Instruções completas no `README.md`. Resumo:

```bash
pip install -r requirements.txt
python scripts/download_defesacivil.py --days 85 --chunk 15 --stations DCRS-00001 ...   # ou usar data/processed versionado
python scripts/prepare_data.py
python -m hidro.eval.run_experiments --repeats 3
python scripts/make_figures.py
streamlit run app/dashboard.py
pytest
```

## Referências e fontes de dados

- Defesa Civil RS — Rede Hidrometeorológica: <https://redehidrometeorologica.defesacivil.rs.gov.br/> e documentação da API: <https://sistemas.defesacivil.rs.gov.br/api-redehidrometeorologica> (acesso em 2026-11-28).
- Liu, F. T.; Ting, K. M.; Zhou, Z.-H. *Isolation Forest.* ICDM, 2008.
- Breunig, M. M. et al. *LOF: Identifying Density-Based Local Outliers.* SIGMOD, 2000.
- Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python.* JMLR 12, 2011.
