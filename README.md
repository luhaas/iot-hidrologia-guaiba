# Detecção inteligente de falhas em sensores hidrológicos — Região Hidrográfica do Guaíba

Projeto final da disciplina **Internet das Coisas e Aplicações de IA (Big Data)**.

Solução que usa **telemetria real de estações hidrometeorológicas** (Defesa Civil RS, leituras a cada 5 min) para detectar falhas e comportamentos anormais de sensores com **aprendizado de máquina não supervisionado**. A telemetria é reproduzida como fluxo **MQTT** (publicador → broker → assinante com detecção em tempo real) e visualizada em um dashboard.

> O foco é a **qualidade da medição** (o sensor/enlace está confiável?), não a previsão de enchentes nem a substituição de sistemas oficiais de alerta.

## Arquitetura

```mermaid
flowchart LR
    A["Defesa Civil RS<br/>API GraphQL (5 min)"] --> B["Ingestão<br/>scripts/download_defesacivil.py"]
    B --> C["Limpeza + Parquet<br/>hidro.prep"]
    C --> D["Atributos causais<br/>+ referência entre estações"]
    D --> E["Isolation Forest · LOF · Autoencoder<br/>hidro.models"]
    F["Injeção de falhas<br/>(só no teste)"] --> E
    E --> G["Métricas<br/>hidro.eval"]
    C --> P["Publicador MQTT<br/>(replay)"] --> M(("Mosquitto")) --> S["Assinante + detector online"]
    S --> H["Dashboard Streamlit"]
    G --> H
```

## Estrutura

```
src/hidro/ingest/   cliente da API da Defesa Civil RS (GraphQL, com limitador de taxa)
src/hidro/prep/     limpeza (grade de 5 min, sem imputar lacunas) e atributos
src/hidro/faults/   injeção de falhas: spike, stuck-at, drift, noise, missing
src/hidro/models/   Isolation Forest, LOF, Autoencoder (MLP)
src/hidro/eval/     métricas e experimentos (run_experiments.py)
src/hidro/stream/   detector online, publicador e assinante MQTT
app/dashboard.py    dashboard Streamlit
scripts/            download e preparação dos dados
tests/              testes (injeção, causalidade dos atributos, ausência de vazamento)
results/            tabelas geradas pelos experimentos
docs/               proposta, descrição do trabalho e relatório técnico
```

## Instalação

Requer Python 3.11+ (testado em 3.14) e, para a demo MQTT, Docker.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # instala o pacote `hidro` (src/)
```

## Executando

### 1. Dados
A API da Defesa Civil só retém **3 meses** de histórico; por isso os dados brutos **não são versionados** (`data/raw/` no `.gitignore`) e devem ser baixados na hora. O limite real da API é ~15 requisições/min por IP, então o download de 12 estações leva alguns minutos.

```bash
python scripts/download_defesacivil.py --days 85 --chunk 15 \
  --stations DCRS-00001 DCRS-00070 DCRS-00119 DCRS-00012 DCRS-00069 DCRS-00044 \
             DCRS-00054 DCRS-00076 DCRS-00032 DCRS-00093 DCRS-00120 DCRS-00104
python scripts/prepare_data.py          # Parquet em data/processed + results/qualidade_estacoes.csv
```

> Como a janela é móvel, rodar em outra data produz um período diferente e, portanto, números ligeiramente diferentes dos do relatório. Os resultados e os Parquet usados no relatório estão versionados em `results/` e `data/processed/`.

### 2. Experimentos
```bash
python -m hidro.eval.run_experiments --repeats 3   # gera results/*.csv, data/processed/deteccoes.parquet e models/
pytest                                             # testes
```

### 3. Dashboard
```bash
streamlit run app/dashboard.py
```

### 4. Demo em tempo real (MQTT)
```bash
docker run -d --name mosquitto -p 1883:1883 eclipse-mosquitto:2 \
  mosquitto -c /mosquitto-no-auth.conf             # ou: docker compose up -d
python -m hidro.stream.subscriber                  # terminal 1: detecção online + alertas
python -m hidro.stream.publisher --rate 20 --ticks 600 \
  --fault stuck:DCRS-00001:150:60 \
  --fault missing:DCRS-00070:300:40                # terminal 2: replay com falhas ao vivo
```
O assinante imprime `ALERTA` quando um sensor congela (`stuck`) ou fica sem comunicar (`missing`), e grava os eventos em `data/processed/stream_eventos.jsonl`, lidos pela aba "Tempo real" do dashboard.

## Metodologia (resumo)

- **Dados:** 12 estações com sensor de nível nas bacias do Guaíba (Sinos, Caí, Lago Guaíba, Baixo Jacuí, Gravataí, Taquari-Antas), ~85 dias a cada 5 min. Nível = variável principal; chuva = complementar.
- **Split temporal:** 70% iniciais para treino (comportamento normal); 30% finais para teste. **Falhas só são injetadas no teste**, após a divisão.
- **Atributos causais** (janelas só no passado, idênticos em lote e streaming): variação, variação em 1 h, desvio-padrão (1 h/6 h), desvio da média de 24 h, repetição consecutiva de valor, chuva acumulada e atributos **relativos às demais estações**.
- **Modelos por estação:** Isolation Forest, LOF e Autoencoder. Limiar = quantil 99% dos scores de treino.
- **Falhas e ausência:** ausência de leitura é tratada por regra (falha de comunicação ≠ leitura incorreta); os modelos tratam falhas de medição.
- **Métricas:** Precision, Recall, F1, PR-AUC, taxa de falsos positivos, recall por evento e por tipo de falha, 3 repetições com sementes diferentes.

Detalhes, resultados e limitações: [`docs/relatorio_tecnico.md`](docs/relatorio_tecnico.md).

## Fontes de dados
- Defesa Civil RS — Rede Hidrometeorológica: <https://redehidrometeorologica.defesacivil.rs.gov.br/> · API: <https://sistemas.defesacivil.rs.gov.br/api-redehidrometeorologica>
- Proposta original (ANA, SEMA/RS, SGB): [`docs/proposta_iot_hidrologia_guaiba.md`](docs/proposta_iot_hidrologia_guaiba.md)

## Limitações
Ver a seção de limitações do relatório: janela de 3 meses, ausência de rótulos de falhas reais (validação por injeção sintética), cheias reais podem ser sinalizadas, e dados telemétricos da Defesa Civil não são homologados em todas as estações.
