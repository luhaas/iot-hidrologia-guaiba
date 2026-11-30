"""Dashboard de monitoramento da qualidade de dados hidrologicos (Streamlit).

Rodar: streamlit run app/dashboard.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from hidro.stream.config import DB_PATH
from hidro.stream.store import ler_alertas, ler_leituras, ultima_execucao

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
st.set_page_config(page_title="Falhas em sensores hidrológicos - Guaíba", layout="wide")

LABEL_PT = {"spike": "Spike", "stuck": "Valor congelado (stuck-at)", "drift": "Drift", "noise": "Ruído", "missing": "Ausência"}


@st.cache_data
def load():
    det = pd.read_parquet(PROC / "deteccoes.parquet")
    est = pd.read_csv(PROC / "estacoes.csv")
    qual = pd.read_csv(RES / "qualidade_estacoes.csv")
    return det, est, qual


if not (PROC / "deteccoes.parquet").exists():
    st.error("Rode antes: scripts/prepare_data.py e python -m hidro.eval.run_experiments")
    st.stop()
det, est, qual = load()
nomes = dict(zip(est["codigo"], est["nome"]))

st.title("Detecção inteligente de falhas em sensores hidrológicos")
st.caption("Região Hidrográfica do Guaíba · telemetria da Defesa Civil RS (5 min) · aprendizado não supervisionado")
tab_map, tab_ser, tab_met, tab_qual, tab_live = st.tabs(
    ["Mapa", "Séries e anomalias", "Comparação de modelos", "Qualidade dos dados", "Tempo real (MQTT)"])

with tab_map:
    flagged = det[det["modelo"] == "Isolation Forest"].assign(flag=lambda d: d["score"] > d["limiar"])
    resumo = flagged.groupby("estacao")["flag"].mean().mul(100).rename("pct_sinalizado").reset_index()
    m = est.merge(resumo, left_on="codigo", right_on="estacao")
    fig = px.scatter_map(m, lat="lat", lon="lon", size="pct_sinalizado", color="bacia", hover_name="nome",
                         hover_data={"codigo": True, "pct_sinalizado": ":.2f", "lat": False, "lon": False},
                         zoom=7.3, height=520, size_max=30, map_style="open-street-map")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Tamanho do círculo = % de leituras sinalizadas no período de teste (inclui falhas injetadas).")

with tab_ser:
    c1, c2, c3 = st.columns(3)
    code = c1.selectbox("Estação", est["codigo"], format_func=lambda c: f"{c} · {nomes[c]}")
    modelo = c2.selectbox("Modelo", sorted(det["modelo"].unique()))
    modo = c3.radio("Série", ["com falhas injetadas", "dados reais (sem injeção)"], horizontal=True)
    d = det[(det["estacao"] == code) & (det["modelo"] == modelo)].copy()
    d["flag"] = d["score"] > d["limiar"]
    y = "nivel_obs" if modo.startswith("com") else "nivel_real"
    fig = go.Figure()
    fig.add_scatter(x=d["ts"], y=d[y], mode="lines", name="nível", line=dict(width=1, color="#4a6fa5"))
    if modo.startswith("com"):
        for tipo, g in d[d["rotulo"] != ""].groupby("rotulo"):
            fig.add_scatter(x=g["ts"], y=g[y], mode="markers", name=f"falha injetada: {LABEL_PT[tipo]}",
                            marker=dict(size=5, opacity=0.35))
    fl = d[d["flag"]]
    fig.add_scatter(x=fl["ts"], y=fl[y], mode="markers", name="sinalizado pelo modelo",
                    marker=dict(size=7, color="red", symbol="x"))
    fig.update_layout(height=430, margin=dict(t=20), legend=dict(orientation="h"), yaxis_title="nível (m)")
    st.plotly_chart(fig, width="stretch")
    s = go.Figure()
    s.add_scatter(x=d["ts"], y=d["score"], mode="lines", name="score de anomalia", line=dict(width=1))
    s.add_hline(y=d["limiar"].iloc[0], line_dash="dash", annotation_text="limiar (q99 do treino)")
    s.update_layout(height=220, margin=dict(t=10))
    st.plotly_chart(s, width="stretch")
    k1, k2, k3 = st.columns(3)
    k1.metric("Leituras sinalizadas", int(d["flag"].sum()))
    k2.metric("Pontos com falha injetada", int((d["rotulo"] != "").sum()))
    k3.metric("Ausências (sem leitura)", int(d["nivel_obs"].isna().sum()))
    st.info("Legenda: **sinalizado pelo modelo** = anomalia detectada (suspeita); não confirma defeito físico. "
            "Subidas bruscas reais (cheias) podem ser sinalizadas e não são falha de sensor.")

with tab_met:
    r = pd.read_csv(RES / "resumo_modelos.csv", header=[0, 1], index_col=0)
    flat = r.xs("mean", axis=1, level=1)[["precision", "recall", "f1", "pr_auc", "fpr", "tempo_fit_s"]].round(3)
    st.subheader("Desempenho (atributos completos; média sobre estações e repetições)")
    st.dataframe(flat, width="stretch")
    ab = pd.read_csv(RES / "ablacao.csv")
    st.subheader("Ablação de atributos")
    fig = px.bar(ab, x="atributos", y="pr_auc", color="modelo", barmode="group", height=380)
    st.plotly_chart(fig, width="stretch")
    pt = pd.read_csv(RES / "por_tipo_falha.csv")
    st.subheader("Recall por evento, por tipo de falha (atributos completos)")
    pv = pt[pt["atributos"] == "completo"].pivot(index="tipo", columns="modelo", values="recall_evento").round(3)
    st.dataframe(pv, width="stretch")
    st.subheader("Anomalias nos dados reais (sem injeção) × chuva")
    st.dataframe(pd.read_csv(RES / "anomalias_reais.csv"), width="stretch")

with tab_qual:
    st.dataframe(qual.drop(columns=["inicio", "fim"]), width="stretch")
    st.plotly_chart(px.bar(qual, x="estacao", y="maior_const_h", title="Maior trecho de valor repetido (h)"),
                    width="stretch")

with tab_live:
    st.write("Suba a stack com `docker compose up -d` e dispare a demo com "
             "`docker compose run --rm publisher` (ou rode assinante e publicador localmente, ver README).")
    auto = st.toggle("Atualizar automaticamente (2 s)", value=True)

    @st.fragment(run_every="2s" if auto else None)
    def painel_tempo_real():
        execucao = ultima_execucao(DB_PATH)
        if execucao is not None:
            lei, alr = ler_leituras(DB_PATH, execucao), ler_alertas(DB_PATH, execucao)
            fonte = f"SQLite `{DB_PATH.name}` · execução {execucao}"
        elif (PROC / "stream_eventos.jsonl").exists():  # demo gravada versionada (formato antigo)
            ev = pd.DataFrame([json.loads(l) for l in (PROC / "stream_eventos.jsonl").read_text().splitlines() if l.strip()])
            lei = ev[ev["tipo"] == "leitura"]
            alr = pd.concat([lei[lei["anomalia"]].assign(tipo="anomalia"), ev[ev["tipo"] == "sem_comunicacao"]])
            fonte = "arquivo stream_eventos.jsonl (demo gravada)"
        else:
            st.info("Nenhum evento ainda.")
            return
        st.caption(f"Fonte: {fonte}")
        a, b, c = st.columns(3)
        a.metric("Leituras processadas", len(lei))
        b.metric("Anomalias", int(lei["anomalia"].sum()) if len(lei) else 0)
        c.metric("Alertas de comunicação", int((alr["tipo"] == "sem_comunicacao").sum()))
        if len(lei):
            estacoes = sorted(lei["estacao"].unique())
            com_alerta = [e for e in estacoes if e in set(alr["estacao"])]
            sel = st.selectbox("Estação (ao vivo)", estacoes, format_func=lambda c: f"{c} · {nomes.get(c, '')}",
                               index=estacoes.index(com_alerta[0]) if com_alerta else 0, key="estacao_live")
            g = lei[lei["estacao"] == sel]
            fig = go.Figure()
            fig.add_scatter(x=g["ts"], y=g["nivel"], mode="lines", name="nível")
            an = g[g["anomalia"]]
            fig.add_scatter(x=an["ts"], y=an["nivel"], mode="markers", name="anomalia",
                            marker=dict(color="red", symbol="x", size=8))
            fig.update_layout(height=380, margin=dict(t=10), legend=dict(orientation="h"), yaxis_title="nível (m)")
            st.plotly_chart(fig, width="stretch")
        st.subheader("Últimos alertas")
        st.dataframe(alr.tail(50).iloc[::-1], width="stretch", hide_index=True)

    painel_tempo_real()
