"""Gera figuras e tabelas Markdown do relatorio a partir de results/ e data/processed/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figuras"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)

det = pd.read_parquet(ROOT / "data" / "processed" / "deteccoes.parquet")
cores = {"drift": "#d98e04", "stuck": "#7b3fa0", "noise": "#2a9d8f", "spike": "#d62828"}

# Fig 1: serie com falhas injetadas e sinalizacoes (Isolation Forest)
st = "DCRS-00093"
d = det[(det.estacao == st) & (det.modelo == "Isolation Forest")].copy()
d["flag"] = d.score > d.limiar
fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
ax[0].plot(d.ts, d.nivel_obs, lw=0.7, color="#4a6fa5", label="nível observado")
for tipo, g in d[d.rotulo.isin(cores)].groupby("rotulo"):
    ax[0].scatter(g.ts, g.nivel_obs, s=6, color=cores[tipo], alpha=0.5, label=f"falha injetada: {tipo}")
f = d[d.flag]
ax[0].scatter(f.ts, f.nivel_obs, marker="x", s=14, color="red", label="sinalizado (Isolation Forest)")
ax[0].set_ylabel("nível (m)"); ax[0].legend(fontsize=7, ncol=3, loc="upper left"); ax[0].set_title(f"Estação {st} — período de teste")
ax[1].plot(d.ts, d.score, lw=0.6, color="gray"); ax[1].axhline(d.limiar.iloc[0], ls="--", color="red", lw=0.8)
ax[1].set_ylabel("score"); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "serie_deteccao.png", dpi=150); plt.close(fig)

# Fig 2: ablacao (PR-AUC) por modelo e conjunto de atributos
ab = pd.read_csv(RES / "ablacao.csv").pivot(index="atributos", columns="modelo", values="pr_auc")
ab = ab.loc[["temporal", "temporal+chuva", "temporal+ref", "completo"]]
ax = ab.plot.bar(figsize=(7.5, 4), rot=0, color=["#4a6fa5", "#d98e04", "#2a9d8f"])
ax.axhline(0.106, ls=":", color="k", lw=0.8); ax.text(3.35, 0.112, "aleatório ≈ 0,106", ha="right", fontsize=8)
ax.set_ylabel("PR-AUC (média)"); ax.set_title("Ablação de atributos"); plt.tight_layout(); plt.savefig(FIG / "ablacao.png", dpi=150); plt.close()

# Fig 3: recall por evento por tipo
pt = pd.read_csv(RES / "por_tipo_falha.csv")
pv = pt[pt.atributos == "completo"].pivot(index="tipo", columns="modelo", values="recall_evento")
ax = pv.plot.bar(figsize=(7.5, 4), rot=0, color=["#4a6fa5", "#d98e04", "#2a9d8f"])
ax.set_ylabel("recall por evento"); ax.set_title("Detecção por tipo de falha (atributos completos)"); plt.tight_layout()
plt.savefig(FIG / "recall_por_tipo.png", dpi=150); plt.close()

# Fig 4: qualidade (maior trecho repetido x % repeticao)
q = pd.read_csv(RES / "qualidade_estacoes.csv")
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(q.estacao.str[-5:], q.maior_const_h, color="#4a6fa5"); ax.set_ylabel("maior trecho com valor repetido (h)")
ax.set_title("Repetição natural de valores (limita a detecção de stuck-at)"); plt.xticks(rotation=45); plt.tight_layout()
plt.savefig(FIG / "repeticao_natural.png", dpi=150); plt.close()
print("figuras ok")
