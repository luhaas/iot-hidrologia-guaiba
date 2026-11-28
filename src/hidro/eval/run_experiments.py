"""Experimentos: compara detectores x conjuntos de atributos, com falhas injetadas apenas no teste.

Uso: python -m hidro.eval.run_experiments [--repeats 3] [--quantile 0.99]
Saidas em results/: metricas_detalhe.csv, resumo_modelos.csv, por_tipo_falha.csv,
ablacao.csv, anomalias_reais.csv; e data/processed/deteccoes.parquet (p/ dashboard).
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hidro.eval.metrics import event_recall, point_metrics
from hidro.faults.inject import FAULT_TYPES, inject
from hidro.models.detectors import MODELS
from hidro.prep.clean import PROCESSED, ROOT
from hidro.prep.features import FEATURE_SETS, add_reference, base_features

warnings.filterwarnings("ignore")
RESULTS = ROOT / "results"
MODEL_DIR = ROOT / "models"
TRAIN_FRAC = 0.7
SEED = 42


def load_all(codes=None) -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted(PROCESSED.glob("DCRS-*.parquet")):
        if codes is None or f.stem in codes:
            out[f.stem] = pd.read_parquet(f)
    return out


def prepare(series: dict[str, pd.DataFrame]):
    """Features por estacao (clean) + escala de treino + indice de corte temporal."""
    any_df = next(iter(series.values()))
    cut = any_df.index[int(len(any_df) * TRAIN_FRAC)]
    feats = {s: base_features(d) for s, d in series.items()}
    scale = {}
    for s, f in feats.items():
        tr = f.loc[f.index < cut]
        scale[s] = tr[["d_nivel", "d_1h", "dev_24h"]].std().replace(0, np.nan).fillna(1e-6)
    s1h = {s: float(f.loc[f.index < cut, "d_1h"].std()) for s, f in feats.items()}
    return feats, scale, s1h, cut


def run(repeats: int, quantile: float) -> None:
    RESULTS.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    series = load_all()
    feats_clean, scale, s1h, cut = prepare(series)
    any_idx = next(iter(series.values())).index
    val_cut = any_idx[int(len(any_idx) * TRAIN_FRAC * 0.8)]  # ultimos 20% do treino = validacao limpa
    ref_clean = add_reference(feats_clean, scale)
    rows, type_rows, real_rows, det_frames = [], [], [], []

    for si, (st, df) in enumerate(series.items()):
        te = df.index >= cut
        n_te = int(te.sum())
        for rep in range(repeats):
            rng = np.random.default_rng(SEED + 100 * si + rep)
            nivel_f, label, events = inject(df.loc[te, "nivel"], s1h[st], rng)
            # recalcula atributos sobre treino limpo + teste com falhas (causal; sem vazamento)
            df_f = df.copy()
            df_f.loc[te, "nivel"] = nivel_f.to_numpy()
            f_f = base_features(df_f)
            # referencia: demais estacoes limpas (so a estacao-alvo recebe falha)
            tmp = dict(feats_clean)
            tmp[st] = f_f
            f_ref = add_reference(tmp, scale)[st]
            lab = label.to_numpy()
            is_nan = df_f.loc[te, "nivel"].isna().to_numpy()

            for fset, cols in FEATURE_SETS.items():
                tr_all = ref_clean[st].loc[~te, cols].dropna()
                Xtr = tr_all.loc[tr_all.index < val_cut].to_numpy()      # ajuste do modelo
                Xval = tr_all.loc[tr_all.index >= val_cut].to_numpy()    # calibracao do limiar
                Xte_df = f_ref.loc[te, cols]
                ok = Xte_df.notna().all(axis=1).to_numpy()
                for mk, cls in MODELS.items():
                    if len(Xtr) < 500:
                        continue
                    t0 = time.perf_counter()
                    det = cls().fit(Xtr)
                    t_fit = time.perf_counter() - t0
                    thr = float(np.quantile(det.score(Xval), quantile))
                    t0 = time.perf_counter()
                    score = np.full(n_te, np.nan)
                    score[ok] = det.score(Xte_df.to_numpy()[ok])
                    t_score = time.perf_counter() - t0
                    valid = ok & (lab != "missing")
                    y = (lab != "")[valid]
                    m = point_metrics(y, score[valid], thr)
                    flagged = np.nan_to_num(score, nan=-np.inf) > thr
                    row = {"estacao": st, "repeticao": rep, "modelo": det.name, "atributos": fset,
                           "tempo_fit_s": t_fit, "tempo_score_s": t_score, **m}
                    rows.append(row)
                    for tipo in [t for t in FAULT_TYPES if t != "missing"]:
                        sel = valid & ((lab == "") | (lab == tipo))
                        yt = (lab == tipo)[sel]
                        ap = point_metrics(yt, score[sel], thr)["pr_auc"] if yt.any() else np.nan
                        type_rows.append({"estacao": st, "repeticao": rep, "modelo": det.name,
                                          "atributos": fset, "tipo": tipo,
                                          "recall_evento": event_recall(events, flagged, tipo),
                                          "pr_auc": ap})
                    # artefatos p/ dashboard e streaming (1a repeticao, conjunto completo)
                    if rep == 0 and fset == "completo":
                        det_frames.append(pd.DataFrame({"estacao": st, "ts": df.index[te],
                                                        "modelo": det.name, "nivel_obs": nivel_f.to_numpy(),
                                                        "nivel_real": df.loc[te, "nivel"].to_numpy(),
                                                        "rotulo": lab, "score": score, "limiar": thr}))
                        if mk == "iforest":
                            joblib.dump({"det": det, "thr": thr, "cols": cols, "s1h": s1h[st],
                                         "scale": scale[st].to_dict()},
                                        MODEL_DIR / f"{st}_iforest.joblib")
            # regra de comunicacao (ausencia != leitura incorreta)
            miss = lab == "missing"
            rows.append({"estacao": st, "repeticao": rep, "modelo": "Regra: ausencia", "atributos": "-",
                         "recall": float((is_nan & miss).sum() / max(miss.sum(), 1)),
                         "fpr": float((is_nan & ~miss).sum() / max((~miss).sum(), 1))})

        # anomalias nos dados REAIS (teste sem injecao): sinaliza suspeitas e contextualiza com chuva
        cols = FEATURE_SETS["temporal"]
        tr_all = ref_clean[st].loc[~te, cols].dropna()
        det = MODELS["iforest"]().fit(tr_all.loc[tr_all.index < val_cut].to_numpy())
        thr = float(np.quantile(det.score(tr_all.loc[tr_all.index >= val_cut].to_numpy()), quantile))
        Xte = ref_clean[st].loc[te, cols]
        ok = Xte.notna().all(axis=1).to_numpy()
        sc = np.full(n_te, np.nan)
        sc[ok] = det.score(Xte.to_numpy()[ok])
        fl = np.nan_to_num(sc, nan=-np.inf) > thr
        rain6 = ref_clean[st].loc[te, "chuva_6h"].fillna(0).to_numpy() >= 1.0
        real_rows.append({"estacao": st, "n_teste": int(ok.sum()), "n_sinalizados": int(fl.sum()),
                          "pct_sinalizados": 100 * fl.mean(),
                          "pct_flag_com_chuva_6h": 100 * rain6[fl].mean() if fl.any() else np.nan,
                          "pct_teste_com_chuva_6h": 100 * rain6.mean(),
                          "n_ausentes_reais": int(df.loc[te, "nivel"].isna().sum()),
                          "maior_repeticao_h": float(ref_clean[st].loc[te, "const_run"].max() * 5 / 60)})
        print(f"[{si + 1}/{len(series)}] {st} ok", flush=True)

    det_df = pd.DataFrame(rows)
    det_df.to_csv(RESULTS / "metricas_detalhe.csv", index=False)
    mdl = det_df[det_df["modelo"] != "Regra: ausencia"]
    num = ["precision", "recall", "f1", "pr_auc", "fpr", "tempo_fit_s", "tempo_score_s"]
    full = mdl[mdl["atributos"] == "completo"]
    resumo = full.groupby("modelo")[num].agg(["mean", "std"]).round(4)
    resumo.to_csv(RESULTS / "resumo_modelos.csv")
    mdl.groupby(["modelo", "atributos"])[num].mean().round(4).to_csv(RESULTS / "ablacao.csv")
    pd.DataFrame(type_rows).groupby(["modelo", "atributos", "tipo"])[["recall_evento", "pr_auc"]] \
        .mean().round(4).to_csv(RESULTS / "por_tipo_falha.csv")
    pd.DataFrame(real_rows).round(3).to_csv(RESULTS / "anomalias_reais.csv", index=False)
    pd.concat(det_frames).to_parquet(PROCESSED / "deteccoes.parquet")
    print(resumo.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quantile", type=float, default=0.99)
    a = ap.parse_args()
    run(a.repeats, a.quantile)
