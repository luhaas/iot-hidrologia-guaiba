"""Treina SO os modelos usados no streaming (Isolation Forest, atributos completos, por estacao).

Gera models/<estacao>_iforest.joblib identicos aos de run_experiments (mesmos dados de treino,
mesma semente e mesmo limiar), mas sem refazer os experimentos nem sobrescrever results/.
Leva segundos, entao serve de etapa de inicializacao no Docker Compose.

Uso: python -m hidro.stream.train [--quantile 0.99] [--force]
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np

from hidro.eval.run_experiments import MODEL_DIR, TRAIN_FRAC, load_all, prepare
from hidro.models.detectors import IForest
from hidro.prep.features import FEATURE_SETS, add_reference


def train(quantile: float = 0.99, force: bool = False) -> list[str]:
    MODEL_DIR.mkdir(exist_ok=True)
    series = load_all()
    pendentes = [s for s in series if force or not (MODEL_DIR / f"{s}_iforest.joblib").exists()]
    if not pendentes:
        print(f"modelos ja existem em {MODEL_DIR} ({len(series)} estacoes); use --force para retreinar")
        return []
    feats, scale, s1h, cut = prepare(series)
    idx = next(iter(series.values())).index
    val_cut = idx[int(len(idx) * TRAIN_FRAC * 0.8)]  # mesmo corte de validacao do run_experiments
    ref = add_reference(feats, scale)
    cols = FEATURE_SETS["completo"]
    for st in pendentes:
        tr_all = ref[st].loc[ref[st].index < cut, cols].dropna()
        Xtr = tr_all.loc[tr_all.index < val_cut].to_numpy()
        Xval = tr_all.loc[tr_all.index >= val_cut].to_numpy()
        det = IForest().fit(Xtr)
        thr = float(np.quantile(det.score(Xval), quantile))
        joblib.dump({"det": det, "thr": thr, "cols": cols, "s1h": s1h[st], "scale": scale[st].to_dict()},
                    MODEL_DIR / f"{st}_iforest.joblib")
        print(f"{st}: limiar {thr:.3f}", flush=True)
    return pendentes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantile", type=float, default=0.99)
    ap.add_argument("--force", action="store_true", help="retreina mesmo se o modelo ja existir")
    a = ap.parse_args()
    train(a.quantile, a.force)
