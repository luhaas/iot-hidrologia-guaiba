"""Engenharia de atributos (causal: so usa passado, igual em lote e em streaming)."""
from __future__ import annotations

import numpy as np
import pandas as pd

H1, H6, H24 = 12, 72, 288  # janelas em passos de 5 min

TEMPORAL = ["d_nivel", "d_1h", "std_1h", "std_6h", "dev_24h", "const_run"]
RAIN = ["chuva_1h", "chuva_6h"]
REF = ["ref_d_nivel", "ref_d_1h", "ref_dev_24h"]
FEATURE_SETS = {
    "temporal": TEMPORAL,
    "temporal+chuva": TEMPORAL + RAIN,
    "temporal+ref": TEMPORAL + REF,
    "completo": TEMPORAL + RAIN + REF,
}


def const_run(x: pd.Series) -> pd.Series:
    """Quantos passos consecutivos o nivel repetiu exatamente o mesmo valor."""
    same = (x.diff() == 0).to_numpy()
    out = np.zeros(len(x))
    run = 0
    for i, s in enumerate(same):
        run = run + 1 if s else 0
        out[i] = run
    return pd.Series(out, index=x.index)


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: colunas nivel, chuva (grade 5 min). Linhas sem nivel ficam NaN."""
    n = df["nivel"]
    f = pd.DataFrame(index=df.index)
    f["nivel"] = n
    f["d_nivel"] = n.diff()
    f["d_1h"] = n - n.shift(H1)
    f["std_1h"] = n.rolling(H1, min_periods=H1 // 2).std()
    f["std_6h"] = n.rolling(H6, min_periods=H6 // 2).std()
    f["dev_24h"] = n - n.rolling(H24, min_periods=H24 // 4).mean()
    f["const_run"] = const_run(n)
    f["chuva_1h"] = df["chuva"].rolling(H1, min_periods=1).sum()
    f["chuva_6h"] = df["chuva"].rolling(H6, min_periods=1).sum()
    return f


def add_reference(feats: dict[str, pd.DataFrame], scale: dict[str, pd.Series]) -> dict[str, pd.DataFrame]:
    """Atributos relativos as demais estacoes.

    Cada atributo (d_nivel, d_1h, dev_24h) e padronizado pelo desvio-padrao de
    TREINO da propria estacao (`scale`), e subtraida a mediana das outras estacoes
    no mesmo instante. Isola o que e proprio do sensor do que e comum ao regime.
    """
    cols = {"ref_d_nivel": "d_nivel", "ref_d_1h": "d_1h", "ref_dev_24h": "dev_24h"}
    out = {}
    z = {c: {s: feats[s][src] / scale[s][src] for s in feats} for c, src in cols.items()}
    for s, f in feats.items():
        g = f.copy()
        for c in cols:
            others = pd.concat([v for k, v in z[c].items() if k != s], axis=1)
            g[c] = z[c][s] - others.median(axis=1, skipna=True)
        out[s] = g
    return out
