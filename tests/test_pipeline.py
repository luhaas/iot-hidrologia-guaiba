import numpy as np
import pandas as pd

from hidro.faults.inject import FAULT_TYPES, inject
from hidro.prep.features import base_features, const_run


def synth(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    nivel = 10 + np.cumsum(rng.normal(0, 0.01, n))
    return pd.DataFrame({"nivel": nivel, "chuva": rng.exponential(0.1, n)}, index=idx)


def test_inject_labels_match_changes():
    df = synth()
    x, lab, ev = inject(df["nivel"], s1h=0.05, rng=np.random.default_rng(1), n_per_type=3)
    assert {e.tipo for e in ev} <= set(FAULT_TYPES) and len(ev) > 0
    clean = lab == ""
    # fora das janelas rotuladas a serie e identica a original
    assert np.allclose(x[clean], df["nivel"][clean])
    for e in ev:
        seg = x.iloc[e.inicio:e.fim]
        if e.tipo == "missing":
            assert seg.isna().all()
        if e.tipo == "stuck":
            assert seg.nunique() == 1


def test_inject_does_not_overlap():
    df = synth()
    _, lab, ev = inject(df["nivel"], 0.05, np.random.default_rng(2), n_per_type=4)
    spans = sorted((e.inicio, e.fim) for e in ev)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_const_run():
    s = pd.Series([1, 1, 1, 2, 2, 3.0])
    assert const_run(s).tolist() == [0, 1, 2, 0, 1, 0]


def test_features_are_causal():
    """Alterar o futuro nao muda atributos do passado (essencial p/ streaming e sem vazamento)."""
    df = synth()
    f1 = base_features(df)
    df2 = df.copy()
    df2.iloc[4000:, 0] += 5
    f2 = base_features(df2)
    cols = [c for c in f1.columns]
    pd.testing.assert_frame_equal(f1.iloc[:4000][cols], f2.iloc[:4000][cols])


def test_train_untouched_by_injection():
    """Pipeline: falhas so no teste; o treino permanece identico ao original."""
    df = synth()
    cut = df.index[int(len(df) * 0.7)]
    te = df.index >= cut
    x, lab, _ = inject(df.loc[te, "nivel"], 0.05, np.random.default_rng(3), n_per_type=2)
    df_f = df.copy()
    df_f.loc[te, "nivel"] = x.to_numpy()
    assert df_f.loc[~te, "nivel"].equals(df.loc[~te, "nivel"])
