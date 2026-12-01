"""Testes do streaming: paridade lote x tempo real e persistencia dos eventos em SQLite."""
import joblib
import numpy as np
import pandas as pd

from hidro.models.detectors import IForest
from hidro.prep.features import FEATURE_SETS, base_features
from hidro.stream.detector import StreamDetector
from hidro.stream.store import EventStore, ler_alertas, ler_leituras, ultima_execucao


def synth(n=700, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    nivel = 10 + np.cumsum(rng.normal(0, 0.01, n))
    return pd.DataFrame({"nivel": nivel, "chuva": rng.exponential(0.1, n)}, index=idx)


def test_stream_score_igual_ao_lote(tmp_path):
    """O detector online, leitura a leitura, deve dar o mesmo score que os atributos calculados em lote."""
    df = synth()
    cols = FEATURE_SETS["completo"]
    f = base_features(df)
    scale = f[["d_nivel", "d_1h", "dev_24h"]].std()
    # uma unica estacao: sem outras estacoes, a referencia e a propria variavel padronizada
    for ref, src in (("ref_d_nivel", "d_nivel"), ("ref_d_1h", "d_1h"), ("ref_dev_24h", "dev_24h")):
        f[ref] = f[src] / scale[src]
    X = f[cols].dropna().to_numpy()
    det = IForest().fit(X)
    joblib.dump({"det": det, "thr": 0.6, "cols": cols, "s1h": 0.05, "scale": scale.to_dict()},
                tmp_path / "EST-1_iforest.joblib")

    sd = StreamDetector(["EST-1"], model_dir=tmp_path)
    online = {}
    for ts, row in df.iterrows():
        for ev in sd.update("EST-1", ts, row["nivel"], row["chuva"]):
            online[ts] = ev["score"]
    ts_cmp = [t for t in df.index[400:] if t in online]  # buffer (~26 h) ja cobre a janela de 24 h
    lote = det.score(f.loc[ts_cmp, cols].to_numpy())
    assert len(ts_cmp) > 250
    assert np.allclose([online[t] for t in ts_cmp], lote)


def test_event_store_grava_leituras_e_alertas(tmp_path):
    db = tmp_path / "stream.db"
    store = EventStore(db)
    store.salvar([
        {"tipo": "leitura", "estacao": "A", "ts": "2026-01-01 00:00:00", "nivel": 1.0, "score": 0.4,
         "limiar": 0.5, "anomalia": False, "const_run": 0},
        {"tipo": "leitura", "estacao": "A", "ts": "2026-01-01 00:05:00", "nivel": 9.0, "score": 0.8,
         "limiar": 0.5, "anomalia": True, "const_run": 0},
        {"tipo": "sem_comunicacao", "estacao": "B", "ts": "2026-01-01 00:05:00", "ultimo_ts": "2026-01-01 23:50:00"},
    ])
    store.fechar()
    ex = ultima_execucao(db)
    assert ex == store.execucao
    lei, alr = ler_leituras(db, ex), ler_alertas(db, ex)
    assert len(lei) == 2 and lei["anomalia"].tolist() == [False, True]
    assert sorted(alr["tipo"]) == ["anomalia", "sem_comunicacao"]
    # nova execucao nao mistura com a anterior
    EventStore(db).fechar()
    assert ultima_execucao(db) == ex + 1 and ler_leituras(db, ex + 1).empty
