"""Detector online: recebe leituras uma a uma (como chegariam de sensores) e pontua em tempo real.

Mantem um buffer por estacao (~26 h), calcula os MESMOS atributos causais do treino em lote
e usa o Isolation Forest treinado (models/<estacao>_iforest.joblib).
Tambem faz vigilancia de comunicacao: ausencia de mensagens != leitura incorreta.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hidro.prep.clean import ROOT
from hidro.prep.features import base_features

BUFFER = 320  # passos de 5 min (~26 h) > janela de 24 h
COMM_TIMEOUT = pd.Timedelta(minutes=15)


class StreamDetector:
    def __init__(self, stations: list[str], model_dir: Path = ROOT / "models"):
        self.models = {s: joblib.load(model_dir / f"{s}_iforest.joblib") for s in stations}
        self.buf = {s: deque(maxlen=BUFFER) for s in stations}
        self.last_z: dict[str, tuple[pd.Timestamp, dict[str, float]]] = {}
        self.last_seen: dict[str, pd.Timestamp] = {}
        self.in_outage: set[str] = set()

    def _features(self, st: str) -> pd.Series | None:
        rows = list(self.buf[st])
        df = pd.DataFrame(rows, columns=["ts", "nivel", "chuva"]).set_index("ts")
        df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="5min"))
        return base_features(df).iloc[-1]

    def update(self, st: str, ts: pd.Timestamp, nivel: float, chuva: float) -> list[dict]:
        """Processa uma leitura; devolve lista de eventos (leitura pontuada e/ou alertas de comunicacao)."""
        out: list[dict] = []
        self.buf[st].append((ts, nivel, chuva))
        self.last_seen[st] = ts
        self.in_outage.discard(st)
        if len(self.buf[st]) < 24:  # aquecimento
            return out
        f = self._features(st)
        m = self.models[st]
        z = {k: f[k] / m["scale"][k] for k in ("d_nivel", "d_1h", "dev_24h")}
        self.last_z[st] = (ts, z)
        # so usa referencia de estacoes com leitura recente (evita comparar instantes diferentes)
        others = [v for k, (t, v) in self.last_z.items() if k != st and abs(ts - t) <= pd.Timedelta(minutes=10)]
        f = f.copy()
        for ref, src in (("ref_d_nivel", "d_nivel"), ("ref_d_1h", "d_1h"), ("ref_dev_24h", "dev_24h")):
            f[ref] = z[src] - (np.median([o[src] for o in others]) if others else 0.0)
        x = f[m["cols"]].to_numpy(dtype=float)
        if np.isnan(x).any():
            return out
        score = float(m["det"].score(x[None, :])[0])
        out.append({"tipo": "leitura", "estacao": st, "ts": str(ts), "nivel": nivel, "score": score,
                    "limiar": m["thr"], "anomalia": bool(score > m["thr"]), "const_run": int(f["const_run"])})
        # silencio de OUTRAS estacoes (relogio = timestamp desta mensagem)
        for other, seen in self.last_seen.items():
            if other != st and other not in self.in_outage and ts - seen >= COMM_TIMEOUT:
                self.in_outage.add(other)
                out.append({"tipo": "sem_comunicacao", "estacao": other, "ts": str(ts),
                            "ultimo_ts": str(seen)})
        return out
