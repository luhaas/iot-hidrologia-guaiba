"""Injecao controlada de falhas em copias de series de nivel (apenas no periodo de teste).

Severidade em unidades de `s1h` = desvio-padrao das variacoes de 1 h no treino,
o que torna as falhas comparaveis entre estacoes com escalas diferentes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FAULT_TYPES = ["spike", "stuck", "drift", "noise", "missing"]


@dataclass
class FaultEvent:
    tipo: str
    inicio: int  # posicao
    fim: int     # exclusivo


# eventos por tipo e por serie de teste (~25 dias): mantem ~10% dos pontos com falha
N_PER_TYPE = {"spike": 8, "stuck": 2, "drift": 2, "noise": 2, "missing": 2}


def inject(nivel: pd.Series, s1h: float, rng: np.random.Generator, n_per_type: int | dict = N_PER_TYPE,
           types: list[str] = FAULT_TYPES) -> tuple[pd.Series, pd.Series, list[FaultEvent]]:
    """Retorna (serie com falhas, rotulo str por ponto ('' = normal), eventos)."""
    x = nivel.to_numpy(copy=True).astype(float)
    n = len(x)
    label = np.array([""] * n, dtype=object)
    events: list[FaultEvent] = []
    occupied = np.zeros(n, dtype=bool)
    margin = 12 * 6  # 6 h livres entre eventos e nas bordas

    def pick(length: int) -> int | None:
        for _ in range(200):
            i = int(rng.integers(margin, n - length - margin))
            if not occupied[max(0, i - margin): i + length + margin].any() and not np.isnan(x[i: i + length]).any():
                return i
        return None

    for tipo in types:
        for _ in range(n_per_type[tipo] if isinstance(n_per_type, dict) else n_per_type):
            if tipo == "spike":
                L = int(rng.integers(1, 3))
            elif tipo == "stuck":
                L = int(rng.integers(36, 145))     # 3 a 12 h
            elif tipo == "drift":
                L = int(rng.integers(72, 289))     # 6 a 24 h
            elif tipo == "noise":
                L = int(rng.integers(36, 145))     # 3 a 12 h
            else:  # missing
                L = int(rng.integers(12, 145))     # 1 a 12 h
            i = pick(L)
            if i is None:
                continue
            seg = slice(i, i + L)
            if tipo == "spike":
                x[seg] += rng.choice([-1, 1]) * rng.uniform(6, 12) * s1h
            elif tipo == "stuck":
                x[seg] = x[i]
            elif tipo == "drift":
                x[seg] += rng.choice([-1, 1]) * np.linspace(0, rng.uniform(6, 12) * s1h, L)
            elif tipo == "noise":
                x[seg] += rng.normal(0, rng.uniform(1.0, 2.0) * s1h / 3, L)
            else:
                x[seg] = np.nan
            label[seg] = tipo
            occupied[i: i + L] = True
            events.append(FaultEvent(tipo, i, i + L))
    return pd.Series(x, index=nivel.index), pd.Series(label, index=nivel.index), events
