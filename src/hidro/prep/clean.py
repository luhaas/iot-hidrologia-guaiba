"""Carga e padronizacao das series brutas da Defesa Civil RS.

Principios: preservar o bruto (data/raw), nao imputar lacunas (a ausencia e
informacao: falha de comunicacao != leitura incorreta) e usar grade fixa de 5 min.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
STEP = pd.Timedelta(minutes=5)
RENAME = {"rio_nivel": "nivel", "chuva_mm": "chuva"}
# Limites fisicamente plausiveis (m / mm por 5 min). Ex.: 21474836.47 = INT32_MAX/100, valor
# sentinela de erro do datalogger observado na DCRS-00044 (falha real de sensor).
NIVEL_RANGE = (-50.0, 2000.0)
CHUVA_MAX = 200.0


def load_station(code: str, raw_dir: Path = RAW) -> tuple[pd.DataFrame, dict]:
    """Retorna (df em grade de 5 min com colunas nivel/chuva, contadores de qualidade)."""
    items = json.loads((raw_dir / f"defesacivil_{code}.json").read_text())
    df = pd.DataFrame(items)
    df["ts"] = pd.to_datetime(df["ts"])
    n_raw = len(df)
    n_dup = int(df.duplicated("ts").sum())
    df = df.drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    df = df[list(RENAME)].rename(columns=RENAME).astype(float)
    bad_n = (df["nivel"] < NIVEL_RANGE[0]) | (df["nivel"] > NIVEL_RANGE[1])
    bad_c = (df["chuva"] < 0) | (df["chuva"] > CHUVA_MAX)
    n_impl = int(bad_n.sum() + bad_c.sum())
    df.loc[bad_n, "nivel"] = np.nan
    df.loc[bad_c, "chuva"] = np.nan
    grid = pd.date_range(df.index.min().ceil("5min"), df.index.max().floor("5min"), freq=STEP)
    df = df.reindex(grid)
    df.index.name = "ts"
    return df, {"n_raw": n_raw, "n_duplicados": n_dup, "n_implausiveis": n_impl}


def run_lengths(mask: np.ndarray) -> list[int]:
    """Comprimentos das sequencias consecutivas de True."""
    out, cur = [], 0
    for v in mask:
        if v:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def quality_report(code: str, df: pd.DataFrame, counters: dict, meta: dict) -> dict:
    nivel = df["nivel"]
    missing = nivel.isna().to_numpy()
    gaps = run_lengths(missing)
    same = (nivel.diff() == 0).to_numpy()  # repetiu o valor anterior
    const = run_lengths(same)
    return {
        "estacao": code,
        "nome": meta.get("nome", ""),
        "bacia": meta.get("bacia", ""),
        "inicio": df.index.min(),
        "fim": df.index.max(),
        "n_esperado": len(df),
        "pct_ausente_nivel": round(100 * missing.mean(), 3),
        "pct_ausente_chuva": round(100 * df["chuva"].isna().mean(), 3),
        "n_duplicados": counters["n_duplicados"],
        "n_valores_implausiveis": counters["n_implausiveis"],
        "n_gaps_ge_1h": int(sum(g >= 12 for g in gaps)),
        "maior_gap_h": round(max(gaps, default=0) * 5 / 60, 2),
        "n_const_ge_6h": int(sum(c >= 72 for c in const)),
        "maior_const_h": round(max(const, default=0) * 5 / 60, 2),
        "pct_repeticao": round(100 * np.nanmean(same), 2),
        "nivel_min": nivel.min(),
        "nivel_max": nivel.max(),
        "nivel_std": round(nivel.std(), 4),
        "chuva_total_mm": round(df["chuva"].sum(), 1),
    }
