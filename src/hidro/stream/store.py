"""Persistencia dos eventos do streaming em SQLite.

Substitui o antigo stream_eventos.jsonl (apagado a cada execucao e relido inteiro pelo dashboard).
Cada execucao do assinante ganha um id, entao o historico de demos anteriores fica consultavel.
Modo WAL: o assinante escreve enquanto o dashboard le, sem bloqueio.

Tabelas:
  execucoes(id, inicio)
  leituras(execucao, estacao, ts, nivel, score, limiar, anomalia, const_run, recebido_em)
  alertas(execucao, tipo, estacao, ts, ultimo_ts, nivel, score, limiar, recebido_em)
    tipo = 'anomalia' (modelo) ou 'sem_comunicacao' (regra)
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS execucoes (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    inicio  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS leituras (
    execucao    INTEGER NOT NULL REFERENCES execucoes(id),
    estacao     TEXT NOT NULL,
    ts          TEXT NOT NULL,
    nivel       REAL,
    score       REAL,
    limiar      REAL,
    anomalia    INTEGER NOT NULL,
    const_run   INTEGER,
    recebido_em TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alertas (
    execucao    INTEGER NOT NULL REFERENCES execucoes(id),
    tipo        TEXT NOT NULL CHECK (tipo IN ('anomalia', 'sem_comunicacao')),
    estacao     TEXT NOT NULL,
    ts          TEXT NOT NULL,
    ultimo_ts   TEXT,
    nivel       REAL,
    score       REAL,
    limiar      REAL,
    recebido_em TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_leituras_exec_est ON leituras(execucao, estacao, ts);
CREATE INDEX IF NOT EXISTS ix_alertas_exec ON alertas(execucao, ts);
"""


def _agora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _conectar(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False, timeout=10)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    return con


class EventStore:
    """Escrita dos eventos de uma execucao do assinante (thread-safe: o paho chama de outra thread)."""

    def __init__(self, path: Path):
        self.con = _conectar(path)
        self._lock = threading.Lock()
        with self._lock, self.con:
            self.execucao = self.con.execute("INSERT INTO execucoes (inicio) VALUES (?)", (_agora(),)).lastrowid

    def salvar(self, eventos: list[dict]) -> None:
        """Grava os eventos devolvidos por StreamDetector.update (uma transacao por mensagem)."""
        if not eventos:
            return
        agora = _agora()
        with self._lock, self.con:
            for ev in eventos:
                if ev["tipo"] == "leitura":
                    self.con.execute(
                        "INSERT INTO leituras VALUES (?,?,?,?,?,?,?,?,?)",
                        (self.execucao, ev["estacao"], ev["ts"], ev["nivel"], ev["score"], ev["limiar"],
                         int(ev["anomalia"]), ev["const_run"], agora))
                    if ev["anomalia"]:
                        self.con.execute(
                            "INSERT INTO alertas VALUES (?,?,?,?,?,?,?,?,?)",
                            (self.execucao, "anomalia", ev["estacao"], ev["ts"], None, ev["nivel"],
                             ev["score"], ev["limiar"], agora))
                elif ev["tipo"] == "sem_comunicacao":
                    self.con.execute(
                        "INSERT INTO alertas VALUES (?,?,?,?,?,?,?,?,?)",
                        (self.execucao, "sem_comunicacao", ev["estacao"], ev["ts"], ev["ultimo_ts"],
                         None, None, None, agora))

    def fechar(self) -> None:
        self.con.close()


# ---------------- leitura (dashboard) ----------------

def ultima_execucao(path: Path) -> int | None:
    if not path.exists():
        return None
    with sqlite3.connect(path) as con:
        row = con.execute("SELECT MAX(id) FROM execucoes").fetchone()
    return row[0] if row else None


def ler_leituras(path: Path, execucao: int) -> pd.DataFrame:
    with sqlite3.connect(path) as con:
        df = pd.read_sql_query("SELECT * FROM leituras WHERE execucao = ? ORDER BY ts", con, params=(execucao,))
    df["anomalia"] = df["anomalia"].astype(bool)
    return df


def ler_alertas(path: Path, execucao: int) -> pd.DataFrame:
    with sqlite3.connect(path) as con:
        return pd.read_sql_query("SELECT * FROM alertas WHERE execucao = ? ORDER BY ts", con, params=(execucao,))
