"""Baixa 3 meses de historico (5 min) das estacoes candidatas do Guaiba.

Uso: python scripts/download_defesacivil.py [--days 90] [--chunk 10] [--stations DCRS-00001 ...]
Salva em data/raw/defesacivil_<estacao>.json (cache; nao rebaixa se existir, use --force).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hidro.ingest.defesacivil import fetch_historic, fetch_tags_data  # noqa: E402

GUAIBA_BACIAS = {
    "RS - Sinos", "RS - Rio Caí", "RS - Rio Gravataí", "RS - Lago Guaíba",
    "RS - Baixo Jacuí", "RS - Rio Taquari-Antas", "RS - Rio Pardo",
    "RS - Rios Vacacaí - Vacacaí Mirim", "RS - Alto Jacuí",
}
FMT = "%Y-%m-%d %H:%M:%S"


def candidates() -> list[dict]:
    out = []
    for s in fetch_tags_data():
        rel = s["filter"]["relacao"]
        if s["position"]["bacia"] in GUAIBA_BACIAS and rel["tem_nivel_do_rio"]:
            out.append({"codigo": s["codigo"], "nome": (s["name"]["general"] or "").strip(),
                        "bacia": s["position"]["bacia"], "lat": s["position"]["latitude"],
                        "lon": s["position"]["longitude"]})
    return out


class RateLimiter:
    """Espaca requisicoes (compartilhado entre threads): API limita ~15 req/min por IP."""

    def __init__(self, min_interval: float = 4.3):
        self.min_interval, self._next, self._lock = min_interval, 0.0, threading.Lock()

    def wait(self):
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.min_interval
        time.sleep(delay)


LIMITER = RateLimiter()


def _chunk_job(station: str, start: datetime, end: datetime) -> list[dict]:
    LIMITER.wait()
    return fetch_historic(station, start.strftime(FMT), end.strftime(FMT), "MIN_5")


def download_many(stations: list[str], days: int, chunk: int, force: bool, workers: int = 4) -> None:
    end = datetime.now()
    start = end - timedelta(days=days - 1)  # margem: limite da API e 3 meses
    jobs, todo = {}, []
    for st in stations:
        path = ROOT / "data" / "raw" / f"defesacivil_{st}.json"
        if path.exists() and not force:
            print(st, "ja existe (cache)")
            continue
        todo.append(st)
        cur = start
        while cur < end:
            nxt = min(cur + timedelta(days=chunk), end)
            jobs[(st, cur)] = (st, cur, nxt)
            cur = nxt
    with ThreadPoolExecutor(workers) as ex:
        futs = {k: ex.submit(_chunk_job, *v) for k, v in jobs.items()}
        for st in todo:
            items = []
            for k in sorted(k for k in futs if k[0] == st):
                items += futs[k].result()
            (ROOT / "data" / "raw" / f"defesacivil_{st}.json").write_text(json.dumps(items))
            print(st, len(items), "linhas", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=85)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--stations", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true", help="so lista candidatas")
    a = ap.parse_args()
    cands = candidates()
    (ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "raw" / "candidatas.json").write_text(json.dumps(cands, ensure_ascii=False, indent=1))
    print(f"{len(cands)} candidatas na RH Guaiba com sensor de nivel")
    if a.list:
        sys.exit()
    download_many(a.stations or [c["codigo"] for c in cands], a.days, a.chunk, a.force)
