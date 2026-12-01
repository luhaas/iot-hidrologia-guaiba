"""Publicador MQTT: reproduz (replay) as series como se fossem sensores publicando telemetria.

Topico: guaiba/<estacao>/nivel   Payload JSON: {"ts","nivel","chuva"}
Um 'tick' = um passo de 5 min de todas as estacoes. --rate controla ticks por segundo.
Falhas ao vivo (demo): --fault tipo:estacao:tick_inicio:duracao_ticks   (spike|stuck|drift|missing)
  ex.: --fault stuck:DCRS-00001:150:60   congela o sensor por 60 ticks (5 h simuladas)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt

from hidro.eval.run_experiments import TRAIN_FRAC, load_all
from hidro.stream.config import MQTT_HOST, MQTT_PORT, connect


def apply_faults(vals: dict[str, np.ndarray], faults: list[str], s1h: dict[str, float]) -> None:
    for spec in faults:
        tipo, st, start, dur = spec.split(":")
        a, d = int(start), int(dur)
        x = vals[st]
        seg = slice(a, a + d)
        if tipo == "stuck":
            x[seg] = x[a]
        elif tipo == "spike":
            x[seg] += 10 * s1h[st]
        elif tipo == "drift":
            x[seg] += np.linspace(0, 10 * s1h[st], len(x[seg]))
        elif tipo == "missing":
            x[seg] = np.nan
        else:
            raise SystemExit(f"falha desconhecida: {tipo}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=MQTT_HOST)
    ap.add_argument("--port", type=int, default=MQTT_PORT)
    ap.add_argument("--rate", type=float, default=5, help="ticks (passos de 5 min) por segundo; acima de ~10 o assinante pode perder mensagens QoS 0")
    ap.add_argument("--start", type=int, default=0, help="tick inicial dentro do periodo de teste")
    ap.add_argument("--ticks", type=int, default=600)
    ap.add_argument("--fault", action="append", default=[])
    a = ap.parse_args()

    series = load_all()
    cut = next(iter(series.values())).index[int(len(next(iter(series.values()))) * TRAIN_FRAC)]
    test = {s: d[d.index >= cut] for s, d in series.items()}
    idx = next(iter(test.values())).index
    vals = {s: d["nivel"].to_numpy(copy=True) for s, d in test.items()}
    rain = {s: d["chuva"].to_numpy() for s, d in test.items()}
    tr = {s: d[d.index < cut]["nivel"] for s, d in series.items()}
    s1h = {s: float((x - x.shift(12)).std()) for s, x in tr.items()}
    apply_faults(vals, a.fault, s1h)

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    connect(c, a.host, a.port)
    c.loop_start()
    print(f"publicando {len(series)} estacoes, {a.ticks} ticks a {a.rate}/s (falhas: {a.fault or 'nenhuma'})")
    for t in range(a.start, min(a.start + a.ticks, len(idx))):
        for s in vals:
            v = vals[s][t]
            if np.isnan(v):  # sensor/enlace silencioso: nao publica nada
                continue
            payload = {"ts": str(idx[t]), "nivel": float(v), "chuva": float(np.nan_to_num(rain[s][t]))}
            c.publish(f"guaiba/{s}/nivel", json.dumps(payload), qos=0)
        time.sleep(1 / a.rate)
    c.loop_stop()
    c.disconnect()


if __name__ == "__main__":
    main()
