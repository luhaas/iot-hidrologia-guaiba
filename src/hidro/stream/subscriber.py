"""Assinante MQTT: consome a telemetria, pontua em tempo real e registra/publica alertas.

Le guaiba/+/nivel; grava leituras e alertas no SQLite (data/processed/stream.db, lido pelo dashboard)
e publica alertas em guaiba/<estacao>/alerta.
Broker e banco configuraveis por MQTT_HOST, MQTT_PORT e HIDRO_DB (ver hidro.stream.config).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt

from hidro.prep.clean import ROOT
from hidro.stream.config import DB_PATH, MQTT_HOST, MQTT_PORT, connect
from hidro.stream.detector import StreamDetector
from hidro.stream.store import EventStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=MQTT_HOST)
    ap.add_argument("--port", type=int, default=MQTT_PORT)
    ap.add_argument("--db", default=str(DB_PATH), help="arquivo SQLite dos eventos")
    a = ap.parse_args()
    stations = sorted(p.name.split("_")[0] for p in (ROOT / "models").glob("*_iforest.joblib"))
    if not stations:
        raise SystemExit("Nenhum modelo em models/. Rode antes: python -m hidro.stream.train")
    det = StreamDetector(stations)
    store = EventStore(Path(a.db))
    counts = {"leituras": 0, "anomalias": 0, "sem_comunicacao": 0}

    def on_message(client, _, msg):
        st = msg.topic.split("/")[1]
        d = json.loads(msg.payload)
        eventos = det.update(st, pd.Timestamp(d["ts"]), d["nivel"], d["chuva"])
        store.salvar(eventos)
        for ev in eventos:
            if ev["tipo"] == "leitura":
                counts["leituras"] += 1
                if ev["anomalia"]:
                    counts["anomalias"] += 1
                    client.publish(f"guaiba/{ev['estacao']}/alerta", json.dumps(ev), qos=1)
                    print(f"ALERTA anomalia {ev['estacao']} {ev['ts']} nivel={ev['nivel']:.2f} "
                          f"score={ev['score']:.3f} (limiar {ev['limiar']:.3f})", flush=True)
            else:
                counts["sem_comunicacao"] += 1
                client.publish(f"guaiba/{ev['estacao']}/alerta", json.dumps(ev), qos=1)
                print(f"ALERTA sem comunicacao {ev['estacao']} desde {ev['ultimo_ts']}", flush=True)

    def on_connect(client, *_):
        client.subscribe("guaiba/+/nivel")  # (re)assina a cada conexao: sobrevive a quedas do broker

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.on_connect = on_connect
    c.on_message = on_message
    connect(c, a.host, a.port)
    print(f"assinando guaiba/+/nivel em {a.host}:{a.port} ({len(stations)} estacoes); "
          f"execucao {store.execucao} -> {a.db}. Ctrl+C para sair", flush=True)
    try:
        c.loop_forever()
    except KeyboardInterrupt:
        print(counts)
    finally:
        store.fechar()


if __name__ == "__main__":
    main()
