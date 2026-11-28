"""Assinante MQTT: consome a telemetria, pontua em tempo real e registra/publica alertas.

Le guaiba/+/nivel; escreve eventos em data/processed/stream_eventos.jsonl (lido pelo dashboard)
e publica alertas em guaiba/<estacao>/alerta.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
import paho.mqtt.client as mqtt

from hidro.prep.clean import PROCESSED, ROOT
from hidro.stream.detector import StreamDetector

OUT = PROCESSED / "stream_eventos.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    a = ap.parse_args()
    stations = sorted(p.name.split("_")[0] for p in (ROOT / "models").glob("*_iforest.joblib"))
    det = StreamDetector(stations)
    OUT.write_text("")
    f = OUT.open("a")
    counts = {"leituras": 0, "anomalias": 0, "sem_comunicacao": 0}

    def on_message(client, _, msg):
        st = msg.topic.split("/")[1]
        d = json.loads(msg.payload)
        for ev in det.update(st, pd.Timestamp(d["ts"]), d["nivel"], d["chuva"]):
            f.write(json.dumps(ev) + "\n")
            f.flush()
            if ev["tipo"] == "leitura":
                counts["leituras"] += 1
                if ev["anomalia"]:
                    counts["anomalias"] += 1
                    client.publish(f"guaiba/{ev['estacao']}/alerta", json.dumps(ev))
                    print(f"ALERTA anomalia {ev['estacao']} {ev['ts']} nivel={ev['nivel']:.2f} "
                          f"score={ev['score']:.3f} (limiar {ev['limiar']:.3f})", flush=True)
            else:
                counts["sem_comunicacao"] += 1
                client.publish(f"guaiba/{ev['estacao']}/alerta", json.dumps(ev))
                print(f"ALERTA sem comunicacao {ev['estacao']} desde {ev['ultimo_ts']}", flush=True)

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.on_message = on_message
    c.connect(a.host, a.port)
    c.subscribe("guaiba/+/nivel")
    print(f"assinando guaiba/+/nivel ({len(stations)} estacoes)... Ctrl+C para sair")
    try:
        c.loop_forever()
    except KeyboardInterrupt:
        print(counts)


if __name__ == "__main__":
    main()
