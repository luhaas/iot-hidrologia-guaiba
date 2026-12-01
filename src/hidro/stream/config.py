"""Configuracao do streaming por variaveis de ambiente (mesmo codigo local e em Docker)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from hidro.prep.clean import PROCESSED

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
DB_PATH = Path(os.getenv("HIDRO_DB", PROCESSED / "stream.db"))


def connect(client: mqtt.Client, host: str, port: int, tentativas: int = 30, espera: float = 2.0) -> None:
    """Conecta ao broker tentando de novo: em Docker, o assinante pode subir antes do Mosquitto."""
    for i in range(tentativas):
        try:
            client.connect(host, port)
            return
        except OSError as e:
            if i == tentativas - 1:
                raise
            print(f"broker {host}:{port} indisponivel ({e}); nova tentativa em {espera:.0f} s", flush=True)
            time.sleep(espera)
