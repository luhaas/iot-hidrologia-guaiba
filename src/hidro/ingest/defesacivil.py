"""Cliente da API GraphQL da Rede Hidrometeorologica da Defesa Civil RS.

A API so aceita o texto EXATO das duas consultas documentadas em
https://sistemas.defesacivil.rs.gov.br/api-redehidrometeorologica
(campos e ordem fixos; valores variaveis vao em `variables`).
Limites: 120 req/min por IP; historico de no maximo 3 meses; dados a cada 5 min.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import requests

URL = "https://redehidrometeorologica.defesacivil.rs.gov.br/graphql"
CLIENT = "casa-militar-defesa-civil-rs"

TAGS_DATA_QUERY = """
query Tags_data {
  tags_data(clients: ["casa-militar-defesa-civil-rs"]) {
    qualle_meteorologia {
      codigo
      name { prefix general local }
      show
      timestamp
      position {
        bacia latitude longitude regiao altitude
        filtros { outros { crepdec { nome { value } codigo { value } } } }
      }
      data {
        rio {
          rio_alarmes { inundacao { ativo { value } status { value } } }
          rio_nome { value }
          rio_nivel { value }
          rio_nivel_tendencia { value }
          rio_area_drenagem { value }
          homologacao { relacao { valido { value } } }
        }
        chuva {
          acumulado {
            min005 { value } h001 { value } h003 { value } h006 { value }
            h012 { value } h024 { value } h048 { value } h168 { value }
          }
          homologacao { relacao { valido { value } } }
        }
        pressaoatmos {
          atual { value }
          historico { diaanterior { media { value } } diaatual { media { value } } }
          tendencia { value }
          homologacao { relacao { valido { value } } }
        }
        senstermica {
          atual { value }
          historico { diaatual { media { value } } diaanterior { media { value } } }
          tendencia { value }
          homologacao { relacao { valido { value } } }
        }
        radiacaosolar { atual { value } homologacao { relacao { valido { value } } } }
        temperatura {
          atual { value }
          historico {
            diaanterior { media { value } }
            diaatual { media { value } maxima { value } minima { value } }
          }
          tendencia { value }
          homologacao { relacao { valido { value } } }
        }
        umidade {
          atual { value }
          historico { diaanterior { media { value } } diaatual { media { value } } }
          tendencia { value }
          homologacao { relacao { valido { value } } }
        }
        vento {
          direcao { value }
          velocidade_maxima { value }
          velocidade_media { value }
          homologacao { relacao { valido { value } } }
        }
      }
      type
      filter {
        relacao {
          tem_chuva_acumulada tem_nivel_do_rio tem_pressao_atmosferica
          tem_sensacao_termica tem_umidade tem_vazao_do_rio tem_vento
        }
      }
      resource { estacao { estado { manutencao { value } } } }
    }
    proximaAtualizacaoEm
  }
}
"""

HISTORIC_QUERY = """
query Historic($stationCode: String!, $startDate: String!, $endDate: String!, $interval: QueryInterval) {
  historic(
    system: Qualle_Hidrometeorologia
    client: "casa-militar-defesa-civil-rs"
    stationCode: $stationCode
    startDate: $startDate
    endDate: $endDate
    interval: $interval
    opts: { ordenacao: ASC }
  )
}
"""


def _post(query: str, variables: dict | None = None, timeout: int = 60) -> dict:
    r = requests.post(
        URL, json={"query": query, "variables": variables or {}}, timeout=timeout
    )
    r.raise_for_status()
    payload = r.json()
    if payload.get("errors"):
        raise RuntimeError(json.dumps(payload["errors"], ensure_ascii=False)[:500])
    return payload["data"]


def fetch_tags_data() -> list[dict]:
    """Ultima leitura de todas as estacoes (metadados + valores atuais)."""
    data = _post(TAGS_DATA_QUERY)
    return data["tags_data"]["qualle_meteorologia"]


def fetch_historic(
    station: str, start: str, end: str, interval: str = "MIN_5", retries: int = 6
) -> list[dict]:
    """Serie de uma estacao. Datas 'AAAA-MM-DD HH:MM:SS' (Brasilia).

    Limite observado na pratica: 15 requisicoes/min por IP (a doc diz 120).
    Em TOO_MANY_REQUESTS espera o tempo informado pela API e tenta de novo.
    """
    vars_ = {"stationCode": station, "startDate": start, "endDate": end, "interval": interval}
    for attempt in range(retries):
        try:
            data = _post(HISTORIC_QUERY, vars_)
            return data["historic"]["items"]
        except RuntimeError as e:
            m = re.search(r"em (\d+) s", str(e))
            if "TOO_MANY_REQUESTS" in str(e) and m:
                time.sleep(int(m.group(1)) + 2)
                continue
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return []


def cache_path(raw_dir: Path, station: str, tag: str) -> Path:
    return raw_dir / f"defesacivil_{station}_{tag}.json"
