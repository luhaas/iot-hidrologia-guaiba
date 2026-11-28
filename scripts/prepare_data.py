"""Limpa os JSONs brutos, grava Parquet por estacao e o relatorio de qualidade dos dados."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hidro.prep.clean import PROCESSED, RAW, load_station, quality_report  # noqa: E402

meta = {c["codigo"]: c for c in json.loads((RAW / "candidatas.json").read_text())}
PROCESSED.mkdir(parents=True, exist_ok=True)
rows = []
for f in sorted(RAW.glob("defesacivil_DCRS-*.json")):
    code = f.stem.split("_")[1]
    df, counters = load_station(code)
    df.to_parquet(PROCESSED / f"{code}.parquet")
    rows.append(quality_report(code, df, counters, meta.get(code, {})))
    print(code, len(df))
rep = pd.DataFrame(rows)
rep.to_csv(ROOT / "results" / "qualidade_estacoes.csv", index=False)
pd.DataFrame(meta.values()).set_index("codigo").loc[rep["estacao"]].to_csv(PROCESSED / "estacoes.csv")
print(rep.drop(columns=["inicio", "fim", "nome"]).to_string())
