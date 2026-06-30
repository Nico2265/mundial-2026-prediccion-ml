"""
build_squad_value_history.py
=========================================================================
Reconstruye el VALOR DE MERCADO de cada seleccion A LO LARGO DEL TIEMPO a partir
de las valoraciones historicas de Transfermarkt (dcaribou/transfermarkt-datasets,
descargadas en transfermarkt_history/raw/). Asi el valor de plantel deja de ser un
snapshot 2026 y se convierte en un feature time-varying utilizable en el entrenamiento.

Proxy de "plantel": top-23 jugadores mas valiosos por nacionalidad, valorados
as-of cada mes (ultima valoracion vigente, con ventana de actividad de 18 meses).

Salida: csv/ml/squad_value_history.csv  (team_id, date[mes], sv_top23_eur, sv_log, sv_n)
=========================================================================
"""
from __future__ import annotations
import re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Scrapping mundial")
RAW = ROOT / "transfermarkt_history" / "raw"
OUT = ROOT / "csv" / "ml"
TOPN, RECENCY_M = 23, 18      # 23 jugadores, valor vigente si se actualizo <=18 meses

def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

# ---- mapa pais Transfermarkt -> team_id (ISO3) ----
ti = pd.read_csv(ROOT / "csv/normalized/team_index.csv", dtype=str)
name2id = {norm(r.team_name): r.team_id for r in ti.itertuples()}
ALIAS = {"united states": "USA", "south korea": "KOR", "korea south": "KOR",
         "north korea": "PRK", "korea north": "PRK", "ivory coast": "CIV",
         "cote d ivoire": "CIV", "czech republic": "CZE", "czechia": "CZE",
         "iran": "IRN", "russia": "RUS", "cape verde": "CPV", "cabo verde": "CPV",
         "dr congo": "COD", "congo dr": "COD", "the gambia": "GAM",
         "bosnia herzegovina": "BIH", "republic of ireland": "IRL", "ireland": "IRL",
         "curacao": "CUW", "turkey": "TUR", "turkiye": "TUR", "china": "CHN",
         "wales": "WAL", "scotland": "SCO", "england": "ENG", "northern ireland": "NIR"}
def to_id(n):
    k = norm(n)
    return ALIAS.get(k) or name2id.get(k)

players = pd.read_csv(RAW / "players.csv", usecols=["player_id", "country_of_citizenship"])
players["team_id"] = players["country_of_citizenship"].map(to_id)
players = players.dropna(subset=["team_id"])
print(f"jugadores con pais mapeado: {len(players)}  | selecciones: {players['team_id'].nunique()}")

val = pd.read_csv(RAW / "player_valuations.csv", usecols=["player_id", "date", "market_value_in_eur"])
val = val.merge(players[["player_id", "team_id"]], on="player_id")
val["date"] = pd.to_datetime(val["date"], errors="coerce")
val = val.dropna(subset=["date", "market_value_in_eur"])
val["ym"] = val["date"].dt.to_period("M")
# una valoracion por (jugador, mes): la ultima del mes
val = val.sort_values("date").groupby(["player_id", "ym"], as_index=False).tail(1)
print(f"valoraciones (pais+fecha): {len(val)}  rango {val['ym'].min()} -> {val['ym'].max()}")

GRID = pd.period_range(val["ym"].min(), val["ym"].max(), freq="M")
rows = []
for team, g in val.groupby("team_id"):
    # eventos por mes: dict ym -> {player: value}
    ev = {}
    for r in g.itertuples():
        ev.setdefault(r.ym, {})[r.player_id] = r.market_value_in_eur
    cur = {}          # player -> [value, last_update_idx]
    for i, ym in enumerate(GRID):
        if ym in ev:
            for pid, v in ev[ym].items():
                cur[pid] = [v, i]
        if not cur:
            continue
        vals = [v for v, last in cur.values() if i - last <= RECENCY_M]
        if len(vals) < 11:        # plantel insuficiente ese mes
            continue
        top = sorted(vals, reverse=True)[:TOPN]
        rows.append((team, ym.to_timestamp().date().isoformat(), float(sum(top)), len(top)))

out = pd.DataFrame(rows, columns=["team_id", "date", "sv_top23_eur", "sv_n"])
out["sv_log"] = np.log1p(out["sv_top23_eur"])
out.to_csv(OUT / "squad_value_history.csv", index=False, encoding="utf-8")
print(f"\nsquad_value_history.csv: {len(out)} filas | selecciones {out['team_id'].nunique()}")
print("\nMuestra (Brasil, valor top23 en EUR por anio):")
br = out[out["team_id"] == "BRA"].copy(); br["y"] = br["date"].str[:4]
print(br.groupby("y")["sv_top23_eur"].max().apply(lambda x: f"{x/1e6:.0f}M").tail(8).to_string())
