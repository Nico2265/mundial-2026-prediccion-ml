"""
collect_openfootball.py
Descarga la estructura oficial de los Mundiales (OpenFootball, JSON abierto en
GitHub): rondas/fases, fechas, marcadores (final y descanso) y goleadores.
Cubre 2018, 2022 y 2026 (este ultimo con el cuadro completo del torneo en curso).

Salida:
    openfootball_data/raw/worldcup_<year>.json   crudo
    csv/openfootball_wc_matches.csv              partidos aplanados (todas las ediciones)
"""
import urllib.request, json, csv
from pathlib import Path

ROOT = Path(r"C:\Scrapping mundial")
RAW  = ROOT / "openfootball_data" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
CSV  = ROOT / "csv"
YEARS = ["2018", "2022", "2026"]
BASE = "https://raw.githubusercontent.com/openfootball/worldcup.json/master"

rows = []
for yr in YEARS:
    with urllib.request.urlopen(f"{BASE}/{yr}/worldcup.json", timeout=40) as r:
        data = json.load(r)
    (RAW / f"worldcup_{yr}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    ms = data.get("matches", [])
    print(f"WC {yr}: {len(ms)} partidos")
    for m in ms:
        sc = m.get("score", {}) or {}
        ft = sc.get("ft") or [None, None]
        ht = sc.get("ht") or [None, None]
        g1 = "; ".join(f"{g.get('name','')} {g.get('minute','')}'" for g in (m.get("goals1") or []))
        g2 = "; ".join(f"{g.get('name','')} {g.get('minute','')}'" for g in (m.get("goals2") or []))
        rows.append({
            "year": yr, "round": m.get("round", ""), "group": m.get("group", ""),
            "date": m.get("date", ""), "time": m.get("time", ""),
            "team1": m.get("team1", ""), "team2": m.get("team2", ""),
            "ft1": ft[0], "ft2": ft[1], "ht1": ht[0], "ht2": ht[1],
            "goals_team1": g1, "goals_team2": g2,
        })

cols = ["year","round","group","date","time","team1","team2","ft1","ft2","ht1","ht2","goals_team1","goals_team2"]
with open(CSV / "openfootball_wc_matches.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(f"Total partidos volcados: {len(rows)}  -> csv/openfootball_wc_matches.csv")
