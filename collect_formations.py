"""
collect_formations.py
Extrae las FORMACIONES tacticas de los Mundiales 2018/2022 (StatsBomb, evento
"Starting XI" -> tactics.formation) y construye:
  1) la formacion de cada equipo por partido (+ resultado),
  2) el resumen de rendimiento por formacion,
  3) la MATRIZ DE VENTAJA formacion-vs-formacion (A sobre B y viceversa).

Nota: el Mundial 2026 esta en curso y StatsBomb aun no publica sus eventos, asi
que las formaciones de 2026 no estan disponibles; se usa 2018/2022 como base de
conocimiento tactico (que formacion rinde mejor y contra cuales).

Salidas (csv/):
    statsbomb_formations.csv     formacion por equipo y partido
    formation_summary.csv        rendimiento global por formacion
    formation_matchups.csv       ventaja A-vs-B (ambos sentidos)
"""
import urllib.request, json, csv, time, unicodedata, re
from collections import defaultdict
from pathlib import Path

CSV = Path(r"C:\Scrapping mundial\csv")
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SEASONS = {106: "2022", 3: "2018"}

def get(url, retries=3):
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if i == retries - 1: raise
            time.sleep(1.5 * (i + 1))

def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    s = re.sub(r"\b(the|ir|pr|dpr)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
name2id = {}
import pandas as pd
for _, r in pd.read_csv(CSV / "normalized/team_index.csv", dtype=str).iterrows():
    name2id[norm(r["team_name"])] = r["team_id"]
SB_ALIAS = {"china pr": "china"}
def to_id(n):
    k = norm(n); return name2id.get(SB_ALIAS.get(k, k), n)

def result(gf, ga):
    return "W" if gf > ga else ("L" if gf < ga else "D")
PTS = {"W": 3, "D": 1, "L": 0}

rows = []
for season_id, year in SEASONS.items():
    matches = get(f"{BASE}/matches/43/{season_id}.json")
    print(f"WC {year}: {len(matches)} partidos")
    for mi, mt in enumerate(matches, 1):
        mid = mt["match_id"]
        home, away = mt["home_team"]["home_team_name"], mt["away_team"]["away_team_name"]
        hs, as_ = mt.get("home_score"), mt.get("away_score")
        try:
            events = get(f"{BASE}/events/{mid}.json")
        except Exception as e:
            print(f"  ! evento {mid}: {e}"); continue
        form = {}
        for ev in events:
            if ev.get("type", {}).get("name") == "Starting XI":
                t = ev.get("team", {}).get("name")
                f = ev.get("tactics", {}).get("formation")
                if t and f: form[t] = str(f)
            if len(form) == 2: break
        if home in form and away in form and hs is not None:
            rows.append({"season": year, "match_date": mt.get("match_date"),
                         "stage": mt.get("competition_stage", {}).get("name", ""),
                         "team_id": to_id(home), "team": home, "formation": form[home],
                         "opp_id": to_id(away), "opponent": away, "opp_formation": form[away],
                         "gf": hs, "ga": as_, "result": result(hs, as_)})
            rows.append({"season": year, "match_date": mt.get("match_date"),
                         "stage": mt.get("competition_stage", {}).get("name", ""),
                         "team_id": to_id(away), "team": away, "formation": form[away],
                         "opp_id": to_id(home), "opponent": home, "opp_formation": form[home],
                         "gf": as_, "ga": hs, "result": result(as_, hs)})
        if mi % 16 == 0: print(f"  [{year}] {mi}/{len(matches)}")
        time.sleep(0.04)

# 1) formacion por equipo-partido
cols = ["season","match_date","stage","team_id","team","formation","opp_id",
        "opponent","opp_formation","gf","ga","result"]
with open(CSV / "statsbomb_formations.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)

# 2) resumen por formacion
fs = defaultdict(lambda: {"m":0,"pts":0,"gf":0,"ga":0,"W":0,"D":0,"L":0})
for r in rows:
    d=fs[r["formation"]]; d["m"]+=1; d["pts"]+=PTS[r["result"]]
    d["gf"]+=r["gf"]; d["ga"]+=r["ga"]; d[r["result"]]+=1
with open(CSV / "formation_summary.csv","w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["formation","matches","wins","draws","losses","ppg","win_pct","gf_avg","ga_avg"])
    for form,d in sorted(fs.items(), key=lambda kv:-kv[1]["pts"]/max(kv[1]["m"],1)):
        m_=d["m"]; w.writerow([form,m_,d["W"],d["D"],d["L"],round(d["pts"]/m_,2),
            round(100*d["W"]/m_,1),round(d["gf"]/m_,2),round(d["ga"]/m_,2)])

# 3) matriz de ventaja A-vs-B (desde la perspectiva de A) -> incluye ambos sentidos
mm = defaultdict(lambda: {"m":0,"pts":0,"W":0,"D":0,"L":0,"gf":0,"ga":0})
for r in rows:
    k=(r["formation"], r["opp_formation"])
    d=mm[k]; d["m"]+=1; d["pts"]+=PTS[r["result"]]; d[r["result"]]+=1; d["gf"]+=r["gf"]; d["ga"]+=r["ga"]
with open(CSV / "formation_matchups.csv","w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["formation","vs_formation","matches","wins","draws","losses",
                                 "ppg","win_pct","gf_avg","ga_avg"])
    for (fa,fb),d in sorted(mm.items(), key=lambda kv:(-kv[1]["m"],-kv[1]["pts"]/max(kv[1]["m"],1))):
        m_=d["m"]; w.writerow([fa,fb,m_,d["W"],d["D"],d["L"],round(d["pts"]/m_,2),
            round(100*d["W"]/m_,1),round(d["gf"]/m_,2),round(d["ga"]/m_,2)])

print(f"\nRegistros equipo-partido: {len(rows)} | formaciones distintas: {len(fs)} | pares A-vs-B: {len(mm)}")
print("\nTop formaciones por PPG (>=8 partidos):")
for form,d in sorted(fs.items(), key=lambda kv:-kv[1]["pts"]/max(kv[1]["m"],1)):
    if d["m"]>=8: print(f"  {form:6} {d['m']:3}p  PPG={d['pts']/d['m']:.2f}  W%={100*d['W']/d['m']:.0f}  GF={d['gf']/d['m']:.2f} GA={d['ga']/d['m']:.2f}")
