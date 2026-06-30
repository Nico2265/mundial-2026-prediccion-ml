"""
collect_statsbomb.py
Descarga datos abiertos de StatsBomb (gratuitos, GitHub) para los Mundiales
masculinos con eventos completos (2018 y 2022) y calcula xG/xGA por equipo y
partido a partir de los disparos (shot.statsbomb_xg). Sustituto abierto de FBref
para la metrica avanzada del spec (§4.1: npxG/xGA).

Salida (C:\\Scrapping mundial):
    statsbomb_data/raw/matches_43_<season>.json   listado de partidos (crudo)
    csv/statsbomb_wc_matches_xg.csv               xG por partido
    csv/statsbomb_team_xg_summary.csv             agregado por equipo (+ flag WC2026)
Nota: los ficheros de eventos (~1-2MB c/u, 128 partidos) se procesan al vuelo y
no se persisten para ahorrar disco; son re-descargables desde el mismo repo.
"""
import urllib.request, json, csv, unicodedata, re, time
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"C:\Scrapping mundial")
RAW  = ROOT / "statsbomb_data" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
CSV  = ROOT / "csv"
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SEASONS = {106: "2022", 3: "2018"}   # comp_id 43 = FIFA World Cup masculino

def get(url, retries=3):
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            if i == retries - 1:
                raise
            time.sleep(1.5 * (i + 1))

def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.lower().strip()
    s = re.sub(r"\b(the|ir|pr|dpr)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

# mapa nombre_normalizado -> team_id (ISO3) desde nuestro team_index
name2id = {}
with open(CSV / "team_index.csv".replace("team_index","normalized/team_index"), encoding="utf-8") as f:
    for row in csv.DictReader(f):
        name2id[norm(row["team_name"])] = row["team_id"]
SB_ALIASES = {"korea republic": "korea republic", "ir iran": "iran",
              "china pr": "china", "united states": "united states"}
def to_id(sb_name):
    k = norm(sb_name)
    k = SB_ALIASES.get(k, k)
    return name2id.get(k, sb_name)

wc2026 = set()
with open(CSV / "wc2026_teams.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        wc2026.add(row["team_id"])

match_rows = []
for season_id, year in SEASONS.items():
    matches = get(f"{BASE}/matches/43/{season_id}.json")
    (RAW / f"matches_43_{season_id}.json").write_text(
        json.dumps(matches, ensure_ascii=False), encoding="utf-8")
    print(f"WC {year}: {len(matches)} partidos")
    for mi, mt in enumerate(matches, 1):
        mid = mt["match_id"]
        home = mt["home_team"]["home_team_name"]; away = mt["away_team"]["away_team_name"]
        try:
            events = get(f"{BASE}/events/{mid}.json")
        except Exception as e:
            print(f"  ! evento {mid} fallo: {e}"); continue
        xg = defaultdict(float)
        fouls = defaultdict(int); yellows = defaultdict(int); reds = defaultdict(int)
        for ev in events:
            tname = ev.get("type", {}).get("name")
            team = ev.get("team", {}).get("name")
            if tname == "Shot":
                xg[team] += ev.get("shot", {}).get("statsbomb_xg", 0.0) or 0.0
            elif tname == "Foul Committed":
                fouls[team] += 1
                card = (ev.get("foul_committed", {}) or {}).get("card", {}).get("name", "")
                if card in ("Yellow Card", "Second Yellow"): yellows[team] += 1
                if card in ("Red Card", "Second Yellow"): reds[team] += 1
            elif tname == "Bad Behaviour":
                card = (ev.get("bad_behaviour", {}) or {}).get("card", {}).get("name", "")
                if card in ("Yellow Card", "Second Yellow"): yellows[team] += 1
                if card in ("Red Card", "Second Yellow"): reds[team] += 1
        match_rows.append({
            "season": year, "match_date": mt.get("match_date"),
            "stage": mt.get("competition_stage", {}).get("name", ""),
            "home_team_id": to_id(home), "away_team_id": to_id(away),
            "home_team": home, "away_team": away,
            "home_score": mt.get("home_score"), "away_score": mt.get("away_score"),
            "home_xg": round(xg.get(home, 0.0), 3), "away_xg": round(xg.get(away, 0.0), 3),
            "home_fouls": fouls.get(home, 0), "away_fouls": fouls.get(away, 0),
            "home_yellows": yellows.get(home, 0), "away_yellows": yellows.get(away, 0),
            "home_reds": reds.get(home, 0), "away_reds": reds.get(away, 0),
        })
        if mi % 16 == 0:
            print(f"  [{year}] {mi}/{len(matches)} procesados")
        time.sleep(0.05)

# CSV por partido (xG + disciplina)
cols = ["season","match_date","stage","home_team_id","away_team_id","home_team",
        "away_team","home_score","away_score","home_xg","away_xg",
        "home_fouls","away_fouls","home_yellows","away_yellows","home_reds","away_reds"]
with open(CSV / "statsbomb_wc_matches_xg.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(match_rows)

# Agregado por equipo: xG a favor/contra + disciplina (faltas/tarjetas por partido)
agg = defaultdict(lambda: {"m":0,"xgf":0.0,"xga":0.0,"gf":0,"ga":0,
                           "fouls":0,"yel":0,"red":0,"name":""})
for r in match_rows:
    for side, opp in (("home","away"), ("away","home")):
        t = r[f"{side}_team_id"]; d = agg[t]
        d["m"]+=1; d["xgf"]+=r[f"{side}_xg"]; d["xga"]+=r[f"{opp}_xg"]
        d["gf"]+=r[f"{side}_score"] or 0; d["ga"]+=r[f"{opp}_score"] or 0
        d["fouls"]+=r[f"{side}_fouls"]; d["yel"]+=r[f"{side}_yellows"]; d["red"]+=r[f"{side}_reds"]
        d["name"]=r[f"{side}_team"]
with open(CSV / "statsbomb_team_xg_summary.csv","w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["team_id","team_name","matches","xg_for_avg","xg_against_avg",
        "goals_for","goals_against","fouls_per_match","yellows_per_match","reds_per_match","in_wc2026"])
    for tid,d in sorted(agg.items(), key=lambda kv:-kv[1]["xgf"]/max(kv[1]["m"],1)):
        m_=d["m"]
        w.writerow([tid,d["name"],m_,round(d["xgf"]/m_,3),round(d["xga"]/m_,3),
                    d["gf"],d["ga"],round(d["fouls"]/m_,2),round(d["yel"]/m_,2),round(d["red"]/m_,3),
                    1 if tid in wc2026 else 0])

print(f"\nPartidos: {len(match_rows)} | equipos: {len(agg)} | WC2026: {sum(1 for t in agg if t in wc2026)}")
print(f"Disciplina total -> faltas: {sum(r['home_fouls']+r['away_fouls'] for r in match_rows)}, "
      f"amarillas: {sum(r['home_yellows']+r['away_yellows'] for r in match_rows)}, "
      f"rojas: {sum(r['home_reds']+r['away_reds'] for r in match_rows)}")
