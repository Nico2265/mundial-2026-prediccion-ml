"""
collect_fifa_wc2026.py
Importa datos ACTUALIZADOS del Mundial 2026 desde la API oficial de FIFA
(api.fifa.com/api/v3). IdCompetition=17, IdSeason=285023.

Salidas (csv/):
    wc2026_matches_live.csv     104 partidos: resultado, estado, posesion, sede,
                                asistencia, penales, FORMACIONES (Home/Away Tactics)
    wc2026_standings.csv        tabla de grupos calculada de los partidos jugados
    wc2026_formations_live.csv  formacion por equipo y partido jugado (+ resultado)
    fifa_wc2026_data/raw/matches.json   respuesta cruda
También actualiza wc2026_master.csv con la formacion real usada en 2026.
"""
import urllib.request, json, csv, unicodedata, re
from collections import defaultdict
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Scrapping mundial")
RAW = ROOT / "fifa_wc2026_data" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
CSV = ROOT / "csv"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
C, S = "17", "285023"

def getj(u):
    r = urllib.request.Request(u, headers={"User-Agent": UA, "Accept": "application/json"})
    raw = urllib.request.urlopen(r, timeout=60).read()
    return json.loads(raw.decode("utf-8"))   # decodificacion UTF-8 explicita (preserva ç, ü)

def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    s = re.sub(r"\b(the|ir|pr|dpr)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
name2id = {norm(r.team_name): r.team_id for r in pd.read_csv(CSV / "normalized/team_index.csv", dtype=str).itertuples()}
ALIAS = {"korea republic": "KOR", "turkiye": "TUR", "cote d ivoire": "CIV",
         "czechia": "CZE", "cabo verde": "CPV", "congo dr": "COD", "china": "CHN",
         "curacao": "CUW"}
def to_id(n):
    k = norm(n)
    return ALIAS.get(k) or name2id.get(k) or n
def desc(x):  # campos FIFA tipo [{Locale,Description}]
    return x[0]["Description"] if isinstance(x, list) and x else (x or "")

data = getj(f"https://api.fifa.com/api/v3/calendar/matches?idCompetition={C}&idSeason={S}&count=300&language=en")
(RAW / "matches.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
ms = data["Results"]

mrows, frows = [], []
for m in ms:
    h, a = m["Home"], m["Away"]
    if not h or not a:   # partidos por definir (placeholders eliminatorias)
        hn = an = ""; hid = aid = ""
    else:
        hn, an = desc(h["TeamName"]), desc(a["TeamName"])
        hid, aid = to_id(hn), to_id(an)
    hs, as_ = m.get("HomeTeamScore"), m.get("AwayTeamScore")
    played = hs is not None and as_ is not None
    htac = (h or {}).get("Tactics", "") or ""
    atac = (a or {}).get("Tactics", "") or ""
    mrows.append({
        "id_match": m["IdMatch"], "date": (m.get("Date") or "")[:10],
        "group": desc(m.get("GroupName", "")), "stage": desc(m.get("StageName", "")),
        "matchday": m.get("MatchDay", ""), "status": m.get("MatchStatus"),
        "home_team_id": hid, "away_team_id": aid, "home_team": hn, "away_team": an,
        "home_score": hs, "away_score": as_,
        "home_pen": m.get("HomeTeamPenaltyScore"), "away_pen": m.get("AwayTeamPenaltyScore"),
        "home_formation": htac, "away_formation": atac,
        "possession_home": (m.get("BallPossession") or {}).get("Intervals", [{}])[-1].get("HomePercentage") if m.get("BallPossession") else "",
        "attendance": m.get("Attendance", ""), "stadium": desc((m.get("Stadium") or {}).get("Name", "")),
        "winner": m.get("Winner", ""),
    })
    if played and hn and an:
        for tid, t, opp, f, gf, ga in [(hid, hn, an, htac, hs, as_), (aid, an, hn, atac, as_, hs)]:
            frows.append({"date": (m.get("Date") or "")[:10], "group": desc(m.get("GroupName", "")),
                          "team_id": tid, "team": t, "formation": f, "formation_norm": f.replace("-", ""),
                          "opponent": opp, "opp_formation": (htac if t == an else atac),
                          "gf": gf, "ga": ga,
                          "result": "W" if gf > ga else ("L" if gf < ga else "D")})

mcols = list(mrows[0].keys())
with open(CSV / "wc2026_matches_live.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=mcols); w.writeheader(); w.writerows(mrows)
with open(CSV / "wc2026_formations_live.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(frows[0].keys())); w.writeheader(); w.writerows(frows)

# Standings calculados de los partidos de FASE DE GRUPOS jugados
PTS = {"W": 3, "D": 1, "L": 0}
tab = defaultdict(lambda: defaultdict(lambda: {"team": "", "P": 0, "W": 0, "D": 0, "L": 0, "GF": 0, "GA": 0, "Pts": 0}))
for m in mrows:
    if m["home_score"] is None or not m["group"] or not m["home_team_id"]:
        continue
    g = m["group"]
    for tid, t, gf, ga in [(m["home_team_id"], m["home_team"], m["home_score"], m["away_score"]),
                           (m["away_team_id"], m["away_team"], m["away_score"], m["home_score"])]:
        r = tab[g][tid]; r["team"] = t; r["P"] += 1; r["GF"] += gf; r["GA"] += ga
        res = "W" if gf > ga else ("L" if gf < ga else "D"); r[res] += 1; r["Pts"] += PTS[res]
srows = []
for g in sorted(tab):
    standing = sorted(tab[g].values(), key=lambda x: (-x["Pts"], -(x["GF"] - x["GA"]), -x["GF"]))
    for pos, r in enumerate(standing, 1):
        srows.append({"group": g, "pos": pos, "team_id": [k for k, v in tab[g].items() if v is r][0],
                      "team": r["team"], "P": r["P"], "W": r["W"], "D": r["D"], "L": r["L"],
                      "GF": r["GF"], "GA": r["GA"], "GD": r["GF"] - r["GA"], "Pts": r["Pts"]})
with open(CSV / "wc2026_standings.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["group","pos","team_id","team","P","W","D","L","GF","GA","GD","Pts"])
    w.writeheader(); w.writerows(srows)

# Actualizar master con la formacion REAL mas usada en 2026
fdf = pd.DataFrame(frows)
if len(fdf):
    pref = fdf.groupby("team_id")["formation"].agg(lambda s: s.mode().iloc[0]).rename("wc2026_formation")
    m = pd.read_csv(CSV / "wc2026_master.csv").drop_duplicates("team_id")
    m = m.drop(columns=[c for c in m.columns if c == "wc2026_formation"], errors="ignore")
    m = m.merge(pref, on="team_id", how="left")
    m.to_csv(CSV / "wc2026_master.csv", index=False, encoding="utf-8")

print(f"Partidos: {len(mrows)} | jugados: {sum(1 for r in mrows if r['home_score'] is not None)}")
print(f"Formaciones (equipo-partido jugado): {len(frows)} | grupos en tabla: {len(tab)}")
print(f"master + wc2026_formation: {fdf['team_id'].nunique() if len(fdf) else 0} selecciones")
print("\nStandings (muestra Grupos A-B):")
for r in srows:
    if r["group"] in ("Group A", "Group B"):
        print(f"  {r['group']} {r['pos']}. {r['team']:18} P{r['P']} {r['Pts']}pts GD{r['GD']:+d}")
