"""
extract_injuries.py
Extrae LESIONES/BAJAS por seleccion del Mundial 2026 desde el HTML del plantel de
Transfermarkt ya descargado (sin nuevas peticiones). Calcula el squad_loss_ratio
del spec (§5.1) = valor de los jugadores lesionados / valor total del plantel.
Solo selecciones del Mundial 2026.

Salidas:
    csv/transfermarkt_injuries.csv        agregado por seleccion (squad_loss_ratio)
    csv/transfermarkt_injured_players.csv  detalle por jugador lesionado
    wc2026_master.csv                      + columnas squad_loss_ratio / n_injured
"""
import re, csv, math
from pathlib import Path
ROOT = Path(r"C:\Scrapping mundial")
RAW  = ROOT / "transfermarkt_data" / "raw"
CSV  = ROOT / "csv"

# Los tooltips de baja en TM SIEMPRE acaban en "- Return expected/unknown".
# Es el discriminador preciso (evita falsos positivos tipo "Southampton", "South Korea").
INJ = re.compile(r'title="([^"]*-\s*Return\s+(?:expected|unknown)[^"]*)"', re.I)
VAL = re.compile(r'/marktwertverlauf/spieler/(\d+)">\s*€([\d.,]+)(bn|m|k|Th\.)?', re.I)
NAME = re.compile(r'/profil/spieler/\d+"[^>]*>\s*([^<]+?)\s*<')

def to_m(num, suf):
    v = float(num.replace(",", "")); s = (suf or "").lower()
    return v*1000 if s == "bn" else v if s == "m" else v/1000 if s in ("k", "th.") else v/1e6

# valor total por equipo (mismo origen -> ratio consistente)
totals = {r["team_id"]: float(r["total_market_value_eur_m"] or 0)
          for r in csv.DictReader(open(CSV / "transfermarkt_squad_values.csv", encoding="utf-8"))}
wc = list(csv.DictReader(open(CSV / "wc2026_teams.csv", encoding="utf-8")))

team_rows, player_rows = [], []
for tm in wc:
    tid, tname = tm["team_id"], tm["team_name"]
    f = RAW / f"{tid}.html"
    if not f.exists():
        continue
    html = f.read_text(encoding="utf-8", errors="replace")
    rows = re.split(r'<tr class="(?:odd|even)">', html)
    inj_value_m, injured = 0.0, []
    for r in rows:
        if not INJ.search(r):
            continue
        v = VAL.search(r); n = NAME.search(r)
        if not v:
            continue
        val_m = to_m(v.group(2), v.group(3))
        reason = INJ.search(r).group(1).strip()
        pname = (n.group(1).strip() if n else "?")
        inj_value_m += val_m
        injured.append((pname, val_m, reason))
        player_rows.append({"team_id": tid, "team_name": tname, "player": pname,
                            "market_value_eur_m": round(val_m, 2), "reason": reason})
    total_m = totals.get(tid, 0.0)
    ratio = round(inj_value_m / total_m, 4) if total_m > 0 else 0.0
    team_rows.append({"team_id": tid, "team_name": tname, "n_injured": len(injured),
                      "injured_value_eur_m": round(inj_value_m, 2),
                      "total_value_eur_m": round(total_m, 2), "squad_loss_ratio": ratio})

with open(CSV / "transfermarkt_injuries.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["team_id","team_name","n_injured","injured_value_eur_m",
                                      "total_value_eur_m","squad_loss_ratio"])
    w.writeheader(); w.writerows(team_rows)
with open(CSV / "transfermarkt_injured_players.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["team_id","team_name","player","market_value_eur_m","reason"])
    w.writeheader(); w.writerows(player_rows)

# anexar al master
import pandas as pd
m = pd.read_csv(CSV / "wc2026_master.csv")
inj = pd.DataFrame(team_rows)[["team_id","n_injured","squad_loss_ratio"]]
m = m.drop(columns=[c for c in ("n_injured","squad_loss_ratio") if c in m.columns], errors="ignore")
m = m.merge(inj, on="team_id", how="left")
m.to_csv(CSV / "wc2026_master.csv", index=False, encoding="utf-8")

n_with = sum(1 for r in team_rows if r["n_injured"] > 0)
print(f"Selecciones procesadas: {len(team_rows)}/48 | con lesionados: {n_with}")
print(f"Jugadores lesionados detectados: {len(player_rows)}")
print("\nMayor squad_loss_ratio (impacto de bajas):")
for r in sorted(team_rows, key=lambda x: -x["squad_loss_ratio"])[:8]:
    if r["n_injured"]:
        print(f"  {r['team_id']}: {r['n_injured']} bajas, €{r['injured_value_eur_m']:.1f}m, ratio={r['squad_loss_ratio']}")
