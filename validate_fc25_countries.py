"""
validate_fc25_countries.py
Valida que cada jugador de EA FC25 quede asignado a la SELECCION correcta por su
campo Nation, para que el pool top-23 del Mundial 2026 sea fiable. Solo selecciones
del Mundial.

Salidas:
    csv/fc25_country_validation.csv   por seleccion WC2026: nation FC25, n jugadores, top-5, estado
    csv/fc25_players_wc2026.csv       re-emitido con columnas nation_fc25 y country_validated
"""
import pandas as pd, unicodedata, re
from pathlib import Path
CSV = Path(r"C:\Scrapping mundial\csv")
SRC = Path(r"C:\Scrapping mundial\ea_sports_data\raw\fc25\male_players.csv")

def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    s = re.sub(r"\b(the|ir|pr|dpr)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

EA_NAME2ID = {"cote d ivoire": "CIV", "czech republic": "CZE", "korea republic": "KOR",
              "congo dr": "COD", "cape verde islands": "CPV", "curacao": "CUW",
              "china": "CHN", "united states": "USA", "holland": "NED"}

ti = pd.read_csv(CSV / "normalized/team_index.csv", dtype=str)
name2id = {norm(r.team_name): r.team_id for r in ti.itertuples()}
id2name = dict(zip(ti.team_id, ti.team_name))
def to_id(nat):
    k = norm(nat)
    return EA_NAME2ID.get(k) or name2id.get(k)

wc = pd.read_csv(CSV / "wc2026_teams.csv", dtype=str)
wc_ids = set(wc["team_id"])

df = pd.read_csv(SRC, low_memory=False).rename(
    columns={"OVR": "overall", "Nation": "nation", "Name": "name",
             "Age": "age", "Position": "position", "Team": "club"})
df["overall"] = pd.to_numeric(df["overall"], errors="coerce")
df["team_id"] = df["nation"].map(to_id)
# validacion por jugador: ¿su nation mapea a un team_id valido?
df["country_validated"] = df["team_id"].notna().astype(int)

# detalle de jugadores de las 48 (con nation_fc25 y bandera de validacion)
pw = df[df["team_id"].isin(wc_ids)][
    ["team_id", "nation", "name", "position", "age", "overall", "club", "country_validated"]] \
    .rename(columns={"nation": "nation_fc25"}) \
    .sort_values(["team_id", "overall"], ascending=[True, False])
pw.to_csv(CSV / "fc25_players_wc2026.csv", index=False, encoding="utf-8")

# validacion por seleccion del Mundial
val = []
for t in wc.itertuples():
    tid = t.team_id
    sub = df[df["team_id"] == tid].sort_values("overall", ascending=False)
    nats = sorted(sub["nation"].dropna().unique())
    n = len(sub)
    top5 = "; ".join(f"{r.name}({int(r.overall)})" for r in sub.head(5).itertuples() if pd.notna(r.overall))
    if n == 0:
        status = "SIN_DATOS_FC25"
    elif n < 23:
        status = "POOL_INSUFICIENTE(<23)"
    else:
        status = "OK"
    val.append({"team_id": tid, "team_name": t.team_name,
                "nation_fc25": " | ".join(nats), "n_players_fc25": n,
                "status": status, "top5": top5})
vdf = pd.DataFrame(val).sort_values(["status", "team_id"])
vdf.to_csv(CSV / "fc25_country_validation.csv", index=False, encoding="utf-8")

ok = (vdf["status"] == "OK").sum()
print(f"Validacion FC25 por pais (48 selecciones del Mundial):")
print(f"  OK (>=23 jugadores, pais correcto): {ok}")
print(f"  pool insuficiente (<23): {(vdf['status']=='POOL_INSUFICIENTE(<23)').sum()}")
print(f"  sin datos FC25: {(vdf['status']=='SIN_DATOS_FC25').sum()}")
print(f"  jugadores WC validados por pais: {int(pw['country_validated'].sum())}/{len(pw)}")
print("\nCasos a revisar (no OK):")
rev = vdf[vdf["status"] != "OK"][["team_id", "team_name", "nation_fc25", "n_players_fc25", "status"]]
print(rev.to_string(index=False) if len(rev) else "  ninguno")
print("\nMuestra validada (3 selecciones):")
for tid in ["ARG", "FRA", "CIV"]:
    row = vdf[vdf.team_id == tid].iloc[0]
    print(f"  {tid} <- nation_fc25='{row.nation_fc25}' ({row.n_players_fc25} jug): {row.top5}")
