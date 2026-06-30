"""
integrate_fc25.py
Integra EA Sports FC 25 (mas reciente que FC24, ratings mas cercanos a las
plantillas del Mundial 2026). FC25 no marca combinado nacional, asi que se usa
el pool top-23 por nacionalidad (OVR). Prioriza las 48 selecciones del Mundial.

Salidas:
    csv/fc25_squad_ratings.csv    rating por nacionalidad (pool top-23 / top-11)
    csv/fc25_players_wc2026.csv   jugadores top de las 48 selecciones del Mundial
    wc2026_master.csv             + columnas fc25_* y squad_quality (FC25>FC24)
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

EA_NAME2ID = {  # nombre EA normalizado -> team_id (ISO3)
    "cote d ivoire": "CIV", "czech republic": "CZE", "korea republic": "KOR",
    "congo dr": "COD", "cape verde islands": "CPV", "curacao": "CUW",
    "china": "CHN", "united states": "USA", "holland": "NED",
}
name2id = {}
for _, r in pd.read_csv(CSV / "normalized/team_index.csv", dtype=str).iterrows():
    name2id[norm(r["team_name"])] = r["team_id"]
def to_id(nat):
    k = norm(nat)
    return EA_NAME2ID.get(k) or name2id.get(k)

df = pd.read_csv(SRC, low_memory=False)
df = df.rename(columns={"OVR": "overall", "Nation": "nation", "Name": "name",
                        "Age": "age", "Position": "position", "Team": "club"})
df["overall"] = pd.to_numeric(df["overall"], errors="coerce")
df["age"] = pd.to_numeric(df["age"], errors="coerce")
print(f"FC25 jugadores: {len(df):,} | nacionalidades: {df['nation'].nunique()}")

def pool(g):
    t23 = g.nlargest(23, "overall"); t11 = g.nlargest(11, "overall")
    return pd.Series({"fc25_top23_avg": round(t23["overall"].mean(), 2),
                      "fc25_top11_avg": round(t11["overall"].mean(), 2),
                      "fc25_top23_age_avg": round(t23["age"].mean(), 1),
                      "fc25_pool_size": int(len(g))})
# mapear team_id ANTES de agregar -> combina alias (p.ej. Netherlands + Holland -> NED)
df["team_id"] = df["nation"].map(to_id)
agg = df.dropna(subset=["team_id"]).groupby("team_id").apply(pool, include_groups=False).reset_index()
agg.to_csv(CSV / "fc25_squad_ratings.csv", index=False, encoding="utf-8")
print(f"fc25_squad_ratings.csv: {len(agg)} selecciones (agrupadas por team_id)")

# detalle de jugadores de las 48 del Mundial
wc = pd.read_csv(CSV / "wc2026_teams.csv", dtype=str)
pw = df[df["team_id"].isin(set(wc["team_id"]))][
    ["team_id", "nation", "name", "position", "age", "overall", "club"]] \
    .sort_values(["team_id", "overall"], ascending=[True, False])
pw.to_csv(CSV / "fc25_players_wc2026.csv", index=False, encoding="utf-8")
print(f"fc25_players_wc2026.csv: {len(pw)} jugadores de {pw['team_id'].nunique()} selecciones")

# master: anadir fc25 y crear squad_quality (prioriza FC25, mas reciente)
m = pd.read_csv(CSV / "wc2026_master.csv").drop_duplicates("team_id")  # defensivo
m = m.drop(columns=[c for c in m.columns if c.startswith("fc25_") or c in ("squad_quality","squad_quality_source")], errors="ignore")
m = m.merge(agg[["team_id", "fc25_top23_avg", "fc25_top11_avg", "fc25_pool_size"]], on="team_id", how="left")
# squad_quality: FC25 top-23 SOLO si el pool esta validado (>=23 jugadores), si no FC24
fc25_ok = pd.to_numeric(m["fc25_pool_size"], errors="coerce") >= 23
fc25_val = pd.to_numeric(m["fc25_top23_avg"], errors="coerce")
fc24_val = pd.to_numeric(m.get("ea_rating"), errors="coerce")
m["squad_quality"] = fc25_val.where(fc25_ok, fc24_val)
m["squad_quality_source"] = fc25_ok.map({True: "fc25_top23(>=23)", False: "fc24"})
m.to_csv(CSV / "wc2026_master.csv", index=False, encoding="utf-8")
print(f"wc2026_master.csv | fc25 pool>=23: {int(fc25_ok.sum())}/48 | squad_quality {m['squad_quality'].notna().sum()}/48")
print("\nTop 12 por squad_quality (FC25 top-23):")
print(m.sort_values("squad_quality", ascending=False)
      [["team_id", "squad_quality", "squad_quality_source", "fc25_top23_avg", "fifa_rank", "elo"]]
      .head(12).to_string(index=False))
