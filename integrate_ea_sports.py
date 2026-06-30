"""
integrate_ea_sports.py
Procesa EA Sports FC 24 (male_players.csv) y construye la metrica de CALIDAD DE
PLANTILLA del spec (§4.1/§4.2) por seleccion nacional, usando los jugadores que
EA asigna al combinado nacional (nation_team_id presente).

Salidas (C:\\Scrapping mundial\\csv):
    ea_squad_ratings.csv     agregado por seleccion (overall, potential, edad, rep.)
    ea_players_wc2026.csv    jugadores (detalle) de las selecciones del Mundial 2026
    wc2026_master.csv        se le anexan las columnas ea_*
"""
import pandas as pd, unicodedata, re
from pathlib import Path
CSV = Path(r"C:\Scrapping mundial\csv")
SRC = Path(r"C:\Scrapping mundial\ea_sports_data\raw\fc24\male_players.csv")

USECOLS = ["fifa_version", "update_as_of", "short_name", "long_name",
           "player_positions", "overall", "potential", "age", "club_name",
           "value_eur", "nationality_name", "nation_team_id", "nation_position",
           "international_reputation"]

def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    s = re.sub(r"\b(the|ir|pr|dpr)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

# Override directo: nombre EA normalizado -> team_id (donde EA usa otra denominacion)
EA_NAME2ID = {
    "cote d ivoire": "CIV", "czech republic": "CZE", "korea republic": "KOR",
    "congo dr": "COD", "cape verde islands": "CPV", "curacao": "CUW",
    "china": "CHN", "united states": "USA",
}

print("Cargando EA FC24 (puede tardar, 92MB)...")
df = pd.read_csv(SRC, usecols=lambda c: c in USECOLS, low_memory=False)
print(f"Filas crudas: {len(df):,} | versiones: {sorted(df['fifa_version'].dropna().unique())}")

# quedarse con FC24 y el snapshot mas reciente
df = df[df["fifa_version"] == 24]
if df["update_as_of"].notna().any():
    df = df[df["update_as_of"] == df["update_as_of"].max()]
print(f"FC24 snapshot mas reciente: {len(df):,} jugadores")

# jugadores convocados al combinado nacional (EA)
nat = df[df["nation_team_id"].notna()].copy()
nat["overall"] = pd.to_numeric(nat["overall"], errors="coerce")
nat["potential"] = pd.to_numeric(nat["potential"], errors="coerce")
nat["age"] = pd.to_numeric(nat["age"], errors="coerce")
nat["international_reputation"] = pd.to_numeric(nat["international_reputation"], errors="coerce")
print(f"Jugadores en combinados nacionales: {len(nat):,} en {nat['nationality_name'].nunique()} selecciones")

# mapa nombre -> team_id (ISO3) desde team_index normalizado
name2id = {}
for _, r in pd.read_csv(CSV / "normalized/team_index.csv", dtype=str).iterrows():
    name2id[norm(r["team_name"])] = r["team_id"]
def to_id(ea_name):
    k = norm(ea_name)
    if k in EA_NAME2ID:
        return EA_NAME2ID[k]
    return name2id.get(k)

# agregado por seleccion: media de plantel y de los 11 mejores
def squad_stats(g):
    top11 = g.nlargest(11, "overall")
    return pd.Series({
        "ea_squad_size": len(g),
        "ea_overall_avg": round(g["overall"].mean(), 2),
        "ea_overall_top11": round(top11["overall"].mean(), 2),
        "ea_potential_avg": round(g["potential"].mean(), 2),
        "ea_age_avg": round(g["age"].mean(), 1),
        "ea_intl_reputation_avg": round(g["international_reputation"].mean(), 2),
    })
agg = nat.groupby("nationality_name").apply(squad_stats, include_groups=False).reset_index()
agg["team_id"] = agg["nationality_name"].map(to_id)

# Pool por nacionalidad: top-23 por overall (cubre selecciones sin combinado en EA)
allp = df.copy()
for c in ["overall", "potential", "age"]:
    allp[c] = pd.to_numeric(allp[c], errors="coerce")
def pool_stats(g):
    t23 = g.nlargest(23, "overall"); t11 = g.nlargest(11, "overall")
    return pd.Series({"ea_pool_top23_avg": round(t23["overall"].mean(), 2),
                      "ea_pool_top11_avg": round(t11["overall"].mean(), 2),
                      "ea_pool_age_avg": round(t23["age"].mean(), 1),
                      "ea_pool_size": len(g)})
pool = allp.groupby("nationality_name").apply(pool_stats, include_groups=False).reset_index()
pool["team_id"] = pool["nationality_name"].map(to_id)

ratings = pool.merge(agg.drop(columns=["nationality_name"]), on="team_id", how="left")
ratings.to_csv(CSV / "ea_squad_ratings.csv", index=False, encoding="utf-8")
print(f"ea_squad_ratings.csv: {len(ratings)} nacionalidades "
      f"({ratings['team_id'].notna().sum()} con ISO3, {agg['team_id'].notna().sum()} con combinado EA real)")

# detalle de jugadores de las 48 del Mundial 2026
wc = pd.read_csv(CSV / "wc2026_teams.csv", dtype=str)
wc_ids = set(wc["team_id"])
nat["team_id"] = nat["nationality_name"].map(to_id)
players_wc = nat[nat["team_id"].isin(wc_ids)][[
    "team_id", "nationality_name", "short_name", "long_name", "player_positions",
    "nation_position", "overall", "potential", "age", "club_name", "value_eur",
    "international_reputation"]].sort_values(["team_id", "overall"], ascending=[True, False])
players_wc.to_csv(CSV / "ea_players_wc2026.csv", index=False, encoding="utf-8")
print(f"ea_players_wc2026.csv: {len(players_wc)} jugadores de {players_wc['team_id'].nunique()} selecciones WC2026")

# anexar al master: rating combinado (combinado EA real si existe, si no el pool top23)
master = pd.read_csv(CSV / "wc2026_master.csv", dtype=str)
master = master.drop(columns=[c for c in master.columns if c.startswith("ea_")], errors="ignore")
cols_keep = ["team_id", "ea_overall_avg", "ea_overall_top11", "ea_pool_top23_avg",
             "ea_pool_top11_avg"]
master = master.merge(ratings[cols_keep], on="team_id", how="left")
for c in ["ea_overall_avg", "ea_pool_top23_avg"]:
    master[c] = pd.to_numeric(master[c], errors="coerce")
master["ea_rating"] = master["ea_overall_avg"].fillna(master["ea_pool_top23_avg"])
master["ea_rating_source"] = master["ea_overall_avg"].notna().map({True: "ea_squad", False: "pool_top23"})
master.to_csv(CSV / "wc2026_master.csv", index=False, encoding="utf-8")
print(f"wc2026_master.csv | con ea_rating: {master['ea_rating'].notna().sum()}/48 "
      f"(combinado EA: {master['ea_overall_avg'].notna().sum()}, pool: {(master['ea_rating'].notna() & master['ea_overall_avg'].isna()).sum()})")
print("\nTop 12 por rating EA combinado:")
print(master.dropna(subset=["ea_rating"]).sort_values("ea_rating", ascending=False)
      [["team_id", "ea_rating", "ea_rating_source", "fifa_rank", "elo"]].head(12).to_string(index=False))
