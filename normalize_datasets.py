"""
normalize_datasets.py
Armoniza TODOS los datasets recolectados bajo un esquema canonico unico para que
no haya conflictos de validacion ni de reconocimiento de variables:

  * Clave canonica de equipo:  team_id  = codigo ISO3 (estilo spec: ARG, BRA, ESP).
      - eloratings usa codigos de 2 letras (ES, AR) -> se mapean a ISO3 por nombre.
      - FIFA ya trae countryCode ISO3 -> es la fuente canonica de team_id.
  * Fechas: ISO 'YYYY-MM-DD'. eloratings marca dia/mes desconocido con '00'
            -> se imputa a 01 y se marca date_imputed=1.
  * Nombres de columnas: snake_case consistente entre datasets.
  * Tipos: numericos con punto decimal; categoricas en minuscula.

Entradas (C:\\Scrapping mundial\\csv):
    elo_team_index.csv, matches_elo.csv, fifa_rankings.csv
Salidas (C:\\Scrapping mundial\\csv\\normalized):
    team_index.csv, matches.csv, fifa_rankings.csv,
    team_crosswalk.csv, unmatched_teams.csv, DATA_DICTIONARY.md
"""
from __future__ import annotations
import re, unicodedata, sys
from pathlib import Path
import pandas as pd

CSV = Path(r"C:\Scrapping mundial\csv")
OUT = CSV / "normalized"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Normalizacion de nombres de equipo + alias eloratings <-> FIFA
# ---------------------------------------------------------------------------
def norm_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")  # quita acentos
    s = s.lower().strip()
    s = re.sub(r"\b(the|ir|pr|dpr)\b", " ", s)         # articulos/prefijos comunes
    s = re.sub(r"[^a-z0-9]+", " ", s)                  # puntuacion -> espacio
    s = re.sub(r"\s+", " ", s).strip()
    return s

# alias: nombre_normalizado_eloratings -> nombre_normalizado_FIFA
ALIASES = {
    "ivory coast": "cote divoire",
    "south korea": "korea republic",
    "north korea": "korea",          # FIFA: "Korea DPR" -> norm "korea"
    "usa": "united states",
    "china": "china",                 # FIFA "China PR" -> norm "china"
    "czechia": "czech republic",
    "cape verde": "cabo verde",
    "turkey": "turkiye",
    "gambia": "gambia",
    "dr congo": "congo dr",
    "congo kinshasa": "congo dr",
    "congo brazzaville": "congo",
    "republic of ireland": "ireland",
    "brunei": "brunei darussalam",
    "east timor": "timor leste",
    "swaziland": "eswatini",
    "macedonia": "north macedonia",
    "eastern samoa": "american samoa",
    "western samoa": "samoa",
    "st kitts and nevis": "saint kitts and nevis",
    "st lucia": "saint lucia",
    "st vincent and the grenadines": "saint vincent and the grenadines",
}

def canon_key(name: str) -> str:
    n = norm_name(name)
    return ALIASES.get(n, n)

# Override determinista por código eloratings -> ISO3 (miembros FIFA reales cuyo
# nombre no casa por normalización: tildes/encoding o denominación FIFA distinta).
CODE_OVERRIDES = {
    "CI": "CIV",  # Ivory Coast -> Côte d'Ivoire
    "CW": "CUW",  # Curaçao
    "HK": "HKG",  # Hong Kong, China
    "KG": "KGZ",  # Kyrgyz Republic
    "MO": "MAC",  # Macau
    "TW": "TPE",  # Chinese Taipei
    "VC": "VIN",  # St Vincent and the Grenadines
}


# ---------------------------------------------------------------------------
# 1) Cargar fuentes
# ---------------------------------------------------------------------------
def load():
    elo_idx = pd.read_csv(CSV / "elo_team_index.csv", dtype=str).fillna("")
    matches = pd.read_csv(CSV / "matches_elo.csv", dtype=str).fillna("")
    fifa_path = CSV / "fifa_rankings.csv"
    fifa = pd.read_csv(fifa_path, dtype=str).fillna("") if fifa_path.exists() else None
    return elo_idx, matches, fifa


# ---------------------------------------------------------------------------
# 2) Crosswalk eloratings_code -> ISO3 (team_id canonico)
# ---------------------------------------------------------------------------
def canonicalize_fifa(fifa: pd.DataFrame):
    """Colapsa códigos FIFA duplicados para una misma nación (p.ej. Lebanon LIB/LBN)
    eligiendo como canónico el código usado en la fecha más reciente.
    Devuelve: code2canon (dict), canonkey2id (dict), iso3_conf (dict)."""
    f = fifa.copy()
    f["k"] = f["team_name"].map(canon_key)
    code2canon, canonkey2id, iso3_conf = {}, {}, {}
    for k, sub in f.groupby("k"):
        last = sub.sort_values("date").iloc[-1]
        canon = last["team_id"]
        canonkey2id[k] = canon
        iso3_conf[canon] = last["confederation"]
        for cid in sub["team_id"].unique():
            code2canon[cid] = canon
    return code2canon, canonkey2id, iso3_conf


def build_crosswalk(elo_idx: pd.DataFrame, fifa: pd.DataFrame | None):
    # mapa canon_key -> iso3 canónico (desde FIFA, fuente de ISO3)
    fifa_map = {}
    iso3_conf = {}
    code2canon = {}
    if fifa is not None:
        code2canon, canonkey2id, iso3_conf = canonicalize_fifa(fifa)
        for k, iso3 in canonkey2id.items():
            fifa_map[k] = (iso3, iso3_conf.get(iso3, ""))

    rows = []
    for _, r in elo_idx.iterrows():
        elo_code, name = r["team_code"], r["team_name"]
        key = canon_key(name)
        if elo_code in CODE_OVERRIDES:          # prioridad: override determinista
            iso3 = code2canon.get(CODE_OVERRIDES[elo_code], CODE_OVERRIDES[elo_code])
            conf = iso3_conf.get(iso3, "")
            src = "fifa"
        elif key in fifa_map:
            iso3, conf = fifa_map[key]
            src = "fifa"
        else:
            iso3, conf, src = elo_code.upper(), "", "elo_only"  # defunctas/minoritarias
        rows.append({"elo_code": elo_code, "team_name": name,
                     "team_id": iso3, "confederation": conf, "id_source": src})
    cw = pd.DataFrame(rows)
    return cw, code2canon


# ---------------------------------------------------------------------------
# 3) Fechas: imputa '-00' y marca bandera
# ---------------------------------------------------------------------------
def fix_date(s: str):
    if not isinstance(s, str) or not re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s, 1
    y, m, d = s.split("-")
    imp = 0
    if m == "00":
        m = "01"; imp = 1
    if d == "00":
        d = "01"; imp = 1
    return f"{y}-{m}-{d}", imp


# ---------------------------------------------------------------------------
# 4) Tipo de torneo -> categoria consistente
# ---------------------------------------------------------------------------
TOURN = {
    "F": "friendly", "WC": "world_cup", "WCQ": "world_cup_qualifier",
    "EC": "continental", "ECQ": "continental_qualifier", "CA": "continental",
    "AC": "continental", "AF": "continental", "GC": "continental",
    "NL": "nations_league", "CC": "confederations_cup", "OG": "olympics",
    "CO": "continental", "CQ": "continental_qualifier",
}
def tourn_type(code: str) -> str:
    return TOURN.get(code, "other")


def main():
    elo_idx, matches, fifa = load()
    if fifa is None:
        print("AVISO: fifa_rankings.csv aun no existe; normalizo solo Elo/matches.")
    cw, code2canon = build_crosswalk(elo_idx, fifa)
    code2id = dict(zip(cw["elo_code"], cw["team_id"]))

    # --- team_index canonico ---
    cw.to_csv(OUT / "team_crosswalk.csv", index=False, encoding="utf-8")
    team_index = cw[["team_id", "team_name", "elo_code", "confederation", "id_source"]] \
        .drop_duplicates("team_id").sort_values("team_id")
    team_index.to_csv(OUT / "team_index.csv", index=False, encoding="utf-8")

    unmatched = cw[cw["id_source"] == "elo_only"]
    unmatched.to_csv(OUT / "unmatched_teams.csv", index=False, encoding="utf-8")

    # --- matches normalizado ---
    m = matches.copy()
    m["home_team_id"] = m["home_team"].map(code2id).fillna(m["home_team"].str.upper())
    m["away_team_id"] = m["away_team"].map(code2id).fillna(m["away_team"].str.upper())
    m["host_team_id"] = m["host"].map(code2id).fillna(m["host"].str.upper()).where(m["host"] != "", "")
    dd = m["date"].map(fix_date)
    m["date"] = [x[0] for x in dd]
    m["date_imputed"] = [x[1] for x in dd]
    for c in ["home_score", "away_score", "home_elo", "away_elo", "home_rank", "away_rank"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m["is_neutral"] = pd.to_numeric(m["is_neutral"], errors="coerce").fillna(0).astype(int)
    m["home_advantage"] = pd.to_numeric(m["home_advantage"], errors="coerce").fillna(0).astype(int)
    m["tournament_type"] = m["tournament_code"].map(tourn_type)
    # label: 0 local, 1 empate, 2 visitante
    def lab(r):
        if pd.isna(r.home_score) or pd.isna(r.away_score):
            return pd.NA
        return 0 if r.home_score > r.away_score else (2 if r.home_score < r.away_score else 1)
    m["label"] = m.apply(lab, axis=1).astype("Int64")
    m["match_id"] = (m["date"].str.replace("-", "", regex=False) + "_"
                     + m["home_team_id"] + "_" + m["away_team_id"])

    matches_out = m[[
        "match_id", "date", "date_imputed", "home_team_id", "away_team_id",
        "home_score", "away_score", "label", "tournament_code", "tournament_type",
        "host_team_id", "is_neutral", "home_advantage",
        "home_elo", "away_elo", "home_rank", "away_rank",
    ]].sort_values("date").reset_index(drop=True)
    matches_out.to_csv(OUT / "matches.csv", index=False, encoding="utf-8")

    # --- fifa_rankings normalizado ---
    if fifa is not None:
        fr = fifa.copy()
        fr["team_id"] = fr["team_id"].map(lambda c: code2canon.get(c, c))  # colapsa LIB->LBN, etc.
        fr = fr.rename(columns={"rank": "fifa_rank", "previous_rank": "fifa_previous_rank",
                                "total_points": "fifa_points",
                                "previous_points": "fifa_previous_points"})
        for c in ["fifa_rank", "fifa_previous_rank", "fifa_points", "fifa_previous_points"]:
            fr[c] = pd.to_numeric(fr[c], errors="coerce")
        fr["confederation"] = fr["confederation"].str.upper()
        # ruptura de escala 2018 (algoritmo SUM): bandera para normalizar despues
        fr["era_post_2018"] = (pd.to_datetime(fr["date"], errors="coerce")
                               >= pd.Timestamp("2018-08-01")).astype(int)
        fr_out = fr[["date", "team_id", "team_name", "confederation",
                     "fifa_rank", "fifa_previous_rank", "fifa_points",
                     "fifa_previous_points", "era_post_2018"]] \
            .sort_values(["date", "fifa_rank"]).reset_index(drop=True)
        fr_out.to_csv(OUT / "fifa_rankings.csv", index=False, encoding="utf-8")

    # --- diccionario de datos ---
    write_dictionary(team_index, matches_out, fifa is not None)

    # --- reporte ---
    print(f"team_index : {len(team_index)} equipos ({(team_index.id_source=='fifa').sum()} con ISO3 FIFA, "
          f"{(team_index.id_source=='elo_only').sum()} solo-Elo)")
    print(f"matches    : {len(matches_out)} (con label: {matches_out['label'].notna().sum()}, "
          f"fechas imputadas: {int(matches_out['date_imputed'].sum())})")
    if fifa is not None:
        print(f"fifa       : {len(fr_out)} filas, {fr_out['team_id'].nunique()} equipos, "
              f"{fr_out['date'].nunique()} fechas")
    # cobertura del join: % de equipos en matches recientes con team_id valido (3 letras)
    recent = matches_out[matches_out["date"] >= "2018-01-01"]
    ids = pd.concat([recent["home_team_id"], recent["away_team_id"]])
    pct3 = (ids.str.len() == 3).mean() * 100
    print(f"join check : {pct3:.1f}% de los team_id en partidos >=2018 son ISO3 de 3 letras")
    print(f"\nSalidas en: {OUT}")


def write_dictionary(team_index, matches, has_fifa):
    md = ["# Diccionario de datos — datasets normalizados\n",
          "Esquema canonico comun. **Clave de unión entre datasets: `team_id` (ISO3).**\n",
          "## team_index.csv",
          "| columna | tipo | descripción |",
          "|---|---|---|",
          "| team_id | str(ISO3) | clave canónica de selección (FIFA countryCode; para defunctas, código Elo en mayúsculas) |",
          "| team_name | str | nombre en inglés |",
          "| elo_code | str(2) | código original de eloratings.net |",
          "| confederation | str | UEFA/CONMEBOL/… (vacío si solo-Elo) |",
          "| id_source | str | `fifa` (ISO3 real) o `elo_only` (defuncta/minoritaria) |\n",
          "## matches.csv  (historial de partidos + Elo, **una fila por partido**)",
          "| columna | tipo | descripción |",
          "|---|---|---|",
          "| match_id | str | `YYYYMMDD_HOME_AWAY` |",
          "| date | date | ISO YYYY-MM-DD |",
          "| date_imputed | 0/1 | 1 si día/mes era desconocido ('00') e imputado a 01 |",
          "| home_team_id, away_team_id | str(ISO3) | une con team_index |",
          "| home_score, away_score | int | marcador final (90') |",
          "| label | 0/1/2 | 0=local, 1=empate, 2=visitante (target) |",
          "| tournament_code | str | código original eloratings (F, WC, …) |",
          "| tournament_type | cat | friendly/world_cup/continental/nations_league/… |",
          "| host_team_id | str | sede (ISO3) o vacío |",
          "| is_neutral | 0/1 | sede neutral |",
          "| home_advantage | 0/1 | local juega en su país |",
          "| home_elo, away_elo | float | Elo asociado al partido (⚠ usar shift(1) para evitar leakage) |",
          "| home_rank, away_rank | int | ranking mundial Elo |\n"]
    if has_fifa:
        md += ["## fifa_rankings.csv  (ranking FIFA histórico, **una fila por equipo y fecha**)",
               "| columna | tipo | descripción |",
               "|---|---|---|",
               "| date | date | fecha de publicación |",
               "| team_id | str(ISO3) | une con team_index/matches |",
               "| team_name | str | nombre |",
               "| confederation | str | confederación |",
               "| fifa_rank, fifa_previous_rank | int | posición actual/previa |",
               "| fifa_points, fifa_previous_points | float | puntos actual/previo |",
               "| era_post_2018 | 0/1 | 1 desde 2018-08 (algoritmo SUM; normalizar escala por bloque) |\n"]
    md += ["## Notas de integración",
           "- Une cualquier par por `team_id`. Para features pre-partido del ranking FIFA,",
           "  haz *as-of join*: por cada partido toma la última fila FIFA con `date` < fecha del partido.",
           "- Normaliza `fifa_points` por separado en cada `era_post_2018` (ruptura de escala 2018).",
           "- Para Elo, usa el valor **previo** de cada selección (shift temporal) — nunca el del propio partido.\n"]
    (OUT / "DATA_DICTIONARY.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
