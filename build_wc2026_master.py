"""
build_wc2026_master.py
Consolida TODOS los datasets recolectados en una tabla maestra de las 48
selecciones del Mundial 2026 (prioridad solicitada): valor de mercado, edad,
xG/xGA (StatsBomb), ranking FIFA y Elo mas recientes.
Salida: csv/wc2026_master.csv
"""
import pandas as pd
from pathlib import Path
CSV = Path(r"C:\Scrapping mundial\csv")

wc  = pd.read_csv(CSV / "wc2026_teams.csv", dtype=str)
tm  = pd.read_csv(CSV / "transfermarkt_squad_values.csv", dtype=str)
sb  = pd.read_csv(CSV / "statsbomb_team_xg_summary.csv", dtype=str)
fifa = pd.read_csv(CSV / "normalized/fifa_rankings.csv", dtype=str)
m    = pd.read_csv(CSV / "normalized/matches.csv", dtype=str)

# FIFA mas reciente por equipo
fifa = fifa.sort_values("date")
fifa_last = fifa.groupby("team_id").tail(1)[["team_id", "fifa_rank", "fifa_points", "date"]] \
    .rename(columns={"date": "fifa_date"})

# Elo mas reciente por equipo (de cualquier lado del partido)
home = m[["date", "home_team_id", "home_elo"]].rename(
    columns={"home_team_id": "team_id", "home_elo": "elo"})
away = m[["date", "away_team_id", "away_elo"]].rename(
    columns={"away_team_id": "team_id", "away_elo": "elo"})
elo = pd.concat([home, away]).dropna(subset=["elo"]).sort_values("date")
elo_last = elo.groupby("team_id").tail(1)[["team_id", "elo", "date"]] \
    .rename(columns={"date": "elo_date"})

out = (wc.merge(tm[["team_id", "total_market_value_eur_m", "value_log",
                    "squad_size", "avg_age"]], on="team_id", how="left")
         .merge(sb[["team_id", "xg_for_avg", "xg_against_avg", "matches"]]
                .rename(columns={"matches": "sb_wc_matches"}), on="team_id", how="left")
         .merge(fifa_last, on="team_id", how="left")
         .merge(elo_last, on="team_id", how="left"))

out["total_market_value_eur_m"] = pd.to_numeric(out["total_market_value_eur_m"], errors="coerce")
out = out.sort_values("total_market_value_eur_m", ascending=False)
out.to_csv(CSV / "wc2026_master.csv", index=False, encoding="utf-8")

print(f"wc2026_master.csv: {len(out)} selecciones")
print("Cobertura -> Transfermarkt:", out['value_log'].notna().sum(),
      "| StatsBomb xG:", out['xg_for_avg'].notna().sum(),
      "| FIFA:", out['fifa_rank'].notna().sum(),
      "| Elo:", out['elo'].notna().sum())
print("\nTop 12 por valor de mercado:")
cols = ["team_id","confederation","total_market_value_eur_m","fifa_rank","elo","xg_for_avg"]
print(out[cols].head(12).to_string(index=False))
