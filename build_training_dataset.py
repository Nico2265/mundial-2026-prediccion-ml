"""
build_training_dataset.py
=========================================================================
Genera el DATASET DE ENTRENAMIENTO FINAL para el modelo de prediccion 1X2
(label 0=local, 1=empate, 2=visitante) del proyecto Mundial 2026.

Fuentes (SOLO datos reales ya recolectados, nada simulado):
  - csv/normalized/matches.csv         historico partido-a-partido (eloratings)
  - csv/normalized/fifa_rankings.csv   ranking FIFA historico (as-of join)
  - csv/wc2026_matches_live.csv         resultados Mundial 2026 (API oficial FIFA)
                                        -> se integran los partidos JUGADOS que
                                           aun no esten en el historico.

Filosofia (PROMPT MAESTRO + Geron Cap. 2/10/11):
  * La calidad esta en el FEATURE ENGINEERING, no en la arquitectura.
  * CERO data leakage temporal: el estado de cada equipo se actualiza DESPUES
    de emitir la fila del partido, por lo que todo feature usa solo informacion
    ANTERIOR al partido (equivale a shift(1) pero exacto para series secuenciales).
  * Variables relativas / diferenciales / derivadas (elo_diff, form_diff, ...).
  * Elo se RECALCULA cronologicamente desde los resultados reales:
      - es un feature derivado determinista (no es dato inventado),
      - cubre tambien los partidos nuevos del Mundial (que no traen Elo),
      - evita el leakage del home_elo "asociado al partido" del CSV original.

Salidas (csv/ml/):
  training_dataset.csv     una fila por partido, features pre-partido + label
  feature_manifest.csv     lista de features, grupo y nota de leakage
  matches_enriched.csv      historico + Mundial integrado (auditable)

Uso:
  python build_training_dataset.py [--start-year 1994]
=========================================================================
"""
from __future__ import annotations
import argparse
from collections import deque, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Scrapping mundial")
CSV = ROOT / "csv"
NORM = CSV / "normalized"
OUT = CSV / "ml"; OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Parametros de feature engineering
# ----------------------------------------------------------------------------
FORM_WINDOWS = [5, 10]          # ventanas de forma reciente (n partidos)
EMA_SPANS = [5, 10]             # spans para EMA de forma (resultados/goles)
H2H_K = 5                       # ultimos K enfrentamientos directos
ELO_BASE = 1500.0               # rating inicial de un equipo sin historia
ELO_HFA = 65.0                  # ventaja de localia en puntos Elo (si no neutral)
# K base por importancia de torneo (estilo World Football Elo Ratings)
ELO_K = {
    "world_cup": 60, "world_cup_qualifier": 40, "continental": 50,
    "confederations_cup": 40, "nations_league": 40, "olympics": 30,
    "friendly": 20, "other": 30,
}
# peso de importancia del partido (feature de contexto, conocido pre-partido)
TOURN_IMPORTANCE = {
    "world_cup": 1.00, "continental": 0.85, "confederations_cup": 0.75,
    "world_cup_qualifier": 0.70, "nations_league": 0.60, "olympics": 0.50,
    "friendly": 0.20, "other": 0.40,
}
HOST_2026 = {"USA", "CAN", "MEX"}   # sedes del Mundial 2026 (localia real)


# ----------------------------------------------------------------------------
# 1) Integrar resultados reales del Mundial 2026 (FIFA) que falten en el historico
# ----------------------------------------------------------------------------
def load_and_merge_matches() -> pd.DataFrame:
    m = pd.read_csv(NORM / "matches.csv", dtype=str)
    for c in ["home_score", "away_score", "label", "is_neutral",
              "home_advantage", "date_imputed", "home_rank", "away_rank"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    for c in ["home_elo", "away_elo"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    existing_ids = set(m["match_id"])

    live = pd.read_csv(CSV / "wc2026_matches_live.csv", dtype=str)
    live["home_score"] = pd.to_numeric(live["home_score"], errors="coerce")
    live["away_score"] = pd.to_numeric(live["away_score"], errors="coerce")
    # solo partidos JUGADOS con ambos equipos identificados
    played = live.dropna(subset=["home_score", "away_score"]).copy()
    played = played[(played["home_team_id"].str.len() == 3) &
                    (played["away_team_id"].str.len() == 3)]

    def mid(r):
        return f"{r['date'].replace('-', '')}_{r['home_team_id']}_{r['away_team_id']}"
    played["match_id"] = played.apply(mid, axis=1)

    new = played[~played["match_id"].isin(existing_ids)].copy()
    rows = []
    for r in new.itertuples():
        hs, as_ = int(r.home_score), int(r.away_score)
        lbl = 0 if hs > as_ else (2 if hs < as_ else 1)
        home_host = r.home_team_id in HOST_2026
        rows.append({
            "match_id": r.match_id, "date": r.date, "date_imputed": 0,
            "home_team_id": r.home_team_id, "away_team_id": r.away_team_id,
            "home_score": hs, "away_score": as_, "label": lbl,
            "tournament_code": "WC", "tournament_type": "world_cup",
            "host_team_id": "USA", "is_neutral": 0 if home_host else 1,
            "home_advantage": 1 if home_host else 0,
            "home_elo": np.nan, "away_elo": np.nan,
            "home_rank": np.nan, "away_rank": np.nan,
        })
    if rows:
        m = pd.concat([m, pd.DataFrame(rows)], ignore_index=True)
    m["date"] = pd.to_datetime(m["date"], errors="coerce")
    m = m.dropna(subset=["date", "home_team_id", "away_team_id", "label"])
    m = m.sort_values("date").reset_index(drop=True)
    print(f"[merge] historico: {len(m)-len(rows)} | Mundial integrados nuevos: {len(rows)}")
    return m


# ----------------------------------------------------------------------------
# 2) FIFA ranking as-of (ultima publicacion con fecha < fecha del partido)
# ----------------------------------------------------------------------------
def attach_fifa_asof(m: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_csv(NORM / "fifa_rankings.csv", dtype=str)
    f["date"] = pd.to_datetime(f["date"], errors="coerce")
    f["fifa_rank"] = pd.to_numeric(f["fifa_rank"], errors="coerce")
    f["fifa_points"] = pd.to_numeric(f["fifa_points"], errors="coerce")
    f = f.dropna(subset=["date", "team_id"]).sort_values("date")
    f = f[["date", "team_id", "fifa_rank", "fifa_points"]]

    def asof_side(m, side):
        left = m[["match_id", "date", f"{side}_team_id"]].rename(
            columns={f"{side}_team_id": "team_id"}).sort_values("date")
        merged = pd.merge_asof(
            left, f, on="date", by="team_id",
            direction="backward", allow_exact_matches=False)  # estricto: < fecha
        return merged.set_index("match_id")[["fifa_rank", "fifa_points"]].rename(
            columns={"fifa_rank": f"{side}_fifa_rank",
                     "fifa_points": f"{side}_fifa_points"})

    h = asof_side(m, "home"); a = asof_side(m, "away")
    m = m.set_index("match_id").join(h).join(a).reset_index()
    return m


def attach_squad_value_asof(m: pd.DataFrame) -> pd.DataFrame:
    """Valor de mercado historico de plantel (Transfermarkt) as-of, sin leakage."""
    sv_path = CSV / "ml" / "squad_value_history.csv"
    if not sv_path.exists():
        m["home_sv_log"] = np.nan; m["away_sv_log"] = np.nan
        return m
    sv = pd.read_csv(sv_path)
    sv["date"] = pd.to_datetime(sv["date"], errors="coerce")
    sv = sv.dropna(subset=["date", "team_id"]).sort_values("date")[["date", "team_id", "sv_log"]]

    def asof_side(m, side):
        left = m[["match_id", "date", f"{side}_team_id"]].rename(
            columns={f"{side}_team_id": "team_id"}).sort_values("date")
        merged = pd.merge_asof(left, sv, on="date", by="team_id", direction="backward")
        return merged.set_index("match_id")[["sv_log"]].rename(columns={"sv_log": f"{side}_sv_log"})

    m = m.set_index("match_id").join(asof_side(m, "home")).join(asof_side(m, "away")).reset_index()
    return m


# ----------------------------------------------------------------------------
# 3) Pasada cronologica: Elo propio + forma + descanso + H2H (todo pre-partido)
# ----------------------------------------------------------------------------
def chrono_features(m: pd.DataFrame) -> pd.DataFrame:
    elo = defaultdict(lambda: ELO_BASE)
    hist = defaultdict(lambda: deque(maxlen=max(FORM_WINDOWS)))   # (pts, gf, ga)
    ema_state = {}                                                 # (team, span) -> dict
    last_date = {}
    recent_dates = defaultdict(lambda: deque())                    # para congestion 30d
    h2h = defaultdict(lambda: deque(maxlen=H2H_K))                 # (a,b) -> goal_diff a-b

    def ema_get(team, span, key, default=np.nan):
        return ema_state.get((team, span), {}).get(key, default)

    def ema_update(team, span, pts, gf, ga):
        alpha = 2 / (span + 1)
        s = ema_state.setdefault((team, span), {})
        for k, v in [("pts", pts), ("gf", gf), ("ga", ga)]:
            s[k] = v if k not in s else alpha * v + (1 - alpha) * s[k]

    def form(team, w):
        d = list(hist[team])[-w:]
        if not d:
            return (np.nan, np.nan, np.nan, np.nan)
        pts = np.mean([x[0] for x in d]); gf = np.mean([x[1] for x in d])
        ga = np.mean([x[2] for x in d]); wr = np.mean([1.0 if x[0] == 3 else 0.0 for x in d])
        return (pts, gf, ga, wr)

    rows = []
    for r in m.itertuples():
        h, a = r.home_team_id, r.away_team_id
        date = r.date
        neutral = (r.is_neutral == 1)
        hfa = 0.0 if neutral else ELO_HFA

        eh, ea = elo[h], elo[a]
        exp_h = 1.0 / (1.0 + 10 ** ((ea - (eh + hfa)) / 400.0))

        feat = {"match_id": r.match_id, "date": date,
                "home_team_id": h, "away_team_id": a, "label": int(r.label),
                "home_score": int(r.home_score), "away_score": int(r.away_score),
                "goal_diff": int(r.home_score) - int(r.away_score),
                "total_goals": int(r.home_score) + int(r.away_score),
                # contexto (conocido pre-partido)
                "is_neutral": int(r.is_neutral) if not pd.isna(r.is_neutral) else 0,
                "home_advantage": int(r.home_advantage) if not pd.isna(r.home_advantage) else 0,
                "tournament_type": r.tournament_type,
                "tourn_importance": TOURN_IMPORTANCE.get(r.tournament_type, 0.4),
                # ----- Elo propio (pre-partido) -----
                "elo_home": eh, "elo_away": ea, "elo_diff": eh - ea,
                "elo_exp_home": exp_h,
                # FIFA as-of
                "home_fifa_rank": getattr(r, "home_fifa_rank", np.nan),
                "away_fifa_rank": getattr(r, "away_fifa_rank", np.nan),
                "home_fifa_points": getattr(r, "home_fifa_points", np.nan),
                "away_fifa_points": getattr(r, "away_fifa_points", np.nan),
                }
        # diferenciales FIFA
        feat["fifa_rank_diff"] = (feat["away_fifa_rank"] - feat["home_fifa_rank"]
                                  if pd.notna(feat["home_fifa_rank"]) and pd.notna(feat["away_fifa_rank"]) else np.nan)
        feat["fifa_points_diff"] = (feat["home_fifa_points"] - feat["away_fifa_points"]
                                    if pd.notna(feat["home_fifa_points"]) and pd.notna(feat["away_fifa_points"]) else np.nan)
        # valor de mercado historico de plantel (Transfermarkt as-of)
        feat["home_sv_log"] = getattr(r, "home_sv_log", np.nan)
        feat["away_sv_log"] = getattr(r, "away_sv_log", np.nan)
        feat["sv_log_diff"] = (feat["home_sv_log"] - feat["away_sv_log"]
                               if pd.notna(feat["home_sv_log"]) and pd.notna(feat["away_sv_log"]) else np.nan)

        # ----- forma por ventana -----
        for w in FORM_WINDOWS:
            hp, hgf, hga, hwr = form(h, w); ap, agf, aga, awr = form(a, w)
            feat[f"home_form_pts_{w}"] = hp; feat[f"away_form_pts_{w}"] = ap
            feat[f"home_form_gf_{w}"] = hgf; feat[f"away_form_gf_{w}"] = agf
            feat[f"home_form_ga_{w}"] = hga; feat[f"away_form_ga_{w}"] = aga
            feat[f"home_form_wr_{w}"] = hwr; feat[f"away_form_wr_{w}"] = awr
            feat[f"form_pts_diff_{w}"] = (hp - ap) if pd.notna(hp) and pd.notna(ap) else np.nan
            feat[f"form_gd_diff_{w}"] = ((hgf - hga) - (agf - aga)
                                        if pd.notna(hgf) and pd.notna(agf) else np.nan)
        # ----- EMA de forma -----
        for span in EMA_SPANS:
            feat[f"home_ema_pts_{span}"] = ema_get(h, span, "pts")
            feat[f"away_ema_pts_{span}"] = ema_get(a, span, "pts")
            feat[f"home_ema_gd_{span}"] = ema_get(h, span, "gf") - ema_get(h, span, "ga") \
                if (h, span) in ema_state else np.nan
            feat[f"away_ema_gd_{span}"] = ema_get(a, span, "gf") - ema_get(a, span, "ga") \
                if (a, span) in ema_state else np.nan

        # ----- descanso y congestion -----
        feat["home_rest_days"] = (date - last_date[h]).days if h in last_date else np.nan
        feat["away_rest_days"] = (date - last_date[a]).days if a in last_date else np.nan
        cutoff = date - pd.Timedelta(days=30)
        feat["home_matches_30d"] = sum(1 for d in recent_dates[h] if d > cutoff)
        feat["away_matches_30d"] = sum(1 for d in recent_dates[a] if d > cutoff)
        if pd.notna(feat["home_rest_days"]) and pd.notna(feat["away_rest_days"]):
            feat["rest_diff"] = feat["home_rest_days"] - feat["away_rest_days"]
        else:
            feat["rest_diff"] = np.nan

        # ----- H2H (ultimos K, desde la perspectiva del local) -----
        key = (h, a)
        gds = list(h2h[key])
        if gds:
            feat["h2h_n"] = len(gds)
            feat["h2h_home_gd_avg"] = float(np.mean(gds))
            feat["h2h_home_winrate"] = float(np.mean([1.0 if g > 0 else 0.0 for g in gds]))
        else:
            feat["h2h_n"] = 0; feat["h2h_home_gd_avg"] = np.nan; feat["h2h_home_winrate"] = np.nan

        rows.append(feat)

        # ============ ACTUALIZAR ESTADO (despues de emitir => sin leakage) ============
        hs, as_ = int(r.home_score), int(r.away_score)
        # Elo update (World Football Elo: K por torneo * multiplicador de diferencia de gol)
        K = ELO_K.get(r.tournament_type, 30)
        gd = abs(hs - as_)
        g_mult = 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8.0)
        s_home = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
        delta = K * g_mult * (s_home - exp_h)
        elo[h] = eh + delta; elo[a] = ea - delta
        # forma / EMA
        ph = 3 if hs > as_ else (1 if hs == as_ else 0)
        pa = 3 if as_ > hs else (1 if as_ == hs else 0)
        hist[h].append((ph, hs, as_)); hist[a].append((pa, as_, hs))
        for span in EMA_SPANS:
            ema_update(h, span, ph, hs, as_); ema_update(a, span, pa, as_, hs)
        last_date[h] = date; last_date[a] = date
        recent_dates[h].append(date); recent_dates[a].append(date)
        while recent_dates[h] and recent_dates[h][0] <= cutoff: recent_dates[h].popleft()
        h2h[(h, a)].append(hs - as_)
        h2h[(a, h)].append(as_ - hs)

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=1994,
                    help="emite filas de entrenamiento desde este anio (estado se calienta antes)")
    args = ap.parse_args()

    m = load_and_merge_matches()
    m.to_csv(OUT / "matches_enriched.csv", index=False, encoding="utf-8")
    m = attach_fifa_asof(m)
    m = attach_squad_value_asof(m)
    feats = chrono_features(m)

    # warm-up: filtrar filas anteriores al corte (las ventanas ya estan calientes)
    full = feats.copy()
    feats = feats[feats["date"].dt.year >= args.start_year].reset_index(drop=True)

    feats.to_csv(OUT / "training_dataset.csv", index=False, encoding="utf-8")

    # manifiesto de features
    target_cols = {"match_id", "date", "home_team_id", "away_team_id", "label",
                   "home_score", "away_score", "goal_diff", "total_goals"}
    feat_cols = [c for c in feats.columns if c not in target_cols and c != "tournament_type"]
    manifest = pd.DataFrame({"feature": feat_cols})
    manifest["nonnull_pct"] = [round(feats[c].notna().mean() * 100, 1) for c in feat_cols]
    manifest.to_csv(OUT / "feature_manifest.csv", index=False, encoding="utf-8")

    dist = feats["label"].value_counts(normalize=True).sort_index()
    print(f"\n[dataset] filas (>= {args.start_year}): {len(feats)} | features: {len(feat_cols)}")
    print(f"[dataset] rango: {feats['date'].min().date()} -> {feats['date'].max().date()}")
    print(f"[dataset] label  local={dist.get(0,0):.1%}  empate={dist.get(1,0):.1%}  visita={dist.get(2,0):.1%}")
    print(f"[dataset] baseline (siempre local) = {dist.get(0,0):.1%}")
    print(f"[salida] {OUT/'training_dataset.csv'}")
    print(f"[salida] {OUT/'feature_manifest.csv'}")
    print(f"[salida] {OUT/'matches_enriched.csv'}")
    # chequeo rapido de cobertura de los features clave
    print("\nCobertura de features clave (no-nulos):")
    for c in ["elo_diff", "form_pts_diff_5", "fifa_points_diff", "h2h_home_gd_avg", "rest_diff"]:
        if c in feats: print(f"  {c:22} {feats[c].notna().mean():.1%}")


if __name__ == "__main__":
    main()
