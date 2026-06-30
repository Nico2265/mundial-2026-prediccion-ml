"""
predict_match.py
=========================================================================
Predice enfrentamientos del Mundial 2026 con un FACTOR DE SUERTE realista.

Idea (alineada a la literatura Dixon-Coles 1997): en futbol los goles siguen
un proceso de Poisson; la SUERTE es la varianza irreducible de ese proceso.
No se inventa: el modelo de goles (PoissonRegressor) se entreno en train_models.py
y reproduce la media real de goles. La simulacion Monte Carlo MUESTREA marcadores
de ese Poisson -> las sorpresas aparecen a la tasa real medida (favorito ~65%).

Factor de suerte 'luck' in [0,1+]:
    goles = round( lam + luck * (PoissonSample(lam) - lam) )
    luck=1.0 -> aleatoriedad realista (DEFAULT)
    luck=0.0 -> determinista (sin suerte, gana siempre el mejor en el papel)
    luck>1.0 -> escenario de mayor caos (sensibilidad)

Reconstruye el estado ACTUAL de cada seleccion replicando la misma logica
anti-leakage de build_training_dataset.py sobre csv/ml/matches_enriched.csv.

Uso:
  python predict_match.py                      # valida realismo + demo fixtures WC
  python predict_match.py BRA ARG --neutral    # un cruce puntual
=========================================================================
"""
from __future__ import annotations
import argparse, json, pickle
from pathlib import Path
from collections import deque, defaultdict
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Scrapping mundial")
ML = ROOT / "csv" / "ml"; ART = ML / "artifacts"
FORM_WINDOWS = [5, 10]; EMA_SPANS = [5, 10]; H2H_K = 5
ELO_BASE, ELO_HFA = 1500.0, 65.0
ELO_K = {"world_cup": 60, "world_cup_qualifier": 40, "continental": 50,
         "confederations_cup": 40, "nations_league": 40, "olympics": 30,
         "friendly": 20, "other": 30}
TOURN_IMPORTANCE = {"world_cup": 1.0, "continental": 0.85, "confederations_cup": 0.75,
                    "world_cup_qualifier": 0.70, "nations_league": 0.60,
                    "olympics": 0.50, "friendly": 0.20, "other": 0.40}

import tfquiet  # noqa: silencia logs de TensorFlow (debe ir antes de keras)
import keras

imp = pickle.load(open(ART / "imputer.pkl", "rb"))
sc = pickle.load(open(ART / "scaler.pkl", "rb"))
hgb = pickle.load(open(ART / "hgb.pkl", "rb"))
TMAP = json.load(open(ART / "emb_tmap.json"))
OMAP = json.load(open(ART / "emb_omap.json"))
pois_h = pickle.load(open(ART / "poisson_home.pkl", "rb"))
pois_a = pickle.load(open(ART / "poisson_away.pkl", "rb"))
FEAT = json.load(open(ART / "feature_cols.json"))
# DEEP ENSEMBLE: K modelos embMLP (media = prediccion, dispersion = IC 95%)
_meta = json.load(open(ART / "ens_meta.json")) if (ART / "ens_meta.json").exists() \
    else json.load(open(ART / "emb_meta.json"))
W_EMB = _meta.get("emb_ensemble_w", 0.65)   # produccion: W*media(embMLP) + (1-W)*HGB
_K = _meta.get("K", 1)
MLPS = ([keras.models.load_model(ART / f"mlp_emb_{k}.keras") for k in range(_K)]
        if (ART / "mlp_emb_0.keras").exists() else [keras.models.load_model(ART / "mlp_emb.keras")])


# ---- estado actual: replay anti-leakage de TODO el historico ----
def build_state():
    m = pd.read_csv(ML / "matches_enriched.csv", parse_dates=["date"])
    m = m.dropna(subset=["home_team_id", "away_team_id", "label"]).sort_values("date")
    elo = defaultdict(lambda: ELO_BASE)
    hist = defaultdict(lambda: deque(maxlen=max(FORM_WINDOWS)))
    ema = {}; last_date = {}; recent = defaultdict(deque); h2h = defaultdict(lambda: deque(maxlen=H2H_K))

    def ema_up(t, span, p, gf, ga):
        a = 2 / (span + 1); s = ema.setdefault((t, span), {})
        for k, v in [("pts", p), ("gf", gf), ("ga", ga)]:
            s[k] = v if k not in s else a * v + (1 - a) * s[k]

    for r in m.itertuples():
        h, a = r.home_team_id, r.away_team_id
        hs, as_ = int(r.home_score), int(r.away_score)
        neutral = (r.is_neutral == 1)
        hfa = 0.0 if neutral else ELO_HFA
        eh, ea = elo[h], elo[a]
        exp_h = 1 / (1 + 10 ** ((ea - (eh + hfa)) / 400))
        K = ELO_K.get(r.tournament_type, 30); gd = abs(hs - as_)
        g = 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)
        s_home = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
        d = K * g * (s_home - exp_h); elo[h] = eh + d; elo[a] = ea - d
        ph = 3 if hs > as_ else (1 if hs == as_ else 0); pa = 3 if as_ > hs else (1 if as_ == hs else 0)
        hist[h].append((ph, hs, as_)); hist[a].append((pa, as_, hs))
        for span in EMA_SPANS: ema_up(h, span, ph, hs, as_); ema_up(a, span, pa, as_, hs)
        last_date[h] = r.date; last_date[a] = r.date
        recent[h].append(r.date); recent[a].append(r.date)
        h2h[(h, a)].append(hs - as_); h2h[(a, h)].append(as_ - hs)

    fifa = pd.read_csv(ROOT / "csv/normalized/fifa_rankings.csv", dtype=str).sort_values("date")
    fifa_last = fifa.groupby("team_id").tail(1).set_index("team_id")[["fifa_rank", "fifa_points"]].astype(float)
    sv_path = ML / "squad_value_history.csv"
    sv = {}
    if sv_path.exists():
        svdf = pd.read_csv(sv_path).sort_values("date")
        sv = svdf.groupby("team_id").tail(1).set_index("team_id")["sv_log"].to_dict()
    return dict(elo=elo, hist=hist, ema=ema, last_date=last_date, recent=recent,
                h2h=h2h, fifa=fifa_last.to_dict("index"), sv=sv, max_date=m["date"].max())


def form(st, t, w):
    d = list(st["hist"][t])[-w:]
    if not d: return (np.nan, np.nan, np.nan, np.nan)
    return (np.mean([x[0] for x in d]), np.mean([x[1] for x in d]),
            np.mean([x[2] for x in d]), np.mean([1.0 if x[0] == 3 else 0.0 for x in d]))


def feature_row(st, h, a, date, neutral, importance):
    eh, ea = st["elo"][h], st["elo"][a]
    hfa = 0.0 if neutral else ELO_HFA
    exp_h = 1 / (1 + 10 ** ((ea - (eh + hfa)) / 400))
    fh = st["fifa"].get(h, {}); fa = st["fifa"].get(a, {})
    f = {"is_neutral": int(neutral), "home_advantage": 0 if neutral else 1,
         "tourn_importance": importance, "elo_home": eh, "elo_away": ea,
         "elo_diff": eh - ea, "elo_exp_home": exp_h,
         "home_fifa_rank": fh.get("fifa_rank", np.nan), "away_fifa_rank": fa.get("fifa_rank", np.nan),
         "home_fifa_points": fh.get("fifa_points", np.nan), "away_fifa_points": fa.get("fifa_points", np.nan)}
    f["fifa_rank_diff"] = (f["away_fifa_rank"] - f["home_fifa_rank"]) if fh and fa else np.nan
    f["fifa_points_diff"] = (f["home_fifa_points"] - f["away_fifa_points"]) if fh and fa else np.nan
    sv = st.get("sv", {})
    f["home_sv_log"] = sv.get(h, np.nan); f["away_sv_log"] = sv.get(a, np.nan)
    f["sv_log_diff"] = (f["home_sv_log"] - f["away_sv_log"]) if (h in sv and a in sv) else np.nan
    for w in FORM_WINDOWS:
        hp, hgf, hga, hwr = form(st, h, w); ap, agf, aga, awr = form(st, a, w)
        f[f"home_form_pts_{w}"], f[f"away_form_pts_{w}"] = hp, ap
        f[f"home_form_gf_{w}"], f[f"away_form_gf_{w}"] = hgf, agf
        f[f"home_form_ga_{w}"], f[f"away_form_ga_{w}"] = hga, aga
        f[f"home_form_wr_{w}"], f[f"away_form_wr_{w}"] = hwr, awr
        f[f"form_pts_diff_{w}"] = (hp - ap) if pd.notna(hp) and pd.notna(ap) else np.nan
        f[f"form_gd_diff_{w}"] = ((hgf - hga) - (agf - aga)) if pd.notna(hgf) and pd.notna(agf) else np.nan
    for span in EMA_SPANS:
        sh = st["ema"].get((h, span), {}); sa = st["ema"].get((a, span), {})
        f[f"home_ema_pts_{span}"] = sh.get("pts", np.nan); f[f"away_ema_pts_{span}"] = sa.get("pts", np.nan)
        f[f"home_ema_gd_{span}"] = (sh.get("gf", np.nan) - sh.get("ga", np.nan)) if sh else np.nan
        f[f"away_ema_gd_{span}"] = (sa.get("gf", np.nan) - sa.get("ga", np.nan)) if sa else np.nan
    f["home_rest_days"] = (date - st["last_date"][h]).days if h in st["last_date"] else np.nan
    f["away_rest_days"] = (date - st["last_date"][a]).days if a in st["last_date"] else np.nan
    cutoff = date - pd.Timedelta(days=30)
    f["home_matches_30d"] = sum(1 for d in st["recent"][h] if d > cutoff)
    f["away_matches_30d"] = sum(1 for d in st["recent"][a] if d > cutoff)
    f["rest_diff"] = (f["home_rest_days"] - f["away_rest_days"]) if pd.notna(f["home_rest_days"]) and pd.notna(f["away_rest_days"]) else np.nan
    gds = list(st["h2h"][(h, a)])
    f["h2h_n"] = len(gds)
    f["h2h_home_gd_avg"] = float(np.mean(gds)) if gds else np.nan
    f["h2h_home_winrate"] = float(np.mean([1.0 if x > 0 else 0.0 for x in gds])) if gds else np.nan
    return np.array([[f.get(c, np.nan) for c in FEAT]], dtype=float)


def predict(st, h, a, neutral=True, importance=1.0, date=None, tournament_type="world_cup"):
    date = date or (st["max_date"] + pd.Timedelta(days=7))
    X = imp.transform(feature_row(st, h, a, date, neutral, importance))
    Xs = sc.transform(X)  # embMLP y Poisson entrenados sobre features escaladas
    hi = np.array([TMAP.get(h, 0)], dtype="int32")
    ai = np.array([TMAP.get(a, 0)], dtype="int32")
    oi = np.array([OMAP.get(tournament_type, 0)], dtype="int32")
    Pk = np.stack([mm.predict([Xs, hi, ai, oi], verbose=0)[0] for mm in MLPS])  # (K, 3)
    p_emb = Pk.mean(0); ci95 = 1.96 * Pk.std(0)            # IC 95% por clase (incertidumbre del modelo)
    proba = W_EMB * p_emb + (1 - W_EMB) * hgb.predict_proba(X)[0]
    lam_h = float(pois_h.predict(Xs)[0]); lam_a = float(pois_a.predict(Xs)[0])
    return proba, lam_h, lam_a, ci95


def simulate(lam_h, lam_a, luck=1.0, n=20000, max_g=12, seed=0):
    """Monte Carlo de marcadores con factor de suerte. Devuelve P(1X2), goles esp., top marcadores."""
    rng = np.random.default_rng(seed)
    sh = rng.poisson(lam_h, n); sa = rng.poisson(lam_a, n)
    if luck != 1.0:  # escalar la desviacion respecto a la media (suerte regulable)
        sh = np.clip(np.round(lam_h + luck * (sh - lam_h)), 0, max_g).astype(int)
        sa = np.clip(np.round(lam_a + luck * (sa - lam_a)), 0, max_g).astype(int)
    p_home = float(np.mean(sh > sa)); p_draw = float(np.mean(sh == sa)); p_away = float(np.mean(sh < sa))
    scores = pd.Series([f"{x}-{y}" for x, y in zip(sh, sa)]).value_counts(normalize=True).head(4)
    return dict(p_home=p_home, p_draw=p_draw, p_away=p_away,
                exp_home=sh.mean(), exp_away=sa.mean(), top_scores=scores.to_dict())


def validate_luck(st):
    """Comprueba que el simulador (luck=1) reproduce la tasa real de sorpresas en el test."""
    df = pd.read_csv(ML / "training_dataset.csv", parse_dates=["date"])
    te = df[df["date"] >= "2022-09-01"]
    X = sc.transform(imp.transform(te[FEAT].values))
    lam_h = pois_h.predict(X); lam_a = pois_a.predict(X)
    rng = np.random.default_rng(1)
    sh = rng.poisson(lam_h); sa = rng.poisson(lam_a)
    sim_lbl = np.where(sh > sa, 0, np.where(sh < sa, 2, 1))
    real = te["label"].values
    # distribucion 1X2 real vs simulada
    print("\n=== VALIDACION DEL FACTOR DE SUERTE (test 2022-09 -> 2026) ===")
    for nm, v in [("REAL    ", real), ("SIMULADO", sim_lbl)]:
        b = np.bincount(v, minlength=3) / len(v)
        print(f"  {nm}  local={b[0]:.3f}  empate={b[1]:.3f}  visita={b[2]:.3f}")
    # tasa de sorpresa: gana el de menor Elo
    elo_fav = np.where(te["elo_diff"].values > 0, 0, 2)
    print(f"  sorpresa REAL     (favorito Elo pierde/empata) = {np.mean(elo_fav != real):.3f}")
    print(f"  sorpresa SIMULADA                              = {np.mean(elo_fav != sim_lbl):.3f}")


def show(st, h, a, neutral, imp_w, date=None):
    proba, lh, la, ci = predict(st, h, a, neutral, imp_w, date)
    def iv(p, c): return f"[{max(0,p-c):.0%}-{min(1,p+c):.0%}]"
    print(f"\n{h} vs {a}  (neutral={neutral})")
    print(f"  clasificador 1X2 (IC 95%):  {h} {proba[0]:.0%} {iv(proba[0],ci[0])} | "
          f"X {proba[1]:.0%} {iv(proba[1],ci[1])} | {a} {proba[2]:.0%} {iv(proba[2],ci[2])}")
    for luck in (0.0, 0.5, 1.0):
        s = simulate(lh, la, luck=luck)
        tag = {0.0: "sin suerte ", 0.5: "media suerte", 1.0: "suerte real "}[luck]
        top = " ".join(f"{k}:{v:.0%}" for k, v in list(s["top_scores"].items())[:3])
        print(f"  [{tag} luck={luck}]  {h} {s['p_home']:.1%} | X {s['p_draw']:.1%} | {a} {s['p_away']:.1%}"
              f"   E({lh:.2f}-{la:.2f})  top: {top}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("home", nargs="?"); ap.add_argument("away", nargs="?")
    ap.add_argument("--neutral", action="store_true")
    ap.add_argument("--importance", type=float, default=1.0)
    args = ap.parse_args()
    st = build_state()
    print(f"Estado reconstruido hasta {st['max_date'].date()}  (Elo, forma, EMA, H2H, FIFA)")

    if args.home and args.away:
        show(st, args.home.upper(), args.away.upper(), args.neutral or True, args.importance)
        return

    validate_luck(st)

    # Demo: proximos cruces NO jugados del Mundial 2026 (fixtures reales FIFA)
    live = pd.read_csv(ROOT / "csv/wc2026_matches_live.csv", dtype=str)
    pend = live[(live["home_score"].isna() | (live["home_score"] == "")) &
                (live["home_team_id"].str.len() == 3) & (live["away_team_id"].str.len() == 3)]
    pend = pend.sort_values("date")
    print(f"\n=== PROXIMOS CRUCES MUNDIAL 2026 ordenados por fecha (con factor de suerte) ===")
    for r in pend.head(12).itertuples():
        d = pd.to_datetime(r.date, errors="coerce")
        show(st, r.home_team_id, r.away_team_id, True, 1.0, d)
    if pend.empty:
        print("(no hay cruces pendientes con rivales definidos; demo con cruces tipicos)")
        for h, a in [("BRA", "ARG"), ("FRA", "ESP"), ("USA", "MEX")]:
            show(st, h, a, True, 1.0)


if __name__ == "__main__":
    main()
