"""
simulate_tournament.py
=========================================================================
Simulacion Monte Carlo del Mundial 2026 DESDE EL ESTADO ACTUAL (octavos en curso),
con factor de suerte realista. Reconstruye el bracket desde el JSON oficial de FIFA
(MatchNumber + PlaceHolder 'W<n>'/'L<n>') y propaga ganadores.

Motor de cada partido:
  - jugado  -> resultado REAL (penales por marcador real si hubo empate)
  - pendiente -> muestreo Poisson de goles (luck=1.0). Empate en KO -> penales,
                 resueltos con prob proporcional a la fuerza (1X2 analitico).

Lambdas de goles precomputadas para todos los pares posibles (rapido). Repite N veces
y agrega: prob de alcanzar cada ronda y prob de CAMPEON por seleccion.

Salida: csv/ml/tournament_simulation.csv
=========================================================================
"""
from __future__ import annotations
import os, json, re, math
import tfquiet  # noqa: silencia logs de TensorFlow (antes de predict_match/keras)
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import predict_match as pm   # reusa estado, artefactos y feature_row

ROOT = Path(r"C:\Scrapping mundial")
N_SIM = 20000
rng = np.random.default_rng(7)

# ---------- bracket desde el JSON oficial ----------
raw = json.load(open(ROOT / "fifa_wc2026_data/raw/matches.json", encoding="utf-8"))
def desc(x): return x[0]["Description"] if isinstance(x, list) and x else (x or "")
KO_STAGES = {"Round of 32", "Round of 16", "Quarter-final", "Semi-final",
             "Final", "Play-off for third place"}

matches = {}
for m in raw["Results"]:
    stage = desc(m.get("StageName"))
    if stage not in KO_STAGES:
        continue
    num = int(m["MatchNumber"])
    H, A = m.get("Home"), m.get("Away")
    hid = (H or {}).get("IdCountry") or None
    aid = (A or {}).get("IdCountry") or None
    hs, as_ = m.get("HomeTeamScore"), m.get("AwayTeamScore")
    hp, ap = m.get("HomeTeamPenaltyScore"), m.get("AwayTeamPenaltyScore")
    played = hs is not None and as_ is not None
    win = None
    if played:
        if hs > as_: win = "H"
        elif as_ > hs: win = "A"
        else: win = "H" if (hp or 0) >= (ap or 0) else "A"  # penales reales
    matches[num] = dict(num=num, stage=stage, hid=hid, aid=aid,
                        phA=m.get("PlaceHolderA", ""), phB=m.get("PlaceHolderB", ""),
                        played=played, real_win=win)

FINAL_NUM = max(n for n, mm in matches.items() if mm["stage"] == "Final")

# ---------- equipos participantes (R32) y lambdas precomputadas ----------
st = pm.build_state()
teams = sorted({mm["hid"] for mm in matches.values() if mm["hid"]} |
               {mm["aid"] for mm in matches.values() if mm["aid"]})
teams = [t for t in teams if t in st["elo"]]
print(f"Equipos en el bracket: {len(teams)} | simulaciones: {N_SIM}")

pairs = [(a, b) for a in teams for b in teams if a != b]
rows = np.vstack([pm.feature_row(st, a, b, st["max_date"] + pd.Timedelta(days=7), True, 1.0)
                  for a, b in pairs])
Xs = pm.sc.transform(pm.imp.transform(rows))
lam_h = pm.pois_h.predict(Xs); lam_a = pm.pois_a.predict(Xs)
LAM = {}; PEN = {}
gmax = np.arange(0, 11)
FACT = np.array([math.factorial(i) for i in gmax], dtype=float)
for k, (a, b) in enumerate(pairs):
    lh, la = lam_h[k], lam_a[k]
    ph = np.exp(-lh) * lh ** gmax / FACT
    pa = np.exp(-la) * la ** gmax / FACT
    M = np.outer(ph, pa)
    p_home = np.tril(M, -1).sum(); p_away = np.triu(M, 1).sum()
    LAM[(a, b)] = (lh, la)
    PEN[(a, b)] = p_home / (p_home + p_away) if (p_home + p_away) > 0 else 0.5

# ---------- simulacion (varias pasadas independientes -> precision Monte Carlo) ----------
order = sorted(matches)
N_RUNS = 10   # pasadas independientes con distinta semilla

def resolve(ph, winner, loser):
    mobj = re.match(r"([WL])(\d+)", str(ph))
    if not mobj: return None
    kind, n = mobj.group(1), int(mobj.group(2))
    return winner.get(n) if kind == "W" else loser.get(n)

def run_once(n_sim, rng):
    reach = defaultdict(lambda: defaultdict(int)); champ = defaultdict(int)
    for _ in range(n_sim):
        winner, loser = {}, {}
        for num in order:
            mm = matches[num]
            a = mm["hid"] or resolve(mm["phA"], winner, loser)
            b = mm["aid"] or resolve(mm["phB"], winner, loser)
            if a is None or b is None:
                continue
            reach[a][mm["stage"]] += 1; reach[b][mm["stage"]] += 1
            if mm["stage"] == "Play-off for third place":
                continue
            if mm["played"]:
                w = a if mm["real_win"] == "H" else b
            else:
                lh, la = LAM.get((a, b), (1.3, 1.1))
                gh, ga = rng.poisson(lh), rng.poisson(la)
                if gh > ga: w = a
                elif ga > gh: w = b
                else: w = a if rng.random() < PEN.get((a, b), 0.5) else b
            winner[num] = w; loser[num] = b if w == a else a
        champ[winner.get(FINAL_NUM)] += 1
    return reach, champ

champ_runs = defaultdict(list)                      # team -> [campeon% de cada pasada]
reach_tot = defaultdict(lambda: defaultdict(int)); champ_tot = defaultdict(int)
for r in range(N_RUNS):
    reach, champ = run_once(N_SIM, np.random.default_rng(100 + r))
    for t in teams:
        champ_runs[t].append(100 * champ[t] / N_SIM)
        champ_tot[t] += champ[t]
        for stg, c in reach[t].items():
            reach_tot[t][stg] += c
    print(f"  pasada {r+1}/{N_RUNS}  (campeon top: "
          f"{max(teams, key=lambda x: champ[x])} {100*max(champ.values())/N_SIM:.1f}%)")

TOT = N_RUNS * N_SIM
out = []
for t in teams:
    out.append({
        "team_id": t,
        "R16_%": 100 * reach_tot[t]["Round of 16"] / TOT,
        "QF_%": 100 * reach_tot[t]["Quarter-final"] / TOT,
        "SF_%": 100 * reach_tot[t]["Semi-final"] / TOT,
        "Final_%": 100 * reach_tot[t]["Final"] / TOT,
        "Campeon_%": 100 * champ_tot[t] / TOT,
        "Campeon_std": float(np.std(champ_runs[t])),   # dispersion entre pasadas
    })
res = pd.DataFrame(out).sort_values("Campeon_%", ascending=False).reset_index(drop=True)
res.to_csv(ROOT / "csv/ml/tournament_simulation.csv", index=False, encoding="utf-8")
pd.set_option("display.float_format", lambda x: f"{x:.2f}")
print(f"\n=== PROBABILIDAD DE CAMPEON  ({N_RUNS} pasadas x {N_SIM} = {TOT:,} simulaciones) ===")
show = res.head(16).copy()
show["Campeon"] = show.apply(lambda r: f"{r['Campeon_%']:.1f}% (+/-{r['Campeon_std']:.2f})", axis=1)
print(show[["team_id", "R16_%", "QF_%", "SF_%", "Final_%", "Campeon"]].to_string(index=False))
print(f"\nGuardado: csv/ml/tournament_simulation.csv  | suma campeon = {res['Campeon_%'].sum():.1f}%")
print(f"Precision: std media entre pasadas = {res['Campeon_std'].mean():.3f} pts porcentuales "
      f"(menor => estimacion mas estable)")
