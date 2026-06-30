"""
bracket_schema.py
=========================================================================
Esquema del Mundial 2026 estilo pagina de posiciones FIFA:
  (1) Tablas de grupos (resultado REAL, fase de grupos terminada)
  (2) Bracket de eliminacion R32 -> Final con el GANADOR PREDICHO por el modelo
      de produccion (ensamble embMLP+HGB + Poisson) y su probabilidad de avanzar.
  (3) Probabilidad de campeon (Monte Carlo, csv/ml/tournament_simulation.csv)

Salida: consola + ESQUEMA_MUNDIAL.md
=========================================================================
"""
from __future__ import annotations
import os, sys, json, re, math
import tfquiet  # noqa: silencia logs de TensorFlow (antes de predict_match/keras)
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
from pathlib import Path
import numpy as np, pandas as pd
import predict_match as pm

ROOT = Path(r"C:\Scrapping mundial"); ML = ROOT / "csv/ml"
NAME = pd.read_csv(ROOT / "csv/normalized/team_index.csv", dtype=str).set_index("team_id")["team_name"].to_dict()
nm = lambda t: NAME.get(t, t) if t else "?"

def desc(x): return x[0]["Description"] if isinstance(x, list) and x else (x or "")
raw = json.load(open(ROOT / "fifa_wc2026_data/raw/matches.json", encoding="utf-8"))
KO = ["Round of 32", "Round of 16", "Quarter-final", "Semi-final", "Play-off for third place", "Final"]

matches = {}
for m in raw["Results"]:
    stg = desc(m.get("StageName"))
    if stg not in KO: continue
    hs, as_ = m.get("HomeTeamScore"), m.get("AwayTeamScore")
    hp, ap = m.get("HomeTeamPenaltyScore"), m.get("AwayTeamPenaltyScore")
    played = hs is not None and as_ is not None
    rw = None
    if played:
        rw = "H" if hs > as_ else ("A" if as_ > hs else ("H" if (hp or 0) >= (ap or 0) else "A"))
    matches[int(m["MatchNumber"])] = dict(
        num=int(m["MatchNumber"]), stage=stg, date=(m.get("Date") or "")[:10],
        hid=(m.get("Home") or {}).get("IdCountry"), aid=(m.get("Away") or {}).get("IdCountry"),
        phA=m.get("PlaceHolderA", ""), phB=m.get("PlaceHolderB", ""),
        played=played, hs=hs, as_=as_, hp=hp, ap=ap, rw=rw)

st = pm.build_state()

# advance prob + MARCADOR MAS PROBABLE (Poisson conjunto + penales), consistente con la sim
FACT = np.array([math.factorial(i) for i in range(11)], float); G = np.arange(11)
def advance(a, b):
    _, lh, la, _ci = pm.predict(st, a, b, neutral=True, importance=1.0)
    ph = np.exp(-lh) * lh ** G / FACT; pa = np.exp(-la) * la ** G / FACT
    M = np.outer(ph, pa)                                   # P(goles_a=i, goles_b=j)
    p_h = np.tril(M, -1).sum(); p_d = np.trace(M); p_a = np.triu(M, 1).sum()
    pen = p_h / (p_h + p_a) if p_h + p_a else 0.5
    sh, sj = np.unravel_index(int(np.argmax(M)), M.shape)  # marcador mas probable
    return p_h + p_d * pen, int(sh), int(sj)               # P(a avanza), goles_a, goles_b

def resolve(ph, win):
    mo = re.match(r"([WL])(\d+)", str(ph));
    if not mo: return None
    return win.get(int(mo.group(2))) if mo.group(1) == "W" else None

# ---- propagar ganador PREDICHO por el bracket ----
win = {}; pred = {}
for num in sorted(matches):
    mm = matches[num]
    a = mm["hid"] or resolve(mm["phA"], win); b = mm["aid"] or resolve(mm["phB"], win)
    if not a or not b: continue
    if mm["played"]:
        w = a if mm["rw"] == "H" else b; pa = None; pscore = None; pen_ko = False
    else:
        pa, sh, sj = advance(a, b); w = a if pa >= 0.5 else b
        pscore = f"{sh}-{sj}"; pen_ko = (sh == sj)   # empate en KO -> se resuelve por penales
    win[num] = w
    pred[num] = dict(a=a, b=b, w=w, pa=pa, pscore=pscore, pen_ko=pen_ko,
                     date=mm["date"], stage=mm["stage"], played=mm["played"],
                     score=(f"{mm['hs']}-{mm['as_']}" if mm["played"] else None),
                     pen=(f"{mm['hp']}-{mm['ap']}" if mm["played"] and mm["hs"] == mm["as_"] else None))

# ============================ RENDER ============================
out = []
def P(s=""): print(s); out.append(s)

P("=" * 64); P("   MUNDIAL FIFA 2026 — ESQUEMA DE POSICIONES (modelo)"); P("=" * 64)

# (1) grupos
stand = pd.read_csv(ML.parent / "wc2026_standings.csv")
P("\n### FASE DE GRUPOS (final) ###")
for g in sorted(stand["group"].unique()):
    P(f"\n {g:9} {'Sel':<16}{'PJ':>3}{'G':>3}{'E':>3}{'P':>3}{'GF':>4}{'GC':>4}{'DG':>4}{'Pts':>4}")
    P(" " + "-" * 56)
    for r in stand[stand.group == g].itertuples():
        mark = "*" if r.pos <= 2 else " "   # top-2 clasifican directo
        P(f" {mark}{r.pos}. {r.team[:15]:<15}{r.P:>3}{r.W:>3}{r.D:>3}{r.L:>3}{r.GF:>4}{r.GA:>4}{r.GD:>+4}{r.Pts:>4}")

# (2) bracket
P("\n\n### ELIMINACION DIRECTA (ganador predicho >>) ###")
for stage in ["Round of 32", "Round of 16", "Quarter-final", "Semi-final", "Final"]:
    P(f"\n— {stage} —")
    for num in sorted(pred):
        d = pred[num]
        if d["stage"] != stage: continue
        if d["played"]:
            sc = d["score"] + (f" (pen {d['pen']})" if d["pen"] else "")
            line = f"  {nm(d['a'])[:14]:<14} {sc:>12} {nm(d['b'])[:14]:<14}  >> {nm(d['w'])}  [jugado]"
        else:
            pa = d["pa"]; pw = pa if d["w"] == d["a"] else 1 - pa
            sc = d["pscore"] + (" pen" if d["pen_ko"] else "")
            line = f"  {nm(d['a'])[:14]:<14} {sc:>8} {nm(d['b'])[:14]:<14}  >> {nm(d['w'])} ({pw*100:.0f}%)"
        P(line)

# campeon predicho (cadena del bracket)
fin = max(n for n in pred if pred[n]["stage"] == "Final")
P(f"\n🏆 CAMPEON PREDICHO (bracket): {nm(pred[fin]['w'])}")

# (3) Monte Carlo
sim = ML / "tournament_simulation.csv"
if sim.exists():
    s = pd.read_csv(sim).rename(columns={"Campeon_%": "champ"}).head(8)
    P("\n### PROBABILIDAD DE CAMPEON (Monte Carlo 200k) ###")
    for r in s.itertuples():
        bar = "#" * int(round(r.champ * 1.2))
        P(f"  {nm(r.team_id)[:16]:<16} {r.champ:5.1f}%  {bar}")

(ROOT / "ESQUEMA_MUNDIAL.md").write_text(
    "# Esquema Mundial 2026 (modelo)\n\n```\n" + "\n".join(out) + "\n```\n", encoding="utf-8")
print(f"\n[guardado] {ROOT/'ESQUEMA_MUNDIAL.md'}")
